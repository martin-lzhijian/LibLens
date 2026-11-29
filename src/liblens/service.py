"""Long-lived retrieval over one frozen snapshot selection, shared by the CLI and the API."""

from __future__ import annotations

import threading
from dataclasses import dataclass
from pathlib import Path
from typing import Literal, get_args

from pydantic import Field

from liblens import embeddings
from liblens.artifacts import IntegrityError
from liblens.embedding_cache import DEFAULT_EMBEDDING_CACHE
from liblens.embeddings import DEFAULT_MODEL_CACHE, EmbeddingConfig, PassageEncoder
from liblens.errors import UserFacingError
from liblens.lexical import LexicalIndex
from liblens.models import Corpus, Digest, LibrarySpec, Record
from liblens.search import (
    BM25_LUCENE,
    BM25Config,
    CanonicalCategory,
    HybridSearchResponse,
    IndexCounts,
    RRFConfig,
    SearchQuery,
    SearchResponse,
    SemanticSearchResponse,
    canonical_category,
)

SearchMode = Literal["bm25", "semantic", "hybrid"]
SEARCH_MODES: tuple[SearchMode, ...] = get_args(SearchMode)
AnySearchResponse = SearchResponse | SemanticSearchResponse | HybridSearchResponse

MISSING_EMBEDDINGS = (
    "Prepared passage embeddings are missing. Run liblens prepare-embeddings "
    "with the same snapshots and --embedding-cache first."
)


@dataclass(frozen=True)
class CorpusSelection:
    """Where to load frozen corpora from; None snapshot IDs means latest per library."""

    source: Literal["bundles", "database"] = "bundles"
    bundle_dir: Path = Path("data/bundles")
    database_url: str | None = None
    snapshot_ids: tuple[str, ...] | None = None

    def load(self) -> tuple[Corpus, ...]:
        # Looked up at call time so tests can substitute the loaders.
        from liblens import corpus_selection

        if self.source == "bundles":
            return corpus_selection.load_bundle_corpora(
                self.bundle_dir, snapshot_ids=self.snapshot_ids,
            )
        if self.source == "database":
            if self.database_url is None:
                raise ValueError("Database corpus selection requires a database URL")
            return corpus_selection.load_database_corpora(
                database_url=self.database_url, snapshot_ids=self.snapshot_ids,
            )
        raise ValueError(f"Unknown corpus source: {self.source!r}")


class LibrarySummary(Record):
    library: LibrarySpec
    category: CanonicalCategory
    snapshot_id: Digest
    documents: int = Field(ge=0, strict=True)
    passages: int = Field(ge=0, strict=True)


class SemanticStatus(Record):
    available: bool
    detail: str | None = None


class RetrievalService:
    """Build the BM25 index once and load prepared vectors at most once.

    Semantic and hybrid modes need prepared passage vectors in ``embedding_cache``
    and local model weights in ``model_cache``; neither is created or downloaded
    here. BM25 search never touches the encoder or the embedding cache.
    """

    def __init__(
        self, corpora: tuple[Corpus, ...], *,
        embedding_cache: Path = DEFAULT_EMBEDDING_CACHE,
        model_cache: Path = DEFAULT_MODEL_CACHE,
        encoder: PassageEncoder | None = None,
    ):
        self._lexical = LexicalIndex(corpora)
        self._corpora = tuple(sorted(corpora, key=lambda c: c.manifest.capture.spec.library.slug))
        self._embedding_cache = Path(embedding_cache)
        self._model_cache = Path(model_cache)
        self._encoder = encoder
        self._semantic = None
        self._hybrid = None
        self._semantic_lock = threading.Lock()
        # One query encoding at a time: the model loads lazily and is CPU-bound anyway.
        self._encode_lock = threading.Lock()
        self.libraries = tuple(LibrarySummary(
            library=corpus.manifest.capture.spec.library,
            category=canonical_category(corpus.manifest.capture.spec.library.category),
            snapshot_id=corpus.snapshot_id,
            documents=len(corpus.documents), passages=len(corpus.passages),
        ) for corpus in self._corpora)

    @classmethod
    def from_selection(cls, selection: CorpusSelection, **options) -> RetrievalService:
        return cls(selection.load(), **options)

    @property
    def snapshot_ids(self) -> tuple[str, ...]:
        return self._lexical.snapshot_ids

    @property
    def counts(self) -> IndexCounts:
        return self._lexical.counts

    @property
    def encoder(self) -> PassageEncoder:
        if self._encoder is None:
            self._encoder = embeddings.BGEEncoder(model_cache_dir=self._model_cache)
        return self._encoder

    @property
    def embedding_config(self) -> EmbeddingConfig:
        return self.encoder.config

    def _semantic_index(self):
        with self._semantic_lock:
            if self._semantic is None:
                from liblens.embedding_cache import (
                    EmbeddingCacheMissing,
                    embedding_path,
                    load_semantic_index,
                )
                from liblens.hybrid import HybridIndex

                # Failures are not memoized, so health checks retry this. Check for absent
                # entries first: a full load revalidates every corpus before finding none.
                config = self.encoder.config
                for corpus in self._corpora:
                    entry = embedding_path(self._embedding_cache, corpus.snapshot_id, config)
                    if not entry.exists() and not entry.is_symlink():
                        raise UserFacingError(MISSING_EMBEDDINGS) from EmbeddingCacheMissing(
                            f"No prepared embeddings for snapshot {corpus.snapshot_id}"
                        )
                try:
                    semantic = load_semantic_index(
                        self._corpora, cache_dir=self._embedding_cache, encoder=self.encoder,
                    )
                except EmbeddingCacheMissing as error:
                    raise UserFacingError(MISSING_EMBEDDINGS) from error
                self._hybrid = HybridIndex(self._lexical, semantic)
                self._semantic = semantic
            return self._semantic

    def semantic_status(self) -> SemanticStatus:
        """Report whether prepared vectors load; model weights are checked on first query."""
        try:
            self._semantic_index()
        except UserFacingError as error:
            return SemanticStatus(available=False, detail=str(error))
        except IntegrityError:
            return SemanticStatus(
                available=False, detail="Prepared passage embeddings failed integrity checks.",
            )
        return SemanticStatus(available=True)

    def search(
        self, query: SearchQuery, *, mode: SearchMode = "bm25",
        bm25: BM25Config | None = None, rrf: RRFConfig | None = None,
    ) -> AnySearchResponse:
        """Rank libraries; pass only the scoring parameters the selected mode uses."""
        if mode not in SEARCH_MODES:
            raise ValueError(f"Unknown search mode: {mode!r}")
        if bm25 is not None and mode == "semantic":
            raise ValueError("BM25 parameters apply only to bm25 and hybrid search")
        if rrf is not None and mode != "hybrid":
            raise ValueError("RRF parameters apply only to hybrid search")
        bm25 = bm25 if bm25 is not None else BM25_LUCENE
        if mode == "bm25":
            return self._lexical.search(query, scoring=bm25)
        semantic = self._semantic_index()
        with self._encode_lock:
            if mode == "semantic":
                return semantic.search(query)
            return self._hybrid.search(query, scoring=bm25, rrf=rrf if rrf is not None else RRFConfig())
