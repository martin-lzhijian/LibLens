"""Exact in-memory cosine retrieval over frozen passages, with injected embeddings.

No model loading, persistence, or network access is performed here. An encoder
implements encode(texts); precomputed vectors are keyed by passage ID. Callers
using only precomputed passage vectors supply query_vector at search time.
"""

from __future__ import annotations

import math
from collections import defaultdict
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from types import MappingProxyType
from typing import Protocol

from pydantic import TypeAdapter

from liblens.artifacts import validate_corpus
from liblens.evidence import evidence_fields
from liblens.lexical import tokenize
from liblens.models import Corpus, Document, LibrarySpec, Passage
from liblens.search import (
    CanonicalCategory,
    FiniteScore,
    IndexCounts,
    SearchQuery,
    SemanticAnalysisConfig,
    SemanticLibraryHit,
    SemanticPassageEvidence,
    SemanticSearchResponse,
    canonical_category,
)

_DEFAULT_ANALYSIS = SemanticAnalysisConfig()
_VECTOR = TypeAdapter(tuple[FiniteScore, ...])


class EmbeddingEncoder(Protocol):
    def encode(self, texts: Sequence[str]) -> Sequence[Sequence[float]]:
        """Return one vector per input, in input order, in the same embedding space."""
        ...


def _unit_vector(vector: Sequence[float]) -> tuple[float, ...]:
    values = _VECTOR.validate_python(vector)
    if not values:
        raise ValueError("Embedding vectors must not be empty")
    scale = max(abs(value) for value in values)
    if scale == 0:
        raise ValueError("Embedding vectors must have nonzero norm")
    # Scale first to handle very large and very small finite inputs without overflow.
    scaled = tuple(value / scale for value in values)
    norm = math.sqrt(math.fsum(value * value for value in scaled))
    return tuple(value / norm for value in scaled)


@dataclass(frozen=True)
class _Entry:
    library: LibrarySpec
    category: CanonicalCategory
    snapshot_id: str
    document: Document
    passage: Passage

    def evidence(self, score: float) -> SemanticPassageEvidence:
        return SemanticPassageEvidence(
            **evidence_fields(self.snapshot_id, self.document, self.passage), score=score,
        )


@dataclass(frozen=True, init=False)
class SemanticIndex:
    """Immutable copied passage vectors; an injected encoder handles future queries.

    Encoder inputs are heading components joined with spaces followed by passage
    text, unless include_headings=False. Text is never lexically tokenized for
    embedding. IndexCounts.tokens remains a lexical-v1 diagnostic, not a model
    token count. Encoder behavior is the caller's responsibility.
    """

    _analysis: SemanticAnalysisConfig
    _encoder: EmbeddingEncoder | None
    _entries: tuple[_Entry, ...]
    _vectors: tuple[tuple[float, ...], ...]
    _snapshot_ids: tuple[str, ...]
    _library_counts: Mapping[str, IndexCounts]
    _categories: Mapping[str, CanonicalCategory]
    _counts: IndexCounts
    _dimension: int

    def __init__(
        self, corpora: tuple[Corpus, ...], *, encoder: EmbeddingEncoder | None = None,
        vectors: Mapping[str, Sequence[float]] | None = None,
        analysis: SemanticAnalysisConfig = _DEFAULT_ANALYSIS,
    ):
        if not corpora:
            raise ValueError("Select at least one corpus")
        libraries = [corpus.manifest.capture.spec.library.slug for corpus in corpora]
        if len(libraries) != len(set(libraries)):
            raise ValueError("Select only one snapshot per library")
        if encoder is None and vectors is None:
            raise ValueError("Provide an embedding encoder or precomputed vectors")
        analysis = SemanticAnalysisConfig.model_validate(analysis.model_dump())
        entries = []
        texts = []
        snapshot_ids = []
        library_counts = {}
        categories = {}
        for corpus in sorted(corpora, key=lambda item: item.manifest.capture.spec.library.slug):
            validate_corpus(corpus)
            library = corpus.manifest.capture.spec.library
            category = canonical_category(library.category)
            snapshot_id = corpus.snapshot_id
            snapshot_ids.append(snapshot_id)
            categories[library.slug] = category
            documents = {document.id: document for document in corpus.documents}
            token_count = 0
            for passage in sorted(corpus.passages, key=lambda item: item.id):
                text = (" ".join((*passage.heading_path, passage.text))
                        if analysis.include_headings else passage.text)
                entries.append(_Entry(
                    library, category, snapshot_id, documents[passage.document_id], passage,
                ))
                texts.append(text)
                token_count += len(tokenize(text))
            library_counts[library.slug] = IndexCounts(
                libraries=1, documents=len(corpus.documents),
                passages=len(corpus.passages), tokens=token_count,
            )
        passage_ids = [entry.passage.id for entry in entries]
        if len(passage_ids) != len(set(passage_ids)):
            raise ValueError("Passage IDs must be unique across selected corpora")
        if vectors is not None:
            if set(vectors) != set(passage_ids):
                raise ValueError("Precomputed vectors must exactly match the selected passage IDs")
            encoded = tuple(vectors[passage_id] for passage_id in passage_ids)
        else:
            encoded = tuple(encoder.encode(tuple(texts)))
        if len(encoded) != len(entries):
            raise ValueError("Encoder must return one vector per passage")
        normalized = tuple(_unit_vector(vector) for vector in encoded)
        dimension = len(normalized[0])
        if any(len(vector) != dimension for vector in normalized):
            raise ValueError("Embedding dimensions must match")
        object.__setattr__(self, "_analysis", analysis)
        object.__setattr__(self, "_encoder", encoder)
        object.__setattr__(self, "_entries", tuple(entries))
        object.__setattr__(self, "_vectors", normalized)
        object.__setattr__(self, "_snapshot_ids", tuple(snapshot_ids))
        object.__setattr__(self, "_library_counts", MappingProxyType(library_counts))
        object.__setattr__(self, "_categories", MappingProxyType(categories))
        object.__setattr__(self, "_counts", self._sum_counts(tuple(library_counts.values())))
        object.__setattr__(self, "_dimension", dimension)

    @property
    def analysis(self) -> SemanticAnalysisConfig:
        return self._analysis

    @property
    def snapshot_ids(self) -> tuple[str, ...]:
        return self._snapshot_ids

    @property
    def counts(self) -> IndexCounts:
        return self._counts

    @property
    def dimension(self) -> int:
        return self._dimension

    @staticmethod
    def _sum_counts(counts: tuple[IndexCounts, ...]) -> IndexCounts:
        return IndexCounts(**{
            field: sum(getattr(item, field) for item in counts)
            for field in ("libraries", "documents", "passages", "tokens")
        })

    def search(
        self, query: SearchQuery, *, query_vector: Sequence[float] | None = None,
    ) -> SemanticSearchResponse:
        eligible = frozenset(
            slug for slug, category in self._categories.items()
            if query.category is None or category == query.category
        )
        eligible_counts = self._sum_counts(tuple(self._library_counts[slug] for slug in sorted(eligible)))
        hits = []
        if query.text.strip() and eligible:
            if query_vector is None:
                if self._encoder is None:
                    raise ValueError("Provide a query vector or construct the index with an encoder")
                encoded = tuple(self._encoder.encode((query.text,)))
                if len(encoded) != 1:
                    raise ValueError("Encoder must return one vector per query")
                query_vector = encoded[0]
            unit_query = _unit_vector(query_vector)
            if len(unit_query) != self.dimension:
                raise ValueError("Query embedding dimension must match the index")
            grouped = defaultdict(list)
            for entry, vector in zip(self._entries, self._vectors, strict=True):
                if entry.library.slug not in eligible:
                    continue
                score = math.fsum(a * b for a, b in zip(unit_query, vector, strict=True))
                # Unit-vector roundoff can put exact endpoint cosines just outside [-1, 1].
                score = max(-1.0, min(1.0, score))
                grouped[entry.library.slug].append((entry, score))
            for matches in grouped.values():
                matches.sort(key=lambda item: (-item[1], item[0].passage.id))
            ranked = sorted(grouped, key=lambda slug: (-grouped[slug][0][1], slug))[:query.top_k]
            for rank, slug in enumerate(ranked, start=1):
                matches = grouped[slug][:query.evidence_k]
                best = matches[0][0]
                hits.append(SemanticLibraryHit(
                    library=best.library, category=best.category, snapshot_id=best.snapshot_id,
                    rank=rank, score=matches[0][1],
                    evidence=tuple(entry.evidence(score) for entry, score in matches),
                ))
        return SemanticSearchResponse(
            query=query, analysis=self.analysis, snapshot_ids=self.snapshot_ids,
            index_counts=self.counts, eligible_counts=eligible_counts, hits=tuple(hits),
        )
