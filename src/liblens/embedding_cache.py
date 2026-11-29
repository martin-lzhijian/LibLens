"""Small, validated JSONL embedding artifacts, separate from frozen corpus bundles."""

from __future__ import annotations

import math
import os
import tempfile
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path
from types import MappingProxyType
from typing import Literal

from pydantic import Field

from liblens.artifacts import IntegrityError, _json, _safe_read, validate_corpus
from liblens.embeddings import (
    DEFAULT_EMBEDDING_CONFIG,
    BGEEncoder,
    EmbeddingConfig,
    PassageEncoder,
    passage_text,
)
from liblens.models import Corpus, Digest, Record, canonical, digest, jsonl
from liblens.search import FiniteScore, canonical_category
from liblens.semantic import SemanticIndex, _unit_vector

DEFAULT_EMBEDDING_CACHE = Path("data/embeddings")


class PassageEmbedding(Record):
    passage_id: Digest
    document_id: Digest
    content_hash: Digest
    input_sha256: Digest
    vector: tuple[FiniteScore, ...] = Field(min_length=1)


class EmbeddingManifest(Record):
    schema_version: Literal[1] = 1
    snapshot_id: Digest
    config: EmbeddingConfig
    runtime_versions: tuple[tuple[str, str], ...]
    rows: int = Field(gt=0, strict=True)
    vectors_sha256: Digest
    vectors_size: int = Field(gt=0, strict=True)


@dataclass(frozen=True)
class PreparedEmbeddings:
    config: EmbeddingConfig
    manifests: tuple[EmbeddingManifest, ...]
    vectors: Mapping[str, tuple[float, ...]]


def _selection(corpora: tuple[Corpus, ...]) -> tuple[Corpus, ...]:
    if not corpora:
        raise ValueError("Select at least one corpus")
    slugs = [corpus.manifest.capture.spec.library.slug for corpus in corpora]
    if len(slugs) != len(set(slugs)):
        raise ValueError("Select only one snapshot per library")
    passage_ids = [passage.id for corpus in corpora for passage in corpus.passages]
    if len(passage_ids) != len(set(passage_ids)):
        raise ValueError("Passage IDs must be unique across selected corpora")
    for corpus in corpora:
        validate_corpus(corpus)
        canonical_category(corpus.manifest.capture.spec.library.category)
    return tuple(sorted(corpora, key=lambda corpus: corpus.manifest.capture.spec.library.slug))


def embedding_path(cache_dir: Path, snapshot_id: str, config: EmbeddingConfig) -> Path:
    # Validate before composing a filesystem path, including callers using this helper directly.
    from pydantic import TypeAdapter

    snapshot_id = TypeAdapter(Digest).validate_python(snapshot_id)
    config = EmbeddingConfig.model_validate(config.model_dump())
    return Path(cache_dir) / snapshot_id / config.fingerprint


class EmbeddingCacheMissing(FileNotFoundError):
    """No prepared entry exists for a snapshot and encoding configuration."""


def _parse(model, raw: bytes, corpus: Corpus):
    try:
        return model.model_validate(_json(raw))
    except IntegrityError:
        raise
    except ValueError as error:  # malformed JSON or schema (JSONDecodeError, ValidationError)
        raise IntegrityError(
            f"Malformed embedding cache entry for snapshot {corpus.snapshot_id}; "
            "remove that entry and prepare it again"
        ) from error


def _read(corpus: Corpus, path: Path, config: EmbeddingConfig):
    # Only a wholly absent entry means "prepare first". A present but incomplete entry
    # is corrupt: prepare would refuse to overwrite it, so reporting it as missing loops.
    if not path.exists() and not path.is_symlink():
        raise EmbeddingCacheMissing(f"No prepared embeddings for snapshot {corpus.snapshot_id}")
    try:
        raw_manifest = _safe_read(path / "manifest.json", path)
        body = _safe_read(path / "vectors.jsonl", path)
    except FileNotFoundError as error:
        raise IntegrityError(
            f"Incomplete embedding cache entry for snapshot {corpus.snapshot_id}; "
            "remove that entry and prepare it again"
        ) from error
    except OSError as error:
        # E.g. the entry path is a regular file. Never echo the OS message (absolute paths).
        raise IntegrityError(
            f"Unreadable embedding cache entry for snapshot {corpus.snapshot_id}; "
            "remove that entry and prepare it again"
        ) from error
    # Every corrupt entry must fail as IntegrityError, so callers degrade semantic search
    # alike whichever file was damaged, instead of only for some kinds of damage.
    manifest = _parse(EmbeddingManifest, raw_manifest, corpus)
    if manifest.snapshot_id != corpus.snapshot_id or manifest.config != config:
        raise IntegrityError("Embedding cache snapshot or encoding configuration mismatch")
    if raw_manifest != canonical(manifest) + b"\n":
        raise IntegrityError("Noncanonical embedding manifest")
    if len(body) != manifest.vectors_size or digest(body) != manifest.vectors_sha256:
        raise IntegrityError("Embedding vector file checksum mismatch")
    rows = tuple(_parse(PassageEmbedding, line, corpus) for line in body.splitlines())
    passages = sorted(corpus.passages, key=lambda passage: passage.id)
    if manifest.rows != len(rows) or len(rows) != len(passages):
        raise IntegrityError("Embedding cache row count mismatch")
    if jsonl(rows) != body:
        raise IntegrityError("Noncanonical embedding vectors")
    for row, passage in zip(rows, passages, strict=True):
        expected = (passage.id, passage.document_id, passage.content_hash,
                    digest(passage_text(passage, config).encode("utf-8")))
        if (row.passage_id, row.document_id, row.content_hash, row.input_sha256) != expected:
            raise IntegrityError("Embedding cache passage membership or input digest mismatch")
        if len(row.vector) != config.dimension:
            raise IntegrityError("Embedding cache vector dimension mismatch")
        if not math.isclose(math.hypot(*row.vector), 1, rel_tol=0, abs_tol=1e-6):
            raise IntegrityError("Embedding cache vectors must have unit norm")
    return manifest, rows


def _publish(path: Path, manifest: EmbeddingManifest, rows: tuple[PassageEmbedding, ...]) -> None:
    # Publish the two files together. File fsync + directory rename works on Windows
    # as well as POSIX; directory fsync is deliberately not required for this cache.
    for part in (path, *path.parents):
        if part.is_symlink():
            raise IntegrityError("Symlink embedding cache destination")
    path.parent.mkdir(parents=True, exist_ok=True)
    files = {"manifest.json": canonical(manifest) + b"\n", "vectors.jsonl": jsonl(rows)}
    with tempfile.TemporaryDirectory(prefix=".pending-", dir=path.parent) as temporary:
        stage = Path(temporary)
        for name, body in files.items():
            with (stage / name).open("wb") as output:
                output.write(body)
                output.flush()
                os.fsync(output.fileno())
        try:
            os.rename(stage, path)
        except OSError:
            if not path.is_dir() or any(_safe_read(path / name, path) != body
                                        for name, body in files.items()):
                raise


def prepare_embeddings(
    corpora: tuple[Corpus, ...], *, cache_dir: Path = DEFAULT_EMBEDDING_CACHE,
    encoder: PassageEncoder | None = None,
) -> PreparedEmbeddings:
    """Generate missing per-snapshot artifacts; verify/reuse existing ones without encoding.

    Existing corrupt artifacts fail instead of being overwritten. Download model
    weights explicitly with prepare_bge_model() before using the default encoder.
    """
    corpora = _selection(corpora)
    encoder = encoder if encoder is not None else BGEEncoder()
    config = EmbeddingConfig.model_validate(encoder.config.model_dump())
    for corpus in corpora:
        path = embedding_path(cache_dir, corpus.snapshot_id, config)
        if path.exists():
            _read(corpus, path, config)
            continue
        passages = sorted(corpus.passages, key=lambda passage: passage.id)
        texts = tuple(passage_text(passage, config) for passage in passages)
        encoded = tuple(encoder.encode_passages(texts))
        if len(encoded) != len(passages):
            raise ValueError("Encoder must return one vector per passage")
        rows = tuple(PassageEmbedding(
            passage_id=passage.id, document_id=passage.document_id,
            content_hash=passage.content_hash, input_sha256=digest(text.encode("utf-8")),
            vector=_unit_vector(vector),
        ) for passage, text, vector in zip(passages, texts, encoded, strict=True))
        if any(len(row.vector) != config.dimension for row in rows):
            raise ValueError("Encoder vector dimension must match its encoding configuration")
        body = jsonl(rows)
        manifest = EmbeddingManifest(
            snapshot_id=corpus.snapshot_id, config=config,
            runtime_versions=encoder.runtime_versions, rows=len(rows),
            vectors_sha256=digest(body), vectors_size=len(body),
        )
        _publish(path, manifest, rows)
    return load_embeddings(corpora, cache_dir=cache_dir, config=config)


def load_embeddings(
    corpora: tuple[Corpus, ...], *, cache_dir: Path = DEFAULT_EMBEDDING_CACHE,
    config: EmbeddingConfig = DEFAULT_EMBEDDING_CONFIG,
) -> PreparedEmbeddings:
    """Read/validate prepared vectors without importing model packages or accessing the network."""
    config = EmbeddingConfig.model_validate(config.model_dump())
    manifests = []
    vectors = {}
    for corpus in _selection(corpora):
        manifest, rows = _read(corpus, embedding_path(cache_dir, corpus.snapshot_id, config), config)
        manifests.append(manifest)
        vectors.update((row.passage_id, row.vector) for row in rows)
    return PreparedEmbeddings(config, tuple(manifests), MappingProxyType(vectors))


@dataclass(frozen=True)
class _QueryEncoder:
    encoder: PassageEncoder

    def encode(self, texts: Sequence[str]) -> Sequence[Sequence[float]]:
        return self.encoder.encode_queries(texts)


def load_semantic_index(
    corpora: tuple[Corpus, ...], *, cache_dir: Path = DEFAULT_EMBEDDING_CACHE,
    encoder: PassageEncoder | None = None,
) -> SemanticIndex:
    """Use cached passage vectors and query-only encoding with the matching configuration.

    The default BGE adapter is lazy and local-only. For vectors-only use, load
    embeddings and pass prepared.vectors to SemanticIndex directly.
    """
    encoder = encoder if encoder is not None else BGEEncoder()
    prepared = load_embeddings(corpora, cache_dir=cache_dir, config=encoder.config)
    return SemanticIndex(
        corpora, vectors=prepared.vectors, encoder=_QueryEncoder(encoder),
        analysis=prepared.config.analysis,
    )
