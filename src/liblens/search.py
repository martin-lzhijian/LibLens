from __future__ import annotations

from types import MappingProxyType
from typing import Annotated, Literal, Self, get_args

from pydantic import Field, model_validator

from liblens.models import Digest, Identifier, LibrarySpec, Record

CanonicalCategory = Literal[
    "HTTP and networking",
    "Serialization and validation",
    "Document parsing and extraction",
    "Databases and storage",
    "Text processing and retrieval",
    "Data pipelines and workflow orchestration",
]
CATEGORIES: tuple[CanonicalCategory, ...] = get_args(CanonicalCategory)
CATEGORY_ALIASES = MappingProxyType({
    **{category.casefold(): category for category in CATEGORIES},
    "web crawling and extraction": "HTTP and networking",
    "document processing": "Document parsing and extraction",
    "vector database": "Databases and storage",
    "natural language processing": "Text processing and retrieval",
    "workflow orchestration": "Data pipelines and workflow orchestration",
})


def canonical_category(category: str) -> CanonicalCategory:
    """Project legacy metadata without changing the frozen source library."""
    try:
        return CATEGORY_ALIASES[category.strip().casefold()]
    except KeyError:
        raise ValueError(f"Unknown search category: {category!r}") from None


class AnalysisConfig(Record):
    tokenizer_version: Literal["lexical-v1"] = "lexical-v1"
    include_headings: bool = Field(default=True, strict=True)
    category_policy_version: Literal["categories-v1"] = "categories-v1"


class BM25Config(Record):
    k1: float = Field(default=1.2, ge=0, allow_inf_nan=False, strict=True)
    b: float = Field(default=0.75, ge=0, le=1, allow_inf_nan=False, strict=True)


BM25_STARTER = BM25Config(k1=0.9, b=0.4)
BM25_LUCENE = BM25Config(k1=1.2, b=0.75)
BM25_MP1_TUNED = BM25Config(k1=2.0, b=1.0)

PositiveInt = Annotated[int, Field(gt=0, strict=True)]
PositiveScore = Annotated[float, Field(gt=0, allow_inf_nan=False)]
FiniteScore = Annotated[float, Field(allow_inf_nan=False, strict=True)]
CosineScore = Annotated[float, Field(ge=-1, le=1, allow_inf_nan=False, strict=True)]


class SearchQuery(Record):
    text: str
    category: CanonicalCategory | None = None
    top_k: PositiveInt = 10
    evidence_k: PositiveInt = 3


class CodeSnippet(Record):
    text: str
    language: str | None = None
    variant: str | None = None
    source_sha256: Digest
    source_url: str


class EvidenceSource(Record):
    snapshot_id: Digest
    document_id: Digest
    passage_id: Digest
    page_title: str
    heading_path: tuple[str, ...]
    text: str
    display_content: str
    source_url: str
    code_snippets: tuple[CodeSnippet, ...] = ()


class PassageEvidence(EvidenceSource):
    score: PositiveScore


class LibraryHit(Record):
    library: LibrarySpec
    category: CanonicalCategory
    snapshot_id: Digest
    rank: PositiveInt
    score: PositiveScore
    evidence: tuple[PassageEvidence, ...] = Field(min_length=1)

    @model_validator(mode="after")
    def consistent_evidence(self) -> Self:
        if self.score != self.evidence[0].score:
            raise ValueError("Library score must equal its first evidence score")
        if any(item.snapshot_id != self.snapshot_id for item in self.evidence):
            raise ValueError("Evidence must belong to the library snapshot")
        order = [(-item.score, item.passage_id) for item in self.evidence]
        if order != sorted(order):
            raise ValueError("Evidence must be ordered by descending score and passage ID")
        return self


class IndexCounts(Record):
    libraries: int = Field(ge=0, strict=True)
    documents: int = Field(ge=0, strict=True)
    passages: int = Field(ge=0, strict=True)
    tokens: int = Field(ge=0, strict=True)


class SearchResponse(Record):
    query: SearchQuery
    analysis: AnalysisConfig
    scoring: BM25Config
    snapshot_ids: tuple[Digest, ...]
    index_counts: IndexCounts
    eligible_counts: IndexCounts
    hits: tuple[LibraryHit, ...]

    def ranking(self) -> tuple[tuple[Identifier, float], ...]:
        return tuple((hit.library.slug, hit.score) for hit in self.hits)


class SemanticAnalysisConfig(Record):
    include_headings: bool = Field(default=True, strict=True)
    category_policy_version: Literal["categories-v1"] = "categories-v1"


class RRFConfig(Record):
    k: int = Field(default=60, ge=0, strict=True)


# Upper bound for user-supplied RRF k (CLI and API). Above roughly 4.5e15 adjacent ranks
# fuse to equal floats and every library ties. Not enforced on RRFConfig itself, which
# is persisted in evaluation results that must stay readable.
MAX_RRF_K = 10_000


class SemanticPassageEvidence(EvidenceSource):
    score: CosineScore


class SemanticLibraryHit(Record):
    library: LibrarySpec
    category: CanonicalCategory
    snapshot_id: Digest
    rank: PositiveInt
    score: CosineScore
    evidence: tuple[SemanticPassageEvidence, ...] = Field(min_length=1)

    @model_validator(mode="after")
    def consistent_evidence(self) -> Self:
        if self.score != self.evidence[0].score:
            raise ValueError("Library score must equal its first evidence score")
        if any(item.snapshot_id != self.snapshot_id for item in self.evidence):
            raise ValueError("Evidence must belong to the library snapshot")
        order = [(-item.score, item.passage_id) for item in self.evidence]
        if order != sorted(order):
            raise ValueError("Evidence must be ordered by descending score and passage ID")
        return self


class SemanticSearchResponse(Record):
    mode: Literal["semantic"] = "semantic"
    query: SearchQuery
    analysis: SemanticAnalysisConfig
    scoring: Literal["cosine"] = "cosine"
    snapshot_ids: tuple[Digest, ...]
    index_counts: IndexCounts
    eligible_counts: IndexCounts
    hits: tuple[SemanticLibraryHit, ...]

    def ranking(self) -> tuple[tuple[Identifier, float], ...]:
        return tuple((hit.library.slug, hit.score) for hit in self.hits)


class HybridPassageEvidence(EvidenceSource):
    """Original branch scores and within-library passage ranks; no fused passage score."""

    bm25_score: PositiveScore | None = None
    semantic_score: CosineScore | None = None
    bm25_rank: PositiveInt | None = None
    semantic_rank: PositiveInt | None = None

    @model_validator(mode="after")
    def consistent_components(self) -> Self:
        for score, rank in ((self.bm25_score, self.bm25_rank),
                            (self.semantic_score, self.semantic_rank)):
            if (score is None) != (rank is None):
                raise ValueError("Each evidence component requires both a score and a rank")
        if self.bm25_rank is None and self.semantic_rank is None:
            raise ValueError("Evidence requires at least one retrieval component")
        return self

    @property
    def best_rank(self) -> int:
        return min(rank for rank in (self.bm25_rank, self.semantic_rank) if rank is not None)


class HybridLibraryHit(Record):
    library: LibrarySpec
    category: CanonicalCategory
    snapshot_id: Digest
    rank: PositiveInt
    score: PositiveScore
    bm25_rank: PositiveInt | None = None
    semantic_rank: PositiveInt | None = None
    evidence: tuple[HybridPassageEvidence, ...] = Field(min_length=1)

    @model_validator(mode="after")
    def consistent_evidence(self) -> Self:
        if self.bm25_rank is None and self.semantic_rank is None:
            raise ValueError("Library requires at least one retrieval component")
        if any(item.snapshot_id != self.snapshot_id for item in self.evidence):
            raise ValueError("Evidence must belong to the library snapshot")
        if len({item.passage_id for item in self.evidence}) != len(self.evidence):
            raise ValueError("Hybrid evidence must contain unique passages")
        order = [(item.best_rank, item.passage_id) for item in self.evidence]
        if order != sorted(order):
            raise ValueError("Hybrid evidence must be ordered by best branch rank and passage ID")
        return self


class HybridSearchResponse(Record):
    mode: Literal["hybrid"] = "hybrid"
    query: SearchQuery
    analysis: AnalysisConfig
    scoring: RRFConfig
    semantic_analysis: SemanticAnalysisConfig
    bm25_scoring: BM25Config
    snapshot_ids: tuple[Digest, ...]
    index_counts: IndexCounts
    eligible_counts: IndexCounts
    hits: tuple[HybridLibraryHit, ...]

    def ranking(self) -> tuple[tuple[Identifier, float], ...]:
        return tuple((hit.library.slug, hit.score) for hit in self.hits)
