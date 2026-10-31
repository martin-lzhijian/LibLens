"""Library-level Reciprocal Rank Fusion and in-memory hybrid retrieval."""

from __future__ import annotations

import math
from collections import defaultdict
from collections.abc import Sequence
from dataclasses import dataclass

from pydantic import TypeAdapter

from liblens.lexical import LexicalIndex
from liblens.models import Identifier
from liblens.search import (
    BM25_LUCENE,
    BM25Config,
    FiniteScore,
    HybridLibraryHit,
    HybridPassageEvidence,
    HybridSearchResponse,
    IndexCounts,
    LibraryHit,
    PositiveInt,
    RRFConfig,
    SearchQuery,
    SemanticLibraryHit,
)
from liblens.semantic import SemanticIndex

_RANKING = TypeAdapter(tuple[tuple[Identifier, FiniteScore], ...])
_CUTOFF = TypeAdapter(PositiveInt)
_DEFAULT_RRF = RRFConfig()


def reciprocal_rank_fusion(
    rankings: Sequence[Sequence[tuple[str, float]]], *, k: int = 60, top_k: int | None = None,
) -> tuple[tuple[str, float], ...]:
    """Fuse complete ordered library rankings using 1/(k + one-based rank).

    Component scores are validated but never compared or added. An absent library
    contributes zero. Callers provide untruncated component rankings; top_k is
    applied only after fusion. Equal fused scores are ordered by library slug.
    """
    config = RRFConfig(k=k)
    cutoff = _CUTOFF.validate_python(top_k) if top_k is not None else None
    contributions = defaultdict(list)
    for ranking in rankings:
        validated = _RANKING.validate_python(ranking)
        slugs = [slug for slug, _ in validated]
        if len(slugs) != len(set(slugs)):
            raise ValueError("Component rankings cannot contain duplicate libraries")
        for rank, (slug, _) in enumerate(validated, start=1):
            contributions[slug].append(1 / (config.k + rank))
    fused = ((slug, math.fsum(values)) for slug, values in contributions.items())
    return tuple(sorted(fused, key=lambda item: (-item[1], item[0]))[:cutoff])


def _merge_evidence(
    lexical: LibraryHit | None, semantic: SemanticLibraryHit | None, evidence_k: int,
) -> tuple[HybridPassageEvidence, ...]:
    """Deduplicate by passage and order by best within-branch rank, then passage ID."""
    merged = {}
    for name, hit in (("bm25", lexical), ("semantic", semantic)):
        if hit is None:
            continue
        for rank, item in enumerate(hit.evidence, start=1):
            fields = item.model_dump(exclude={"score"})
            values = merged.setdefault(item.passage_id, fields)
            values[f"{name}_score"] = item.score
            values[f"{name}_rank"] = rank
    evidence = [HybridPassageEvidence.model_validate(values) for values in merged.values()]
    return tuple(sorted(evidence, key=lambda item: (item.best_rank, item.passage_id))[:evidence_k])


@dataclass(frozen=True)
class HybridIndex:
    """Compose matching frozen indices; BM25 statistics and scoring remain unchanged.

    Counts use the lexical index's diagnostic tokenization. Component passage
    scores remain in evidence; hit.score is exclusively the library RRF score.
    """

    lexical: LexicalIndex
    semantic: SemanticIndex

    def __post_init__(self) -> None:
        if self.lexical.snapshot_ids != self.semantic.snapshot_ids:
            raise ValueError("Hybrid indices must use the same snapshot selection")

    @property
    def snapshot_ids(self) -> tuple[str, ...]:
        return self.lexical.snapshot_ids

    @property
    def counts(self) -> IndexCounts:
        return self.lexical.counts

    def search(
        self, query: SearchQuery, *, scoring: BM25Config = BM25_LUCENE,
        rrf: RRFConfig = _DEFAULT_RRF, query_vector: Sequence[float] | None = None,
    ) -> HybridSearchResponse:
        scoring = BM25Config.model_validate(scoring.model_dump())
        rrf = RRFConfig.model_validate(rrf.model_dump())
        # Both branches must rank all libraries before applying the caller's cutoff.
        complete = SearchQuery.model_validate(query.model_dump() | {"top_k": self.counts.libraries})
        lexical = self.lexical.search(complete, scoring=scoring)
        semantic = self.semantic.search(complete, query_vector=query_vector)
        ranked = reciprocal_rank_fusion(
            (lexical.ranking(), semantic.ranking()), k=rrf.k, top_k=query.top_k,
        )
        lexical_hits = {hit.library.slug: hit for hit in lexical.hits}
        semantic_hits = {hit.library.slug: hit for hit in semantic.hits}
        hits = []
        for rank, (slug, score) in enumerate(ranked, start=1):
            lexical_hit = lexical_hits.get(slug)
            semantic_hit = semantic_hits.get(slug)
            source = lexical_hit if lexical_hit is not None else semantic_hit
            hits.append(HybridLibraryHit(
                library=source.library, category=source.category, snapshot_id=source.snapshot_id,
                rank=rank, score=score,
                bm25_rank=lexical_hit.rank if lexical_hit is not None else None,
                semantic_rank=semantic_hit.rank if semantic_hit is not None else None,
                evidence=_merge_evidence(lexical_hit, semantic_hit, query.evidence_k),
            ))
        return HybridSearchResponse(
            query=query, analysis=self.lexical.analysis, scoring=rrf, bm25_scoring=scoring,
            semantic_analysis=self.semantic.analysis, snapshot_ids=self.snapshot_ids,
            index_counts=self.counts, eligible_counts=lexical.eligible_counts, hits=tuple(hits),
        )
