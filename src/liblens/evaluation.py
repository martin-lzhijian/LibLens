"""Library-level evaluation using MP1's linear gains and fixed precision denominator.

Unlike MP1's fallback zero, an unavailable mean is None. Snapshot assertions
freeze membership, not how a caller discovered the snapshots. A held-out split
label records intent; it cannot certify that queries or judgments never leaked.
"""

from __future__ import annotations

import math
from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import Annotated, Literal, Self

from pydantic import Field, StringConstraints, TypeAdapter, model_validator

from liblens.embeddings import EmbeddingConfig, PassageEncoder
from liblens.hybrid import HybridIndex
from liblens.lexical import LexicalIndex
from liblens.models import Corpus, Digest, Identifier, Record, canonical, identify
from liblens.search import (
    AnalysisConfig,
    BM25Config,
    CanonicalCategory,
    PositiveInt,
    RRFConfig,
    SearchQuery,
    SemanticAnalysisConfig,
)
from liblens.semantic import SemanticIndex

QueryId = Annotated[str, StringConstraints(strict=True, pattern=r"\S")]
Grade = Annotated[int, Field(strict=True, ge=0, le=2)]
FiniteScore = Annotated[float, Field(strict=True, allow_inf_nan=False)]
UnitScore = Annotated[float, Field(strict=True, ge=0, le=1, allow_inf_nan=False)]
Ranking = tuple[tuple[Identifier, FiniteScore], ...]
Rankings = Mapping[str, Sequence[tuple[str, float]]]
Qrels = Mapping[str, Mapping[str, int]]
Split = Literal["development", "held-out"]

_RANKINGS = TypeAdapter(dict[QueryId, Ranking])
_QRELS = TypeAdapter(dict[QueryId, dict[Identifier, Grade]])
_SNAPSHOTS = TypeAdapter(tuple[Digest, ...])
_K = TypeAdapter(PositiveInt)
_SPLIT = TypeAdapter(Split)
_DEFAULT_BM25 = BM25Config()
_DEFAULT_RRF = RRFConfig()


class EvaluationQuery(Record):
    text: str
    category: CanonicalCategory | None = None


class QueryMetric(Record):
    query_id: QueryId
    value: UnitScore


class MetricExclusion(Record):
    query_id: QueryId
    reason: Literal["unjudged", "zero_idcg"]


class MetricSummary(Record):
    mean: UnitScore | None
    eligible_count: Annotated[int, Field(strict=True, ge=0)]
    excluded: tuple[MetricExclusion, ...]
    per_query: tuple[QueryMetric, ...]

    @model_validator(mode="after")
    def consistent_population(self) -> Self:
        ids = [item.query_id for item in (*self.per_query, *self.excluded)]
        if len(ids) != len(set(ids)):
            raise ValueError("Metric query IDs must be unique")
        if self.eligible_count != len(self.per_query):
            raise ValueError("Metric eligible count must match per-query values")
        if (self.mean is None) != (self.eligible_count == 0):
            raise ValueError("Unavailable means require an empty eligible population")
        return self


class EvaluationMetrics(Record):
    ndcg: MetricSummary
    precision: MetricSummary


class MetricConventions(Record):
    version: Literal["mp1-linear-v1"] = "mp1-linear-v1"
    gain: Literal["linear"] = "linear"
    discount: Literal["log2(rank+1)"] = "log2(rank+1)"
    unjudged_library_gain: Literal[0] = 0
    ndcg_exclusions: tuple[Literal["unjudged"], Literal["zero_idcg"]] = (
        "unjudged", "zero_idcg",
    )
    precision_exclusions: tuple[Literal["unjudged"]] = ("unjudged",)
    precision_relevance: Literal["grade>0"] = "grade>0"
    precision_denominator: Literal["k"] = "k"
    unavailable_mean: Literal["null"] = "null"
    aggregation: Literal["macro-mean"] = "macro-mean"
    verification_absolute_tolerance: Literal[1e-12] = 1e-12


class EvaluatedQuery(Record):
    query_id: QueryId
    query: EvaluationQuery
    ranking: Ranking


class EvaluationResult(Record):
    kind: Literal["evaluation"] = "evaluation"
    version: Literal["evaluation-v1"] = "evaluation-v1"
    analysis: AnalysisConfig
    scoring: BM25Config
    snapshot_ids: tuple[Digest, ...]
    query_digest: Digest
    judgment_digest: Digest
    split: Split
    k: PositiveInt
    evidence_k: Literal[1] = 1
    conventions: MetricConventions = MetricConventions()
    queries: tuple[EvaluatedQuery, ...]
    metrics: EvaluationMetrics

    @property
    def rankings(self) -> dict[str, Ranking]:
        """Return a new mapping without sorting or rounding the stored rankings."""
        return {item.query_id: item.ranking for item in self.queries}

    @model_validator(mode="after")
    def consistent_inputs(self) -> Self:
        _validate_snapshots(self.snapshot_ids)
        ids = [item.query_id for item in self.queries]
        if len(ids) != len(set(ids)):
            raise ValueError("Evaluation query IDs must be unique")
        _validate_hits(self.rankings)
        if any(len(item.ranking) > self.k for item in self.queries):
            raise ValueError("Saved rankings cannot exceed the shared cutoff k")
        queries = {item.query_id: item.query for item in self.queries}
        if self.query_digest != identify("evaluation-queries-v1", queries):
            raise ValueError("Query digest does not match saved queries")
        for summary in (self.metrics.ndcg, self.metrics.precision):
            population = {item.query_id for item in (*summary.per_query, *summary.excluded)}
            if population != set(ids):
                raise ValueError("Metric population must cover every query")
        return self


class RetrievalEvaluationResult(EvaluationResult):
    """Semantic/hybrid results use a separate kind; BM25 v1 artifacts stay unchanged."""

    kind: Literal["retrieval-evaluation"] = "retrieval-evaluation"
    version: Literal["retrieval-evaluation-v1"] = "retrieval-evaluation-v1"
    mode: Literal["semantic", "hybrid"]
    analysis: SemanticAnalysisConfig | AnalysisConfig
    scoring: BM25Config | None
    embedding_config: EmbeddingConfig
    rrf: RRFConfig | None = None

    @model_validator(mode="after")
    def consistent_retrieval(self) -> Self:
        if self.mode == "semantic":
            if self.scoring is not None or self.rrf is not None:
                raise ValueError("Semantic evaluation cannot declare BM25 or RRF scoring")
            if self.analysis != self.embedding_config.analysis:
                raise ValueError("Semantic analysis must match the embedding configuration")
        elif self.scoring is None or self.rrf is None or not isinstance(self.analysis, AnalysisConfig):
            raise ValueError("Hybrid evaluation requires lexical analysis, BM25 and RRF settings")
        return self


class SweepResult(Record):
    kind: Literal["sweep"] = "sweep"
    version: Literal["sweep-v1"] = "sweep-v1"
    runs: tuple[EvaluationResult, ...] = Field(min_length=1)

    @model_validator(mode="after")
    def consistent_runs(self) -> Self:
        first = self.runs[0]
        settings = [(run.scoring.k1, run.scoring.b) for run in self.runs]
        if len(settings) != len(set(settings)):
            raise ValueError("Sweep configurations must be unique")
        for run in self.runs:
            if run.split != "development":
                raise ValueError("Sweeps are development-only")
            if not run.metrics.ndcg.eligible_count:
                raise ValueError("Sweeps require eligible NDCG queries")
            if (
                run.analysis != first.analysis
                or run.snapshot_ids != first.snapshot_ids
                or run.query_digest != first.query_digest
                or run.judgment_digest != first.judgment_digest
                or run.k != first.k
                or tuple(item.query_id for item in run.queries)
                != tuple(item.query_id for item in first.queries)
            ):
                raise ValueError("Sweep runs must share analysis, corpus, queries, judgments and k")
        return self


_SAVED_RESULT = TypeAdapter(Annotated[EvaluationResult | SweepResult | RetrievalEvaluationResult, Field(discriminator="kind")])


def _validate_hits(rankings: Mapping[str, Ranking]) -> None:
    for ranking in rankings.values():
        slugs = [slug for slug, _ in ranking]
        if len(slugs) != len(set(slugs)):
            raise ValueError("Rankings cannot contain duplicate library hits")


def _validate_qrels(qrels: Qrels, query_ids: Mapping[str, object]) -> dict[str, dict[str, int]]:
    validated = _QRELS.validate_python(qrels)
    if not validated.keys() <= query_ids.keys():
        raise ValueError("Qrel query IDs must be a subset of query IDs")
    return validated


def _dcg(relevances: Sequence[int], k: int) -> float:
    return math.fsum(grade / math.log2(rank + 2) for rank, grade in enumerate(relevances[:k]))


def dcg(relevances: Sequence[int], k: int = 10) -> float:
    """Compute linear-gain DCG, validating even grades beyond the cutoff."""
    cutoff = _K.validate_python(k)
    grades = TypeAdapter(tuple[Grade, ...]).validate_python(relevances)
    return _dcg(grades, cutoff)


def _summary(values: list[QueryMetric], excluded: list[MetricExclusion]) -> MetricSummary:
    return MetricSummary(
        mean=math.fsum(item.value for item in values) / len(values) if values else None,
        eligible_count=len(values), excluded=tuple(excluded), per_query=tuple(values),
    )


def _metrics(rankings: Mapping[str, Ranking], qrels: Qrels, k: int) -> EvaluationMetrics:
    ndcg_values, precision_values = [], []
    ndcg_excluded, precision_excluded = [], []
    for query_id, ranking in rankings.items():
        if query_id not in qrels:
            exclusion = MetricExclusion(query_id=query_id, reason="unjudged")
            ndcg_excluded.append(exclusion)
            precision_excluded.append(exclusion)
            continue
        judgments = qrels[query_id]
        gains = [judgments.get(slug, 0) for slug, _ in ranking[:k]]
        precision_values.append(QueryMetric(query_id=query_id, value=sum(g > 0 for g in gains) / k))
        ideal = _dcg(sorted(judgments.values(), reverse=True), k)
        if ideal == 0:
            ndcg_excluded.append(MetricExclusion(query_id=query_id, reason="zero_idcg"))
        else:
            ndcg_values.append(QueryMetric(query_id=query_id, value=_dcg(gains, k) / ideal))
    return EvaluationMetrics(
        ndcg=_summary(ndcg_values, ndcg_excluded),
        precision=_summary(precision_values, precision_excluded),
    )


def evaluate_rankings(rankings: Rankings, qrels: Qrels, k: int = 10) -> EvaluationMetrics:
    """Evaluate ordered rankings without an index, file access, or score sorting."""
    cutoff = _K.validate_python(k)
    validated = _RANKINGS.validate_python(rankings)
    _validate_hits(validated)
    judgments = _validate_qrels(qrels, validated)
    return _metrics(validated, judgments, cutoff)


def compute_ndcg(results: Rankings, qrels: Qrels, k: int = 10) -> MetricSummary:
    return evaluate_rankings(results, qrels, k).ndcg


def compute_precision(results: Rankings, qrels: Qrels, k: int = 10) -> MetricSummary:
    return evaluate_rankings(results, qrels, k).precision


def _validate_snapshots(snapshot_ids: Sequence[str]) -> tuple[str, ...]:
    snapshots = _SNAPSHOTS.validate_python(snapshot_ids)
    if not snapshots or len(snapshots) != len(set(snapshots)):
        raise ValueError("Snapshot IDs must be nonempty and unique")
    return snapshots


def _validate_batch(
    index: LexicalIndex | SemanticIndex | HybridIndex, queries: Mapping[str, EvaluationQuery], qrels: Qrels,
    snapshot_ids: Sequence[str], split: Split, k: int,
) -> tuple[dict[str, EvaluationQuery], dict[str, dict[str, int]]]:
    _K.validate_python(k)
    _SPLIT.validate_python(split)
    snapshots = _validate_snapshots(snapshot_ids)
    if set(snapshots) != set(index.snapshot_ids):
        raise ValueError("Explicit snapshot IDs must exactly match index membership")
    validated = {}
    for query_id, query in queries.items():
        TypeAdapter(QueryId).validate_python(query_id)
        if not isinstance(query, EvaluationQuery):
            raise ValueError("Queries must be EvaluationQuery records without individual cutoffs")
        validated[query_id] = EvaluationQuery.model_validate(query.model_dump())
    return validated, _validate_qrels(qrels, validated)


def _validate_config(scoring: BM25Config) -> BM25Config:
    if not isinstance(scoring, BM25Config):
        raise ValueError("Scoring must be a BM25Config record")
    return BM25Config.model_validate(scoring.model_dump())


def _evaluate(
    index: LexicalIndex, queries: Mapping[str, EvaluationQuery], qrels: Qrels,
    scoring: BM25Config, split: Split, k: int,
) -> EvaluationResult:
    evaluated = tuple(EvaluatedQuery(
        query_id=query_id, query=query,
        ranking=index.search(SearchQuery(
            text=query.text, category=query.category, top_k=k, evidence_k=1,
        ), scoring=scoring).ranking(),
    ) for query_id, query in queries.items())
    rankings = {item.query_id: item.ranking for item in evaluated}
    return EvaluationResult(
        analysis=index.analysis, scoring=scoring, snapshot_ids=index.snapshot_ids,
        query_digest=identify("evaluation-queries-v1", queries),
        judgment_digest=identify("evaluation-qrels-v1", qrels),
        split=split, k=k, queries=evaluated, metrics=evaluate_rankings(rankings, qrels, k),
    )


def evaluate(
    index: LexicalIndex, queries: Mapping[str, EvaluationQuery], qrels: Qrels, *,
    snapshot_ids: Sequence[str], scoring: BM25Config, split: Split, k: int = 10,
) -> EvaluationResult:
    """Evaluate one frozen setting. A held-out label cannot certify no leakage."""
    queries, judgments = _validate_batch(index, queries, qrels, snapshot_ids, split, k)
    config = _validate_config(scoring)
    return _evaluate(index, queries, judgments, config, split, k)


def evaluate_retrieval(
    index: SemanticIndex | HybridIndex, queries: Mapping[str, EvaluationQuery], qrels: Qrels, *,
    snapshot_ids: Sequence[str], embedding_config: EmbeddingConfig,
    split: Split, k: int = 10, scoring: BM25Config | None = None, rrf: RRFConfig | None = None,
) -> RetrievalEvaluationResult:
    """Evaluate a prepared index; callers assert the configuration used for its vectors.

    Prefer compare_retrieval() when loading cached vectors, which binds this metadata
    to the validated cache configuration. This function never prepares embeddings.
    """
    if not isinstance(index, (SemanticIndex, HybridIndex)):
        raise ValueError("Use evaluate() for BM25 indices")
    queries, judgments = _validate_batch(index, queries, qrels, snapshot_ids, split, k)
    config = EmbeddingConfig.model_validate(embedding_config.model_dump())
    semantic = index.semantic if isinstance(index, HybridIndex) else index
    if semantic.analysis != config.analysis or semantic.dimension != config.dimension:
        raise ValueError("Index analysis/dimension must match the embedding configuration")
    hybrid = isinstance(index, HybridIndex)
    if not hybrid and (scoring is not None or rrf is not None):
        raise ValueError("BM25 and RRF settings require hybrid retrieval")
    bm25 = _validate_config(scoring if scoring is not None else BM25Config()) if hybrid else None
    fusion = RRFConfig.model_validate((rrf if rrf is not None else RRFConfig()).model_dump()) if hybrid else None
    # Validate all metadata before encoding any queries.
    analysis = index.lexical.analysis if hybrid else index.analysis
    evaluated = []
    for query_id, query in queries.items():
        request = SearchQuery(text=query.text, category=query.category, top_k=k, evidence_k=1)
        response = index.search(request, scoring=bm25, rrf=fusion) if hybrid else index.search(request)
        evaluated.append(EvaluatedQuery(query_id=query_id, query=query, ranking=response.ranking()))
    rankings = {item.query_id: item.ranking for item in evaluated}
    return RetrievalEvaluationResult(
        mode="hybrid" if hybrid else "semantic", analysis=analysis, scoring=bm25,
        embedding_config=config, rrf=fusion, snapshot_ids=index.snapshot_ids,
        query_digest=identify("evaluation-queries-v1", queries),
        judgment_digest=identify("evaluation-qrels-v1", judgments), split=split, k=k,
        queries=tuple(evaluated), metrics=evaluate_rankings(rankings, judgments, k),
    )


def compare_retrieval(
    corpora: tuple[Corpus, ...], queries: Mapping[str, EvaluationQuery], qrels: Qrels, *,
    snapshot_ids: Sequence[str], split: Split, k: int = 10,
    scoring: BM25Config = _DEFAULT_BM25, rrf: RRFConfig = _DEFAULT_RRF,
    cache_dir: Path = Path("data/embeddings"), encoder: PassageEncoder | None = None,
) -> tuple[EvaluationResult, RetrievalEvaluationResult, RetrievalEvaluationResult]:
    """Compare all modes over identical frozen inputs using prepared local vectors.

    Pass BGEEncoder(model_cache_dir=...) for a custom local model location.
    No models or passage embeddings are downloaded or generated here.
    """
    from liblens.embedding_cache import load_semantic_index
    from liblens.embeddings import BGEEncoder

    lexical = LexicalIndex(corpora)
    # Reject invalid batches/settings before model or cache access.
    queries, judgments = _validate_batch(lexical, queries, qrels, snapshot_ids, split, k)
    scoring = _validate_config(scoring)
    rrf = RRFConfig.model_validate(rrf.model_dump())
    encoder = encoder if encoder is not None else BGEEncoder()
    semantic = load_semantic_index(corpora, cache_dir=cache_dir, encoder=encoder)
    options = dict(snapshot_ids=snapshot_ids, split=split, k=k)
    return (
        evaluate(lexical, queries, judgments, scoring=scoring, **options),
        evaluate_retrieval(semantic, queries, judgments, embedding_config=encoder.config, **options),
        evaluate_retrieval(HybridIndex(lexical, semantic), queries, judgments,
                           embedding_config=encoder.config, scoring=scoring, rrf=rrf, **options),
    )


def sweep(
    index: LexicalIndex, queries: Mapping[str, EvaluationQuery], qrels: Qrels, *,
    snapshot_ids: Sequence[str], configurations: Sequence[BM25Config],
    split: Split = "development", k: int = 10,
) -> SweepResult:
    """Run a prevalidated development sweep against the same constructed index."""
    queries, judgments = _validate_batch(index, queries, qrels, snapshot_ids, split, k)
    if split != "development":
        raise ValueError("Sweeps are development-only")
    configs = tuple(_validate_config(config) for config in configurations)
    settings = [(config.k1, config.b) for config in configs]
    if not settings or len(settings) != len(set(settings)):
        raise ValueError("Sweep configurations must be nonempty and unique")
    if not any(any(grade > 0 for grade in grades.values()) for grades in judgments.values()):
        raise ValueError("Sweeps require eligible NDCG queries")
    return SweepResult(runs=tuple(
        _evaluate(index, queries, judgments, config, split, k) for config in configs
    ))


def verify_result(result: EvaluationResult | SweepResult | RetrievalEvaluationResult, qrels: Qrels) -> None:
    """Check judgment identity and recompute saved metrics with absolute tolerance 1e-12.

    This verifies metric reproducibility, not retrieval provenance or whether
    the stored scores could have been produced by the declared index.
    """
    result = _SAVED_RESULT.validate_python(result.model_dump())
    runs = result.runs if isinstance(result, SweepResult) else (result,)
    for run in runs:
        judgments = _validate_qrels(qrels, run.rankings)
        if identify("evaluation-qrels-v1", judgments) != run.judgment_digest:
            raise ValueError("Judgment digest does not match the saved run")
        actual = evaluate_rankings(run.rankings, judgments, run.k)
        for stored, computed in ((run.metrics.ndcg, actual.ndcg), (run.metrics.precision, actual.precision)):
            if (
                stored.eligible_count != computed.eligible_count
                or stored.excluded != computed.excluded
                or tuple(item.query_id for item in stored.per_query)
                != tuple(item.query_id for item in computed.per_query)
            ):
                raise ValueError("Saved metric populations differ from recomputed metrics")
            pairs = [(stored.mean, computed.mean)]
            pairs.extend((a.value, b.value) for a, b in zip(stored.per_query, computed.per_query, strict=True))
            for saved, expected in pairs:
                if saved is None or expected is None:
                    matches = saved is expected
                else:
                    matches = math.isclose(saved, expected, rel_tol=0, abs_tol=1e-12)
                if not matches:
                    raise ValueError("Saved metric values differ from recomputed metrics")


def save_result(result: EvaluationResult | SweepResult | RetrievalEvaluationResult, path: str | Path, *, qrels: Qrels) -> None:
    """Verify before writing canonical JSON. Rankings retain their original order."""
    verify_result(result, qrels)
    Path(path).write_bytes(canonical(result) + b"\n")


def load_result(path: str | Path, *, qrels: Qrels) -> EvaluationResult | SweepResult | RetrievalEvaluationResult:
    result = _SAVED_RESULT.validate_json(Path(path).read_bytes())
    verify_result(result, qrels)
    return result
