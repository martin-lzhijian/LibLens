import json
import math

import pytest
from pydantic import ValidationError
from test_lexical import corpus_factory as corpus_factory

from liblens import lexical
from liblens.evaluation import (
    EvaluationQuery,
    EvaluationResult,
    SweepResult,
    compute_ndcg,
    compute_precision,
    dcg,
    evaluate,
    evaluate_rankings,
    load_result,
    save_result,
    sweep,
    verify_result,
)
from liblens.lexical import LexicalIndex
from liblens.models import identify
from liblens.search import AnalysisConfig, BM25Config, SearchQuery


@pytest.fixture
def index(corpus_factory):
    return LexicalIndex((
        corpus_factory(("apple apple pear", "apple"), slug="alpha", category="Vector database"),
        corpus_factory(("apple banana",), slug="zeta"),
    ), analysis=AnalysisConfig(include_headings=False))


@pytest.fixture
def queries():
    return {
        "match": EvaluationQuery(text="apple"),
        "missing": EvaluationQuery(text="absent"),
        "filtered": EvaluationQuery(text="apple", category="Databases and storage"),
        "empty": EvaluationQuery(text=""),
    }


@pytest.fixture
def qrels():
    return {"match": {"alpha": 2, "zeta": 1}, "missing": {"alpha": 1}, "empty": {"alpha": 0}}


def per_query(summary):
    return {item.query_id: item.value for item in summary.per_query}


def exclusions(summary):
    return {item.query_id: item.reason for item in summary.excluded}


def test_linear_gain_dcg_arithmetic_and_cutoff():
    assert dcg([2, 1, 0, 2]) == pytest.approx(2 + 1 / math.log2(3) + 2 / math.log2(5))
    assert dcg([2, 1, 2], k=2) == pytest.approx(2 + 1 / math.log2(3))
    assert dcg([1, 2], k=1) == 1
    assert dcg([]) == 0


def test_metric_arithmetic_populations_and_no_hit_queries():
    rankings = {
        "ranked": [("unjudged-library", 99), ("partial", 2), ("best", 1)],
        "no-hits": [],
        "zero-grades": [("partial", 3)],
        "empty-judgments": [],
        "unjudged": [("best", 1)],
    }
    qrels = {
        "ranked": {"partial": 1, "best": 2},
        "no-hits": {"best": 2},
        "zero-grades": {"partial": 0},
        "empty-judgments": {},
    }
    metrics = evaluate_rankings(rankings, qrels, k=3)
    expected = (1 / math.log2(3) + 1) / (2 + 1 / math.log2(3))
    assert metrics.ndcg.mean == pytest.approx(expected / 2)
    assert metrics.ndcg.eligible_count == 2
    assert per_query(metrics.ndcg) == pytest.approx({"ranked": expected, "no-hits": 0})
    assert exclusions(metrics.ndcg) == {
        "zero-grades": "zero_idcg", "empty-judgments": "zero_idcg", "unjudged": "unjudged",
    }
    assert metrics.precision.mean == pytest.approx(1 / 6)
    assert metrics.precision.eligible_count == 4
    assert per_query(metrics.precision) == pytest.approx({
        "ranked": 2 / 3, "no-hits": 0, "zero-grades": 0, "empty-judgments": 0,
    })
    assert exclusions(metrics.precision) == {"unjudged": "unjudged"}
    assert compute_ndcg(rankings, qrels, 3) == metrics.ndcg
    assert compute_precision(rankings, qrels, 3) == metrics.precision


def test_precision_denominator_is_k_not_hit_count_or_judgment_count():
    result = compute_precision({"q": [("alpha", 1)]}, {"q": {"alpha": 2}}, k=10)
    assert result.mean == 0.1
    assert compute_ndcg({"q": []}, {"q": {"alpha": 2}}).mean == 0
    six = [(f"library-{i}", 1) for i in range(6)]
    assert compute_precision({"q": six}, {"q": dict.fromkeys((slug for slug, _ in six), 1)}).mean == 0.6


def test_no_eligible_means_are_unavailable_not_zero():
    metrics = evaluate_rankings({"q": []}, {})
    assert metrics.ndcg.mean is None
    assert metrics.precision.mean is None
    assert metrics.ndcg.eligible_count == metrics.precision.eligible_count == 0
    assert exclusions(metrics.ndcg) == {"q": "unjudged"}
    assert evaluate_rankings({}, {}).ndcg.mean is None
    judged = evaluate_rankings({"q": []}, {"q": {"alpha": 0}})
    assert judged.ndcg.mean is None
    assert judged.precision.mean == 0


def test_metrics_use_input_ranking_order_and_shared_cutoff():
    rankings = {"q": [("partial", 1), ("best", 100)]}
    judgments = {"q": {"partial": 1, "best": 2}}
    assert compute_ndcg(rankings, judgments, k=1).mean == 0.5
    assert compute_precision(rankings, judgments, k=3).mean == pytest.approx(2 / 3)
    assert rankings["q"] == [("partial", 1), ("best", 100)]


@pytest.mark.parametrize("k", [0, -1, True, False, 1.0, "1", None])
def test_invalid_cutoffs_are_rejected_by_all_metric_helpers(k):
    for function, args in (
        (dcg, ([1],)), (compute_ndcg, ({"q": []}, {})),
        (compute_precision, ({"q": []}, {})), (evaluate_rankings, ({"q": []}, {})),
    ):
        with pytest.raises(ValueError):
            function(*args, k=k)


@pytest.mark.parametrize("grade", [True, False, -1, 3, 1.0, "1", None])
def test_strict_grades_are_validated_even_beyond_cutoff(grade):
    with pytest.raises(ValueError):
        dcg([2, grade], k=1)
    with pytest.raises(ValueError):
        evaluate_rankings({"q": []}, {"q": {"alpha": grade}})


@pytest.mark.parametrize("rankings,judgments", [
    ({" ": []}, {}), ({1: []}, {}),
    ({"q": []}, {"unknown": {"alpha": 1}}),
    ({"q": []}, {"q": {"bad library": 1}}),
    ({"q": [("bad library", 1)]}, {}),
    ({"q": [("alpha", float("nan"))]}, {}),
    ({"q": [("alpha", float("inf"))]}, {}),
    ({"q": [("alpha", float("-inf"))]}, {}),
    ({"q": [("alpha", True)]}, {}),
    ({"q": [("alpha", 2), ("alpha", 1)]}, {}),
    ({"q": [("alpha", 2), ("zeta", float("nan"))]}, {"q": {"alpha": 1}}),
])
def test_rankings_and_qrels_are_validated_completely(rankings, judgments):
    with pytest.raises(ValueError):
        evaluate_rankings(rankings, judgments, k=1)


def test_evaluation_query_has_no_cutoff_and_rejects_unknown_category():
    with pytest.raises(ValueError):
        EvaluationQuery(text="apple", top_k=1)
    with pytest.raises(ValueError):
        EvaluationQuery(text="apple", k=1)
    with pytest.raises(ValueError):
        EvaluationQuery(text="apple", category="unknown")


def test_runner_retains_every_query_and_effective_metadata(index, queries, qrels):
    scoring = BM25Config(k1=0.9, b=0.4)
    result = evaluate(index, queries, qrels, snapshot_ids=index.snapshot_ids[::-1],
                      scoring=scoring, split="held-out", k=1)
    assert isinstance(result, EvaluationResult)
    assert tuple(result.rankings) == tuple(queries)
    assert result.rankings["missing"] == result.rankings["empty"] == ()
    assert result.rankings["filtered"][0][0] == "alpha"
    for query_id, query in queries.items():
        expected = index.search(SearchQuery(text=query.text, category=query.category, top_k=1, evidence_k=1),
                                scoring=scoring).ranking()
        assert result.rankings[query_id] == expected
    assert result.k == result.evidence_k == 1
    assert result.analysis == index.analysis
    assert result.scoring == scoring
    assert result.snapshot_ids == index.snapshot_ids
    assert result.query_digest == identify("evaluation-queries-v1", queries)
    assert result.judgment_digest == identify("evaluation-qrels-v1", qrels)
    assert result.split == "held-out"
    assert result.metrics.precision.eligible_count == 3
    assert per_query(result.metrics.precision)["match"] == 1
    assert per_query(result.metrics.ndcg)["missing"] == 0
    assert result.conventions.gain == "linear"
    assert result.conventions.precision_denominator == "k"
    assert result.conventions.unavailable_mean == "null"
    with pytest.raises(ValidationError):
        result.k = 2
    copied = result.rankings
    copied.clear()
    assert tuple(result.rankings) == tuple(queries)


def test_default_cutoff_controls_retrieval_and_fixed_precision(index):
    queries = {"q": EvaluationQuery(text="apple")}
    judgments = {"q": {"alpha": 1, "zeta": 1}}
    result = evaluate(index, queries, judgments, snapshot_ids=index.snapshot_ids,
                      scoring=BM25Config(), split="development")
    assert len(result.rankings["q"]) == 2
    assert result.k == 10
    assert result.metrics.precision.mean == 0.2
    limited = evaluate(index, queries, judgments, snapshot_ids=index.snapshot_ids,
                       scoring=BM25Config(), split="development", k=1)
    assert limited.rankings["q"] == result.rankings["q"][:1]
    assert limited.metrics.precision.mean == 1


def test_explicit_snapshot_argument_is_required(index, queries, qrels):
    with pytest.raises(TypeError):
        evaluate(index, queries, qrels, scoring=BM25Config(), split="development")
    with pytest.raises(TypeError):
        sweep(index, queries, qrels, configurations=[BM25Config()])


@pytest.mark.parametrize("bad_snapshots", [(), ("bad",), ("A" * 64,), ("0" * 64,)])
def test_bad_snapshot_assertions_fail_before_search(index, queries, qrels, monkeypatch, bad_snapshots):
    def forbidden(*args, **kwargs):
        pytest.fail("Invalid snapshot assertion reached scoring")

    monkeypatch.setattr(LexicalIndex, "search", forbidden)
    for runner, options in ((evaluate, {"scoring": BM25Config()}),
                            (sweep, {"configurations": [BM25Config()]})):
        with pytest.raises(ValueError):
            runner(index, queries, qrels, snapshot_ids=bad_snapshots, split="development", **options)


def test_duplicate_missing_and_extra_snapshot_ids_fail_before_search(index, queries, qrels, monkeypatch):
    def forbidden(*args, **kwargs):
        pytest.fail("Invalid snapshot assertion reached scoring")

    monkeypatch.setattr(LexicalIndex, "search", forbidden)
    for snapshots in (
        index.snapshot_ids + index.snapshot_ids[:1], index.snapshot_ids[:1],
        (*index.snapshot_ids, "0" * 64),
    ):
        with pytest.raises(ValueError):
            evaluate(index, queries, qrels, snapshot_ids=snapshots,
                     scoring=BM25Config(), split="development")


@pytest.mark.parametrize("invalid", [
    "query-id", "query-type", "query-category", "qrel-id", "qrel-grade", "qrel-library",
    "scoring", "scoring-bool", "cutoff", "split",
])
def test_complete_runner_input_validation_precedes_any_scoring(index, queries, qrels, monkeypatch, invalid):
    options = {"snapshot_ids": index.snapshot_ids, "split": "development", "k": 10}
    scoring = BM25Config()
    if invalid == "query-id":
        queries[" "] = EvaluationQuery(text="apple")
    elif invalid == "query-type":
        queries["last"] = SearchQuery(text="apple", top_k=99)
    elif invalid == "query-category":
        queries["last"] = EvaluationQuery.model_construct(text="apple", category="invalid")
    elif invalid == "qrel-id":
        qrels["unknown"] = {"alpha": 1}
    elif invalid == "qrel-grade":
        qrels["match"]["zeta"] = True
    elif invalid == "qrel-library":
        qrels["match"]["invalid slug"] = 1
    elif invalid == "scoring":
        scoring = BM25Config.model_construct(k1=float("nan"), b=0.75)
    elif invalid == "scoring-bool":
        scoring = BM25Config.model_construct(k1=True, b=0.75)
    elif invalid == "cutoff":
        options["k"] = True
    else:
        options["split"] = "test"

    def forbidden(*args, **kwargs):
        pytest.fail("Invalid batch reached scoring")

    monkeypatch.setattr(LexicalIndex, "search", forbidden)
    with pytest.raises(ValueError):
        evaluate(index, queries, qrels, scoring=scoring, **options)
    with pytest.raises(ValueError):
        sweep(index, queries, qrels, configurations=[BM25Config(), scoring], **options)


@pytest.mark.parametrize("configurations", [
    [], [BM25Config(), BM25Config()],
    [BM25Config(), BM25Config.model_construct(k1=-1, b=0.5)],
    [BM25Config(), {"k1": 2.0, "b": 1.0}],
])
def test_entire_sweep_configuration_list_is_prevalidated(index, queries, qrels, monkeypatch, configurations):
    def forbidden(*args, **kwargs):
        pytest.fail("Invalid sweep reached scoring")

    monkeypatch.setattr(LexicalIndex, "search", forbidden)
    with pytest.raises(ValueError):
        sweep(index, queries, qrels, snapshot_ids=index.snapshot_ids, configurations=configurations)


def test_sweep_guards_held_out_and_no_eligible_ndcg_before_scoring(index, queries, monkeypatch):
    def forbidden(*args, **kwargs):
        pytest.fail("Disallowed sweep reached scoring")

    monkeypatch.setattr(LexicalIndex, "search", forbidden)
    for judgments, split in (({}, "development"), ({"match": {"alpha": 0}}, "development"),
                             ({"match": {"alpha": 2}}, "held-out")):
        with pytest.raises(ValueError):
            sweep(index, queries, judgments, snapshot_ids=index.snapshot_ids,
                  configurations=[BM25Config()], split=split)


def test_single_evaluation_can_report_unavailable_metrics(index, queries):
    for split in ("development", "held-out"):
        result = evaluate(index, queries, {}, snapshot_ids=index.snapshot_ids,
                          scoring=BM25Config(), split=split)
        assert result.metrics.ndcg.mean is None
        assert result.metrics.precision.mean is None
        assert tuple(result.rankings) == tuple(queries)


def test_sweep_reuses_index_without_retokenizing_passages(index, queries, qrels, monkeypatch):
    original = lexical.tokenize
    texts = []

    def track(text):
        texts.append(text)
        return original(text)

    monkeypatch.setattr(lexical, "tokenize", track)
    configs = [BM25Config(k1=0, b=0), BM25Config(k1=2, b=1)]
    result = sweep(index, queries, qrels, snapshot_ids=index.snapshot_ids[::-1], configurations=configs, k=2)
    assert isinstance(result, SweepResult)
    assert [run.scoring for run in result.runs] == configs
    assert texts == [query.text for query in queries.values()] * len(configs)
    assert all(run.analysis == index.analysis and run.snapshot_ids == index.snapshot_ids for run in result.runs)
    assert all(run.k == 2 and run.evidence_k == 1 for run in result.runs)
    assert all(run.metrics.ndcg.eligible_count == 2 for run in result.runs)
    assert all(run.rankings["missing"] == () for run in result.runs)
    assert result.runs[0].rankings["match"] != result.runs[1].rankings["match"]


def test_runner_requests_one_evidence_per_library(index, queries, qrels, monkeypatch):
    original = LexicalIndex.search
    requests = []

    def track(self, query, *, scoring):
        requests.append(query)
        return original(self, query, scoring=scoring)

    monkeypatch.setattr(LexicalIndex, "search", track)
    evaluate(index, queries, qrels, snapshot_ids=index.snapshot_ids,
             scoring=BM25Config(), split="held-out", k=2)
    assert len(requests) == len(queries)
    assert all(query.evidence_k == 1 and query.top_k == 2 for query in requests)


@pytest.mark.parametrize("use_sweep", [False, True])
def test_saved_roundtrip_recomputes_metrics_and_preserves_raw_order(index, queries, qrels, tmp_path, use_sweep):
    if use_sweep:
        result = sweep(index, queries, qrels, snapshot_ids=index.snapshot_ids,
                       configurations=[BM25Config(b=1e-12), BM25Config(k1=0, b=0)])
    else:
        result = evaluate(index, queries, qrels, snapshot_ids=index.snapshot_ids,
                          scoring=BM25Config(b=1e-12), split="held-out")
    path = tmp_path / "result.json"
    save_result(result, path, qrels=qrels)
    restored = load_result(path, qrels=qrels)
    assert restored == result
    runs = restored.runs if use_sweep else (restored,)
    for run in runs:
        assert evaluate_rankings(run.rankings, qrels, run.k) == run.metrics
        assert tuple(run.rankings) == tuple(queries)
    verify_result(restored, qrels)
    with pytest.raises(ValueError, match="Judgment digest"):
        load_result(path, qrels={**qrels, "missing": {"alpha": 2}})


@pytest.mark.parametrize("corruption", ["mean", "per-query", "count", "exclusion", "ranking", "duplicate",
                                        "nonfinite", "query", "snapshot", "cutoff", "convention"])
def test_saved_corruption_is_rejected(index, queries, qrels, tmp_path, corruption):
    result = evaluate(index, queries, qrels, snapshot_ids=index.snapshot_ids,
                      scoring=BM25Config(), split="development")
    payload = result.model_dump(mode="json")
    if corruption == "mean":
        payload["metrics"]["ndcg"]["mean"] = 0.75
    elif corruption == "per-query":
        payload["metrics"]["ndcg"]["per_query"][0]["value"] = 0.123
    elif corruption == "count":
        payload["metrics"]["ndcg"]["eligible_count"] += 1
    elif corruption == "exclusion":
        payload["metrics"]["ndcg"]["excluded"][0]["reason"] = "zero_idcg"
    elif corruption == "ranking":
        payload["queries"][0]["ranking"] = []
    elif corruption == "duplicate":
        payload["queries"][0]["ranking"][1] = payload["queries"][0]["ranking"][0]
    elif corruption == "nonfinite":
        payload["queries"][0]["ranking"][0][1] = float("inf")
    elif corruption == "query":
        payload["queries"][0]["query"]["text"] = "changed"
    elif corruption == "snapshot":
        payload["snapshot_ids"] *= 2
    elif corruption == "cutoff":
        payload["k"] = True
    else:
        payload["conventions"]["gain"] = "exponential"
    path = tmp_path / "corrupt.json"
    path.write_text(json.dumps(payload))
    with pytest.raises(ValueError):
        load_result(path, qrels=qrels)


def test_saved_recomputation_tolerance_does_not_modify_rankings(index, queries, qrels, tmp_path):
    result = evaluate(index, queries, qrels, snapshot_ids=index.snapshot_ids,
                      scoring=BM25Config(b=1e-12), split="development")
    payload = result.model_dump(mode="json")
    payload["metrics"]["precision"]["mean"] += 5e-13
    path = tmp_path / "tolerance.json"
    path.write_text(json.dumps(payload))
    restored = load_result(path, qrels=qrels)
    assert restored.rankings == result.rankings
    assert restored.metrics.precision.mean != result.metrics.precision.mean
    payload["metrics"]["precision"]["mean"] += 2e-12
    path.write_text(json.dumps(payload))
    with pytest.raises(ValueError, match="metric values"):
        load_result(path, qrels=qrels)


def test_save_rejects_corruption_before_creating_file(index, queries, qrels, tmp_path):
    result = evaluate(index, queries, qrels, snapshot_ids=index.snapshot_ids,
                      scoring=BM25Config(), split="development")
    corrupt = result.model_copy(update={"query_digest": "0" * 64})
    path = tmp_path / "should-not-exist.json"
    with pytest.raises(ValueError):
        save_result(corrupt, path, qrels=qrels)
    assert not path.exists()


def test_near_unequal_scores_survive_save_without_rounding_or_sorting(corpus_factory, tmp_path):
    index = LexicalIndex((
        corpus_factory(("apple extra",), slug="alpha"),
        corpus_factory(("apple",), slug="zeta"),
    ))
    judgments = {"q": {"alpha": 1, "zeta": 2}}
    result = evaluate(index, {"q": EvaluationQuery(text="apple")}, judgments,
                      snapshot_ids=index.snapshot_ids, scoring=BM25Config(b=1e-12), split="held-out")
    ranking = result.rankings["q"]
    assert [slug for slug, _ in ranking] == ["zeta", "alpha"]
    assert 0 < ranking[0][1] - ranking[1][1] < 1e-12
    path = tmp_path / "near-scores.json"
    save_result(result, path, qrels=judgments)
    assert load_result(path, qrels=judgments).rankings["q"] == ranking


def test_eligible_no_hit_sweep_has_zero_not_unavailable(index):
    result = sweep(index, {"q": EvaluationQuery(text="absent")}, {"q": {"alpha": 2}},
                   snapshot_ids=index.snapshot_ids, configurations=[BM25Config()])
    assert result.runs[0].rankings == {"q": ()}
    assert result.runs[0].metrics.ndcg.mean == 0
    assert result.runs[0].metrics.ndcg.eligible_count == 1


def test_canonical_digests_ignore_mapping_order_but_saved_queries_preserve_it(index, queries, qrels):
    options = {"snapshot_ids": index.snapshot_ids, "scoring": BM25Config(), "split": "development"}
    first = evaluate(index, queries, qrels, **options)
    reversed_queries = dict(reversed(tuple(queries.items())))
    second = evaluate(index, reversed_queries, dict(reversed(tuple(qrels.items()))), **options)
    assert first.query_digest == second.query_digest
    assert first.judgment_digest == second.judgment_digest
    assert tuple(second.rankings) == tuple(reversed_queries)
    assert first.rankings == second.rankings


def test_saved_sweep_rejects_held_out_and_mixed_metadata(index, queries, qrels, tmp_path):
    result = sweep(index, queries, qrels, snapshot_ids=index.snapshot_ids,
                   configurations=[BM25Config(), BM25Config(k1=2, b=1)])
    for update in ({"split": "held-out"}, {"k": 9}, {"scoring": BM25Config().model_dump()}):
        payload = result.model_dump(mode="json")
        payload["runs"][1].update(update)
        path = tmp_path / "sweep.json"
        path.write_text(json.dumps(payload))
        with pytest.raises(ValueError):
            load_result(path, qrels=qrels)
