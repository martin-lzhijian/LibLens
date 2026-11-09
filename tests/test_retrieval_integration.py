"""CLI/evaluation integration with local prepared vectors and no model packages."""

import json
import sys
from pathlib import Path

import pytest
from test_embedding_cache import FakeEncoder
from test_lexical import GOLDEN
from test_lexical import corpus_factory as corpus_factory

from liblens import cli, embeddings
from liblens.artifacts import load_bundle
from liblens.embedding_cache import embedding_path, load_semantic_index, prepare_embeddings
from liblens.errors import UserFacingError
from liblens.evaluation import (
    EvaluationQuery,
    RetrievalEvaluationResult,
    compare_retrieval,
    evaluate,
    evaluate_retrieval,
    load_result,
    save_result,
)
from liblens.hybrid import HybridIndex
from liblens.lexical import LexicalIndex
from liblens.search import BM25Config, RRFConfig, SearchQuery


@pytest.fixture
def local_encoder(monkeypatch):
    encoder = FakeEncoder()
    paths = []

    def create(*, model_cache_dir):
        paths.append(model_cache_dir)
        return encoder

    monkeypatch.setattr(embeddings, "BGEEncoder", create)
    return encoder, paths


def invoke(monkeypatch, capsys, tmp_path, command, *options):
    monkeypatch.setattr(sys, "argv", ["liblens", command, "--data-dir", str(tmp_path),
                                     "--bundle-dir", str(GOLDEN.parent),
                                     "--snapshot", GOLDEN.name, *options])
    code = cli.main()
    captured = capsys.readouterr()
    report = json.loads(captured.out if code == 0 else captured.err)
    assert json.loads(Path(report["report_path"]).read_text()) == report
    return code, report


@pytest.mark.parametrize("mode", ["semantic", "hybrid"])
def test_cli_prepares_then_searches_only_cached_passages(
    tmp_path, monkeypatch, capsys, local_encoder, mode,
):
    encoder, paths = local_encoder
    cache = tmp_path / "vectors"
    model = tmp_path / "weights"
    options = ("--embedding-cache", str(cache), "--model-cache", str(model))
    code, prepared = invoke(monkeypatch, capsys, tmp_path, "prepare-embeddings", *options)
    assert code == 0
    assert prepared["result"]["snapshot_ids"] == [GOLDEN.name]
    assert prepared["result"]["embedding_config"] == encoder.config.model_dump(mode="json")
    assert len(encoder.passage_calls) == 1
    encoder.passage_calls.clear()
    code, report = invoke(monkeypatch, capsys, tmp_path, "search", "--query", "execute",
                          "--mode", mode, "--rrf-k", "7", "--top-k", "1",
                          "--evidence-k", "2", *options)
    assert code == 0
    assert report["mode"] == report["result"]["mode"] == mode
    assert encoder.passage_calls == []
    assert encoder.query_calls == [("execute",)]
    assert paths == [model, model]
    corpus = load_bundle(GOLDEN)
    semantic = load_semantic_index((corpus,), cache_dir=cache, encoder=encoder)
    request = SearchQuery(text="execute", top_k=1, evidence_k=2)
    expected = semantic.search(request) if mode == "semantic" else HybridIndex(
        LexicalIndex((corpus,)), semantic,
    ).search(request, rrf=RRFConfig(k=7))
    assert report["result"] == expected.model_dump(mode="json")


@pytest.mark.parametrize("mode", ["semantic", "hybrid"])
@pytest.mark.parametrize("state", ["missing", "corrupt"])
def test_cli_search_does_not_prepare_missing_or_corrupt_cache(
    tmp_path, monkeypatch, capsys, local_encoder, mode, state,
):
    encoder, _ = local_encoder
    cache = tmp_path / "vectors"
    if state == "corrupt":
        corpus = load_bundle(GOLDEN)
        prepare_embeddings((corpus,), cache_dir=cache, encoder=encoder)
        (embedding_path(cache, corpus.snapshot_id, encoder.config) / "vectors.jsonl").write_text("bad")
        encoder.passage_calls.clear()
    code, report = invoke(monkeypatch, capsys, tmp_path, "search", "--query", "execute",
                          "--mode", mode, "--embedding-cache", str(cache))
    assert code == 1
    assert report["outcome"] == "failed"
    assert encoder.query_calls == encoder.passage_calls == []


def test_bm25_default_and_explicit_mode_do_not_construct_encoder(
    tmp_path, monkeypatch, capsys,
):
    def forbidden(**kwargs):
        pytest.fail("BM25 constructed an encoder")

    monkeypatch.setattr(embeddings, "BGEEncoder", forbidden)
    _, default = invoke(monkeypatch, capsys, tmp_path, "search", "--query", "execute")
    _, explicit = invoke(monkeypatch, capsys, tmp_path, "search", "--query", "execute", "--mode", "bm25")
    assert default["result"] == explicit["result"]


@pytest.mark.parametrize("options", [
    ["search", "--query", "x", "--mode", "unknown"],
    ["search", "--query", "x", "--mode", "hybrid", "--rrf-k", "-1"],
    ["search", "--query", "x", "--mode", "hybrid", "--rrf-k", "10001"],
    ["search", "--query", "x", "--mode", "hybrid", "--rrf-k", "9" * 400],
    ["prepare-embeddings"],
    ["prepare-embeddings", "--snapshot", "invalid"],
    ["prepare-embeddings", "--snapshot", "a" * 64, "--snapshot", "a" * 64],
    ["prepare-embeddings", "--snapshot", "a" * 64, "--source", "database", "--bundle-dir", "x"],
])
def test_cli_invalid_options_fail_before_writes(tmp_path, monkeypatch, options):
    monkeypatch.setattr(sys, "argv", ["liblens", *options, "--data-dir", str(tmp_path)])
    with pytest.raises(SystemExit) as error:
        cli.main()
    assert error.value.code == 2
    assert not list(tmp_path.iterdir())


def test_compare_modes_and_saved_results_preserve_bm25_and_metadata(corpus_factory, tmp_path):
    corpora = (corpus_factory(("apple",), slug="alpha"),
               corpus_factory(("pear",), slug="zeta"))
    encoder = FakeEncoder()
    prepare_embeddings(corpora, cache_dir=tmp_path, encoder=encoder)
    encoder.passage_calls.clear()
    queries = {"match": EvaluationQuery(text="apple"), "blank": EvaluationQuery(text=""),
               "filtered": EvaluationQuery(text="apple", category="HTTP and networking")}
    qrels = {"match": {"alpha": 2, "zeta": 1}, "blank": {"alpha": 2}}
    snapshots = tuple(c.snapshot_id for c in corpora)
    runs = compare_retrieval(corpora, queries, qrels, snapshot_ids=snapshots,
                             split="held-out", k=1, rrf=RRFConfig(k=3),
                             cache_dir=tmp_path, encoder=encoder)
    assert encoder.passage_calls == []
    assert runs[0] == evaluate(LexicalIndex(corpora), queries, qrels, snapshot_ids=snapshots,
                               split="held-out", k=1, scoring=BM25Config())
    assert [run.mode for run in runs[1:]] == ["semantic", "hybrid"]
    assert runs[1].scoring is runs[1].rrf is None
    assert runs[2].rrf == RRFConfig(k=3)
    assert runs[2].scoring == BM25Config()
    assert runs[1].rankings["match"][0][0] == "alpha"
    assert runs[1].rankings["match"][0][1] == pytest.approx(0.6)
    assert runs[2].rankings["match"][0] == ("alpha", 0.5)
    for i, run in enumerate(runs):
        assert run.snapshot_ids == runs[0].snapshot_ids
        assert run.query_digest == runs[0].query_digest
        assert run.judgment_digest == runs[0].judgment_digest
        assert run.rankings["blank"] == ()
        assert run.rankings["filtered"] == ()
        if i:
            assert run.embedding_config == encoder.config
        path = tmp_path / f"run-{i}.json"
        save_result(run, path, qrels=qrels)
        assert load_result(path, qrels=qrels) == run


@pytest.mark.parametrize("invalid", ["snapshots", "config", "rrf", "scoring"])
def test_semantic_evaluation_prevalidates_before_query_encoding(corpus_factory, tmp_path, invalid):
    corpus = corpus_factory(("apple",))
    encoder = FakeEncoder()
    prepare_embeddings((corpus,), cache_dir=tmp_path, encoder=encoder)
    index = load_semantic_index((corpus,), cache_dir=tmp_path, encoder=encoder)
    options = dict(snapshot_ids=index.snapshot_ids, embedding_config=encoder.config,
                   split="development")
    if invalid == "snapshots":
        options["snapshot_ids"] = ("0" * 64,)
    elif invalid == "config":
        options["embedding_config"] = encoder.config.model_copy(update={"include_headings": False})
    elif invalid == "rrf":
        options["rrf"] = RRFConfig()
    else:
        options["scoring"] = BM25Config()
    with pytest.raises(ValueError):
        evaluate_retrieval(index, {"q": EvaluationQuery(text="apple")}, {}, **options)
    assert encoder.query_calls == []


@pytest.mark.parametrize("update", [
    {"mode": "semantic"}, {"rrf": None}, {"scoring": None},
    {"embedding_config": {"dimension": 2}}, {"mode": "bm25"},
])
def test_saved_retrieval_metadata_validation(tmp_path, update):
    corpus = load_bundle(GOLDEN)
    encoder = FakeEncoder()
    prepare_embeddings((corpus,), cache_dir=tmp_path, encoder=encoder)
    run = compare_retrieval((corpus,), {"q": EvaluationQuery(text="execute")}, {},
                            snapshot_ids=(corpus.snapshot_id,), split="development",
                            cache_dir=tmp_path, encoder=encoder)[2]
    payload = run.model_dump(mode="json") | update
    with pytest.raises(ValueError):
        RetrievalEvaluationResult.model_validate(payload)


def test_cli_database_selection_uses_same_preparation_and_search(
    tmp_path, monkeypatch, capsys, local_encoder,
):
    from liblens import corpus_selection

    corpus = load_bundle(GOLDEN)
    selections = []

    def load(*, database_url, snapshot_ids):
        selections.append((database_url, snapshot_ids))
        return (corpus,)

    monkeypatch.setattr(corpus_selection, "load_database_corpora", load)
    cache = tmp_path / "vectors"
    base = ["--source", "database", "--database-url", "postgresql://example",
            "--snapshot", corpus.snapshot_id, "--embedding-cache", str(cache),
            "--data-dir", str(tmp_path)]
    for command, extra in (("prepare-embeddings", []),
                           ("search", ["--mode", "hybrid", "--query", "execute"])):
        monkeypatch.setattr(sys, "argv", ["liblens", command, *base, *extra])
        assert cli.main() == 0
        report = json.loads(capsys.readouterr().out)
        assert report["result"]["snapshot_ids"] == [corpus.snapshot_id]
    assert selections == [("postgresql://example", (corpus.snapshot_id,))] * 2


DATABASE_URL = "postgresql://reader:p%40ss%2Fword@secret-host/private-db"
DATABASE_SECRETS = ("reader", "p%40ss%2Fword", "p@ss/word", "secret-host", "private-db")


def invoke_database(monkeypatch, capsys, tmp_path, load, command, *options):
    from liblens import corpus_selection

    monkeypatch.setattr(corpus_selection, "load_database_corpora", load)
    monkeypatch.setattr(sys, "argv", [
        "liblens", command, "--source", "database", "--database-url", DATABASE_URL,
        "--snapshot", GOLDEN.name, "--data-dir", str(tmp_path), *options,
    ])
    code = cli.main()
    output = capsys.readouterr()
    assert code == 1
    assert output.out == ""
    report = json.loads(output.err)
    assert report["outcome"] == "failed"
    assert report["operation"] == command
    stored = Path(report["report_path"]).read_text()
    assert json.loads(stored) == report
    for secret in DATABASE_SECRETS:
        assert secret not in output.err
        assert secret not in stored
    return report


@pytest.mark.parametrize("mode", ["semantic", "hybrid"])
def test_database_search_reports_missing_embeddings_actionably(
    tmp_path, monkeypatch, capsys, local_encoder, mode,
):
    corpus = load_bundle(GOLDEN)
    cache = tmp_path / "vectors"
    report = invoke_database(
        monkeypatch, capsys, tmp_path, lambda **kwargs: (corpus,), "search",
        "--mode", mode, "--query", "execute", "--embedding-cache", str(cache),
    )
    assert report["error"].startswith("UserFacingError: Prepared passage embeddings are missing")
    assert "liblens prepare-embeddings" in report["error"]
    assert not cache.exists()


def test_database_search_passes_through_local_model_guidance(
    tmp_path, monkeypatch, capsys, local_encoder,
):
    encoder, _ = local_encoder
    corpus = load_bundle(GOLDEN)
    cache = tmp_path / "vectors"
    prepare_embeddings((corpus,), cache_dir=cache, encoder=encoder)

    def unavailable(texts):
        raise UserFacingError("Pinned BGE weights are unavailable locally. "
                              "Run prepare_bge_model() online first.")

    monkeypatch.setattr(encoder, "encode_queries", unavailable)
    report = invoke_database(
        monkeypatch, capsys, tmp_path, lambda **kwargs: (corpus,), "search",
        "--mode", "semantic", "--query", "execute", "--embedding-cache", str(cache),
    )
    assert "prepare_bge_model()" in report["error"]
    assert "Database" not in report["error"]


@pytest.mark.parametrize("command,options", [
    ("prepare-embeddings", ()),
    ("search", ("--mode", "semantic", "--query", "execute")),
])
def test_database_driver_failures_stay_sanitized_and_name_the_command(
    tmp_path, monkeypatch, capsys, local_encoder, command, options,
):
    def fail(**kwargs):
        raise RuntimeError(f"driver failed for {DATABASE_URL} at secret-host")

    report = invoke_database(monkeypatch, capsys, tmp_path, fail, command, *options)
    assert report["error"].startswith(f"Database {command} failed.")


@pytest.mark.parametrize("mode", ["semantic", "hybrid"])
def test_cli_local_model_failure_does_not_regenerate_vectors(
    tmp_path, monkeypatch, capsys, local_encoder, mode,
):
    encoder, _ = local_encoder
    cache = tmp_path / "vectors"
    prepare_embeddings((load_bundle(GOLDEN),), cache_dir=cache, encoder=encoder)
    encoder.passage_calls.clear()

    def unavailable(texts):
        raise RuntimeError("Pinned BGE weights are unavailable locally")

    monkeypatch.setattr(encoder, "encode_queries", unavailable)
    code, report = invoke(monkeypatch, capsys, tmp_path, "search", "--mode", mode,
                          "--query", "execute", "--embedding-cache", str(cache))
    assert code == 1
    assert "weights are unavailable locally" in report["error"]
    assert encoder.passage_calls == []


def test_comparison_rejects_bad_selection_before_loading_cache(corpus_factory, tmp_path):
    corpus = corpus_factory(("apple",))
    encoder = FakeEncoder()
    with pytest.raises(ValueError, match="snapshot IDs"):
        compare_retrieval((corpus,), {"q": EvaluationQuery(text="apple")}, {},
                          snapshot_ids=("0" * 64,), split="development",
                          cache_dir=tmp_path, encoder=encoder)
    assert encoder.passage_calls == encoder.query_calls == []
    assert not list(tmp_path.iterdir())


@pytest.mark.parametrize("mode", ["semantic", "hybrid"])
def test_cli_category_filter_preserves_selection_and_avoids_query_encoding(
    tmp_path, monkeypatch, capsys, local_encoder, mode,
):
    encoder, _ = local_encoder
    cache = tmp_path / "vectors"
    prepare_embeddings((load_bundle(GOLDEN),), cache_dir=cache, encoder=encoder)
    code, report = invoke(monkeypatch, capsys, tmp_path, "search", "--mode", mode,
                          "--query", "execute", "--category", "HTTP and networking",
                          "--embedding-cache", str(cache))
    assert code == 0
    assert report["result"]["hits"] == []
    assert report["result"]["snapshot_ids"] == [GOLDEN.name]
    assert report["result"]["eligible_counts"]["libraries"] == 0
    assert encoder.query_calls == []


def test_cli_explicit_preparation_reuses_verified_cache(tmp_path, monkeypatch, capsys, local_encoder):
    encoder, _ = local_encoder
    options = ("--embedding-cache", str(tmp_path / "vectors"))
    first_code, first = invoke(monkeypatch, capsys, tmp_path, "prepare-embeddings", *options)
    second_code, second = invoke(monkeypatch, capsys, tmp_path, "prepare-embeddings", *options)
    assert first_code == second_code == 0
    assert first["result"] == second["result"]
    assert len(encoder.passage_calls) == 1
