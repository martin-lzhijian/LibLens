"""RetrievalService: one long-lived index per snapshot selection, shared by CLI and API."""

import json
import sys
from pathlib import Path

import pytest
from test_embedding_cache import FakeEncoder
from test_lexical import GOLDEN
from test_lexical import corpus_factory as corpus_factory

from liblens import cli, embedding_cache, embeddings
from liblens.artifacts import IntegrityError, load_bundle
from liblens.embedding_cache import (
    EmbeddingCacheMissing,
    embedding_path,
    load_embeddings,
    load_semantic_index,
    prepare_embeddings,
)
from liblens.errors import UserFacingError
from liblens.hybrid import HybridIndex
from liblens.lexical import LexicalIndex
from liblens.search import BM25Config, RRFConfig, SearchQuery
from liblens.service import (
    MISSING_EMBEDDINGS,
    CorpusSelection,
    RetrievalService,
    SemanticStatus,
)


@pytest.fixture
def no_default_encoder(monkeypatch):
    def forbidden(**kwargs):
        raise AssertionError("BGEEncoder must not be created")

    monkeypatch.setattr(embeddings, "BGEEncoder", forbidden)


def two_libraries(corpus_factory):
    return (
        corpus_factory(("schedule tasks with a scheduler",), slug="zeta",
                       category="Workflow orchestration"),
        corpus_factory(("parse tables from pdf pages",), slug="alpha",
                       category="Document processing"),
    )


def test_bm25_matches_lexical_index_and_never_touches_embeddings(
    corpus_factory, tmp_path, no_default_encoder,
):
    corpora = two_libraries(corpus_factory)
    cache = tmp_path / "vectors"
    service = RetrievalService(corpora, embedding_cache=cache, model_cache=tmp_path / "weights")
    query = SearchQuery(text="tasks scheduler", top_k=2)
    scoring = BM25Config(k1=0.9, b=0.4)
    assert service.search(query, mode="bm25", bm25=scoring) == LexicalIndex(corpora).search(
        query, scoring=scoring,
    )
    assert service.search(query) == LexicalIndex(corpora).search(query)
    assert service.snapshot_ids == LexicalIndex(corpora).snapshot_ids
    assert not cache.exists()


def test_libraries_are_summarized_in_slug_order_with_canonical_categories(corpus_factory, tmp_path):
    zeta, alpha = two_libraries(corpus_factory)
    service = RetrievalService((zeta, alpha), embedding_cache=tmp_path)
    assert [item.library.slug for item in service.libraries] == ["alpha", "zeta"]
    assert [item.category for item in service.libraries] == [
        "Document parsing and extraction", "Data pipelines and workflow orchestration",
    ]
    assert [item.snapshot_id for item in service.libraries] == [alpha.snapshot_id, zeta.snapshot_id]
    assert [(item.documents, item.passages) for item in service.libraries] == [
        (len(alpha.documents), len(alpha.passages)), (len(zeta.documents), len(zeta.passages)),
    ]


@pytest.mark.parametrize("mode", ["semantic", "hybrid"])
def test_semantic_modes_match_direct_indices_and_load_vectors_once(
    corpus_factory, tmp_path, monkeypatch, mode,
):
    corpora = two_libraries(corpus_factory)
    encoder = FakeEncoder()
    prepare_embeddings(corpora, cache_dir=tmp_path, encoder=encoder)
    loads = []

    def counting(*args, **kwargs):
        loads.append(kwargs["cache_dir"])
        return load_semantic_index(*args, **kwargs)

    monkeypatch.setattr(embedding_cache, "load_semantic_index", counting)
    service = RetrievalService(corpora, embedding_cache=tmp_path, encoder=encoder)
    query = SearchQuery(text="tables", top_k=2, evidence_k=1)
    semantic = load_semantic_index(corpora, cache_dir=tmp_path, encoder=encoder)
    if mode == "semantic":
        expected = semantic.search(query)
        options = {}
    else:
        options = {"bm25": BM25Config(k1=2.0, b=1.0), "rrf": RRFConfig(k=7)}
        expected = HybridIndex(LexicalIndex(corpora), semantic).search(
            query, scoring=options["bm25"], rrf=options["rrf"],
        )
    assert service.search(query, mode=mode, **options) == expected
    assert service.search(query, mode=mode, **options) == expected
    assert loads == [tmp_path]
    assert service.embedding_config == encoder.config


def test_hybrid_defaults_match_documented_cli_defaults(corpus_factory, tmp_path):
    corpora = two_libraries(corpus_factory)
    encoder = FakeEncoder()
    prepare_embeddings(corpora, cache_dir=tmp_path, encoder=encoder)
    service = RetrievalService(corpora, embedding_cache=tmp_path, encoder=encoder)
    query = SearchQuery(text="tables")
    assert service.search(query, mode="hybrid") == service.search(
        query, mode="hybrid", bm25=BM25Config(k1=1.2, b=0.75), rrf=RRFConfig(k=60),
    )


@pytest.mark.parametrize("mode,options,message", [
    ("bm25", {"rrf": RRFConfig()}, "RRF parameters apply only to hybrid"),
    ("semantic", {"rrf": RRFConfig()}, "RRF parameters apply only to hybrid"),
    ("semantic", {"bm25": BM25Config()}, "BM25 parameters apply only to bm25 and hybrid"),
    ("dense", {}, "Unknown search mode"),
])
def test_scoring_parameters_must_belong_to_the_selected_mode(
    corpus_factory, tmp_path, no_default_encoder, mode, options, message,
):
    service = RetrievalService(two_libraries(corpus_factory), embedding_cache=tmp_path)
    with pytest.raises(ValueError, match=message):
        service.search(SearchQuery(text="tables"), mode=mode, **options)
    assert list(tmp_path.iterdir()) == []


@pytest.mark.parametrize("mode", ["semantic", "hybrid"])
def test_missing_vectors_are_actionable_and_never_prepared_implicitly(
    corpus_factory, tmp_path, mode,
):
    corpora = two_libraries(corpus_factory)
    encoder = FakeEncoder()
    cache = tmp_path / "vectors"
    service = RetrievalService(corpora, embedding_cache=cache, encoder=encoder)
    status = service.semantic_status()
    assert (status.available, status.detail) == (False, MISSING_EMBEDDINGS)
    with pytest.raises(UserFacingError, match="liblens prepare-embeddings") as error:
        service.search(SearchQuery(text="tables"), mode=mode)
    assert isinstance(error.value.__cause__, EmbeddingCacheMissing)
    assert not cache.exists()
    assert encoder.passage_calls == encoder.query_calls == []
    # A failed load is not memoized: preparing afterwards makes the same service usable.
    prepare_embeddings(corpora, cache_dir=cache, encoder=encoder)
    assert service.semantic_status().available is True
    assert service.search(SearchQuery(text="tables"), mode=mode).hits


@pytest.mark.parametrize("removed", ["manifest.json", "vectors.jsonl"])
def test_incomplete_cache_entries_are_integrity_failures_not_missing(
    corpus_factory, tmp_path, removed,
):
    corpora = two_libraries(corpus_factory)
    encoder = FakeEncoder()
    prepare_embeddings(corpora, cache_dir=tmp_path, encoder=encoder)
    prepared_calls = list(encoder.passage_calls)
    entry = embedding_path(tmp_path, corpora[0].snapshot_id, encoder.config)
    (entry / removed).unlink()
    for operation in (
        lambda: load_embeddings(corpora, cache_dir=tmp_path),
        lambda: prepare_embeddings(corpora, cache_dir=tmp_path, encoder=encoder),
    ):
        with pytest.raises(IntegrityError, match="Incomplete embedding cache entry"):
            operation()
    assert encoder.passage_calls == prepared_calls
    assert sorted(path.name for path in entry.iterdir()) == sorted(
        {"manifest.json", "vectors.jsonl"} - {removed}
    )
    service = RetrievalService(corpora, embedding_cache=tmp_path, encoder=encoder)
    status = service.semantic_status()
    assert (status.available, status.detail) == (
        False, "Prepared passage embeddings failed integrity checks.",
    )
    with pytest.raises(IntegrityError):
        service.search(SearchQuery(text="tables"), mode="semantic")


def malformed_json(entry):
    (entry / "manifest.json").write_text("{not json")


def invalid_manifest(entry):
    manifest = json.loads((entry / "manifest.json").read_text())
    manifest["vectors_sha256"] = "not-a-digest"
    (entry / "manifest.json").write_text(json.dumps(manifest))


def entry_is_a_file(entry):
    for child in entry.iterdir():
        child.unlink()
    entry.rmdir()
    entry.write_text("not a directory")


def malformed_vectors(entry):
    from liblens.models import canonical, digest

    body = b"{not json\n"
    manifest = embedding_cache.EmbeddingManifest.model_validate_json(
        (entry / "manifest.json").read_bytes()
    ).model_copy(update={"vectors_size": len(body), "vectors_sha256": digest(body)})
    (entry / "vectors.jsonl").write_bytes(body)
    (entry / "manifest.json").write_bytes(canonical(manifest) + b"\n")


@pytest.mark.parametrize("damage", [malformed_json, invalid_manifest, entry_is_a_file,
                                    malformed_vectors])
def test_every_corrupt_entry_degrades_semantic_search_alike(corpus_factory, tmp_path, damage):
    # A damaged manifest used to escape as JSONDecodeError/ValidationError/OSError, so
    # serve refused to start (taking BM25 down) while damaged vectors only degraded.
    corpora = two_libraries(corpus_factory)
    encoder = FakeEncoder()
    prepare_embeddings(corpora, cache_dir=tmp_path, encoder=encoder)
    damage(embedding_path(tmp_path, corpora[0].snapshot_id, encoder.config))
    with pytest.raises(IntegrityError) as error:
        load_embeddings(corpora, cache_dir=tmp_path)
    assert str(tmp_path) not in str(error.value)
    service = RetrievalService(corpora, embedding_cache=tmp_path, encoder=encoder)
    assert service.semantic_status() == SemanticStatus(
        available=False, detail="Prepared passage embeddings failed integrity checks.",
    )
    assert service.search(SearchQuery(text="tables")).hits


def test_missing_vectors_are_reported_without_revalidating_the_corpus(
    corpus_factory, tmp_path, monkeypatch,
):
    service = RetrievalService(two_libraries(corpus_factory), embedding_cache=tmp_path,
                               encoder=FakeEncoder())

    def full_load(*args, **kwargs):
        raise AssertionError("absent vectors must be detected before a full load")

    monkeypatch.setattr(embedding_cache, "load_semantic_index", full_load)
    for _ in range(3):
        assert service.semantic_status().detail == MISSING_EMBEDDINGS


def test_absent_entry_is_missing_and_still_a_file_not_found_error(corpus_factory, tmp_path):
    corpus = corpus_factory(("body",))
    with pytest.raises(EmbeddingCacheMissing) as error:
        load_embeddings((corpus,), cache_dir=tmp_path)
    assert isinstance(error.value, FileNotFoundError)


def test_bundle_selection_matches_corpus_loader(tmp_path):
    selection = CorpusSelection(bundle_dir=GOLDEN.parent, snapshot_ids=(GOLDEN.name,))
    assert selection.load() == (load_bundle(GOLDEN),)
    service = RetrievalService.from_selection(selection, embedding_cache=tmp_path)
    assert service.snapshot_ids == (GOLDEN.name,)


def test_database_selection_requires_a_url():
    with pytest.raises(ValueError, match="requires a database URL"):
        CorpusSelection(source="database").load()


def test_cli_failure_reports_record_the_search_mode(tmp_path, monkeypatch, capsys):
    monkeypatch.setattr(sys, "argv", [
        "liblens", "search", "--data-dir", str(tmp_path), "--bundle-dir", str(GOLDEN.parent),
        "--snapshot", GOLDEN.name, "--query", "execute", "--mode", "hybrid",
        "--embedding-cache", str(tmp_path / "vectors"),
    ])
    assert cli.main() == 1
    captured = capsys.readouterr()
    report = json.loads(captured.err)
    assert captured.out == ""
    assert report["mode"] == "hybrid"
    assert report["error"].startswith("UserFacingError: Prepared passage embeddings are missing")
    assert json.loads(Path(report["report_path"]).read_text()) == report
