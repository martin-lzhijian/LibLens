"""Search API over a prebuilt RetrievalService, with local fake vectors only."""

import json
import re
import sys

import pytest
import uvicorn
from fastapi.testclient import TestClient
from test_embedding_cache import FakeEncoder
from test_lexical import GOLDEN
from test_lexical import corpus_factory as corpus_factory
from test_service import two_libraries

from liblens import cli, corpus_selection
from liblens.api import MAX_TOP_K, WEB_DIR, create_app
from liblens.embedding_cache import embedding_path, prepare_embeddings
from liblens.search import CATEGORIES, MAX_RRF_K, BM25Config, RRFConfig, SearchQuery
from liblens.service import MISSING_EMBEDDINGS, RetrievalService


def client_for(corpora, cache, *, prepared=True):
    encoder = FakeEncoder()
    if prepared:
        prepare_embeddings(corpora, cache_dir=cache, encoder=encoder)
    service = RetrievalService(corpora, embedding_cache=cache, encoder=encoder)
    return TestClient(create_app(service)), service


@pytest.fixture
def api(corpus_factory, tmp_path):
    return client_for(two_libraries(corpus_factory), tmp_path)


@pytest.mark.parametrize("params,mode,options", [
    ({}, "bm25", {}),
    ({"k1": 2.0, "b": 1.0}, "bm25", {"bm25": BM25Config(k1=2.0, b=1.0)}),
    ({"k1": 0.9}, "bm25", {"bm25": BM25Config(k1=0.9)}),
    ({"mode": "semantic"}, "semantic", {}),
    ({"mode": "hybrid", "rrf_k": 7, "b": 0.4}, "hybrid",
     {"bm25": BM25Config(b=0.4), "rrf": RRFConfig(k=7)}),
])
def test_search_matches_the_service_for_every_mode(api, params, mode, options):
    client, service = api
    response = client.get("/api/search", params={"query": "tables", "top_k": 2,
                                                 "evidence_k": 1, **params})
    assert response.status_code == 200
    body = response.json()
    assert body["mode"] == mode
    assert body["took_ms"] >= 0
    expected = service.search(SearchQuery(text="tables", top_k=2, evidence_k=1),
                              mode=mode, **options)
    assert body["result"] == expected.model_dump(mode="json")


def test_category_filter_is_applied(api):
    client, _ = api
    category = "Document parsing and extraction"
    body = client.get("/api/search", params={"query": "tables", "category": category}).json()
    assert body["result"]["query"]["category"] == category
    assert [hit["library"]["slug"] for hit in body["result"]["hits"]] == ["alpha"]


@pytest.mark.parametrize("params,message", [
    ({"query": "x", "rrf_k": 7}, "rrf_k applies only to hybrid"),
    ({"query": "x", "mode": "semantic", "rrf_k": 7}, "rrf_k applies only to hybrid"),
    ({"query": "x", "mode": "semantic", "k1": 1.0}, "k1 and b apply only"),
    ({"query": "x", "mode": "semantic", "b": 0.5}, "k1 and b apply only"),
    ({"query": "   "}, "non-whitespace"),
    ({"query": ""}, "at least 1 character"),
    ({"query": "x" * 501}, "at most 500 characters"),
    ({"query": "x", "top_k": MAX_TOP_K + 1}, "less than or equal to 50"),
    ({"query": "x", "evidence_k": 0}, "greater than or equal to 1"),
    ({"query": "x", "b": 1.5}, "less than or equal to 1"),
    ({"query": "x", "k1": "nan"}, "finite number"),
    ({"query": "x", "rrf_k": -1, "mode": "hybrid"}, "greater than or equal to 0"),
    ({"query": "x", "rrf_k": MAX_RRF_K + 1, "mode": "hybrid"}, f"less than or equal to {MAX_RRF_K}"),
    ({"query": "x", "rrf_k": "9" * 400, "mode": "hybrid"}, f"less than or equal to {MAX_RRF_K}"),
    ({"query": "x", "mode": "dense"}, "'bm25', 'semantic' or 'hybrid'"),
    ({"query": "x", "category": "Web frameworks"}, "HTTP and networking"),
    ({"query": "x", "topk": 3}, "Extra inputs are not permitted"),
    ({}, "Field required"),
])
def test_invalid_requests_are_rejected_before_searching(api, monkeypatch, params, message):
    client, service = api

    def forbidden(*args, **kwargs):
        raise AssertionError("search must not run")

    monkeypatch.setattr(service, "search", forbidden)
    response = client.get("/api/search", params=params)
    assert response.status_code == 422
    assert message in json.dumps(response.json()["detail"])


@pytest.mark.parametrize("mode", ["semantic", "hybrid"])
def test_missing_vectors_return_503_while_bm25_keeps_working(corpus_factory, tmp_path, mode):
    cache = tmp_path / "vectors"
    client, _ = client_for(two_libraries(corpus_factory), cache, prepared=False)
    response = client.get("/api/search", params={"query": "tables", "mode": mode})
    assert response.status_code == 503
    assert response.json() == {"detail": MISSING_EMBEDDINGS}
    assert client.get("/api/search", params={"query": "tables"}).status_code == 200
    health = client.get("/api/health").json()
    assert health["semantic"] == {"available": False, "detail": MISSING_EMBEDDINGS}
    assert not cache.exists()


def test_corrupt_vectors_return_a_generic_500(corpus_factory, tmp_path):
    corpora = two_libraries(corpus_factory)
    client, service = client_for(corpora, tmp_path)
    entry = embedding_path(tmp_path, corpora[0].snapshot_id, service.embedding_config)
    (entry / "vectors.jsonl").write_bytes(b"{}\n")
    response = client.get("/api/search", params={"query": "tables", "mode": "hybrid"})
    assert response.status_code == 500
    assert response.json() == {"detail": "Search artifacts failed integrity checks."}
    assert str(tmp_path) not in response.text


def test_health_reports_selection_counts_and_semantic_status(api):
    client, service = api
    assert client.get("/api/health").json() == {
        "status": "ok", "snapshot_ids": list(service.snapshot_ids),
        "counts": service.counts.model_dump(mode="json"),
        "semantic": {"available": True, "detail": None},
    }


def test_categories_cover_the_canonical_list_with_library_counts(api):
    client, _ = api
    body = client.get("/api/categories").json()
    assert [item["category"] for item in body] == list(CATEGORIES)
    counts = {item["category"]: item["libraries"] for item in body}
    assert counts["Document parsing and extraction"] == 1
    assert counts["Data pipelines and workflow orchestration"] == 1
    assert sum(counts.values()) == 2


def test_libraries_list_and_filter(api):
    client, service = api
    everything = client.get("/api/libraries").json()
    assert everything == [item.model_dump(mode="json") for item in service.libraries]
    filtered = client.get("/api/libraries",
                          params={"category": "Document parsing and extraction"}).json()
    assert [item["library"]["slug"] for item in filtered] == ["alpha"]
    assert client.get("/api/libraries", params={"category": "nope"}).status_code == 422


def test_openapi_schema_documents_the_search_contract(api):
    client, _ = api
    schema = client.get("/openapi.json").json()
    parameters = {item["name"] for item in schema["paths"]["/api/search"]["get"]["parameters"]}
    assert parameters == {"query", "mode", "category", "top_k", "evidence_k", "k1", "b", "rrf_k"}
    assert {"200", "422", "500", "503"} <= set(schema["paths"]["/api/search"]["get"]["responses"])


def serve(monkeypatch, tmp_path, *options):
    started = []
    monkeypatch.setattr(uvicorn, "run", lambda app, **kwargs: started.append((app, kwargs)))
    monkeypatch.setattr(sys, "argv", ["liblens", "serve", "--data-dir", str(tmp_path), *options])
    return cli.main(), started


def test_serve_builds_the_service_before_binding(monkeypatch, capsys, tmp_path):
    code, started = serve(monkeypatch, tmp_path, "--bundle-dir", str(GOLDEN.parent),
                          "--snapshot", GOLDEN.name, "--embedding-cache", str(tmp_path / "v"),
                          "--port", "8123")
    assert code == 0
    (app, kwargs) = started[0]
    assert kwargs == {"host": "127.0.0.1", "port": 8123}
    summary = json.loads(capsys.readouterr().err)
    assert summary["snapshot_ids"] == [GOLDEN.name]
    assert summary["semantic"]["available"] is False
    client = TestClient(app)
    assert client.get("/api/search", params={"query": "execute"}).json()["result"]["hits"]
    assert not (tmp_path / "v").exists()


def test_serve_startup_failures_are_sanitized_and_do_not_bind(monkeypatch, capsys, tmp_path):
    url = "postgresql://reader:hunter2@secret-host/private-db"

    def broken(**kwargs):
        raise RuntimeError(f"could not connect to {url}")

    monkeypatch.setattr(corpus_selection, "load_database_corpora", broken)
    code, started = serve(monkeypatch, tmp_path, "--source", "database", "--database-url", url)
    assert code == 1
    assert started == []
    captured = capsys.readouterr()
    report = json.loads(captured.err)
    assert report["outcome"] == "failed"
    assert report["error"].startswith("Database serve failed.")
    assert "hunter2" not in captured.err and "secret-host" not in captured.err


@pytest.mark.parametrize("port", ["-1", "65536"])
def test_serve_rejects_invalid_ports(monkeypatch, tmp_path, port):
    with pytest.raises(SystemExit) as error:
        serve(monkeypatch, tmp_path, "--port", port)
    assert error.value.code == 2


def test_index_page_is_served_with_a_strict_policy(api):
    client, _ = api
    response = client.get("/")
    assert response.status_code == 200
    assert response.headers["content-type"].startswith("text/html")
    assert response.headers["cache-control"] == "no-cache"
    policy = response.headers["content-security-policy"]
    assert "script-src 'self'" in policy and "default-src 'none'" in policy
    assert response.headers["x-content-type-options"] == "nosniff"
    for marker in ('id="search-form"', 'name="mode" value="hybrid"', 'id="category"',
                   'src="/static/app.js"', 'href="/static/app.css"'):
        assert marker in response.text


@pytest.mark.parametrize("path,content_type", [
    ("/static/app.js", "text/javascript"), ("/static/app.css", "text/css"),
])
def test_static_assets_are_served(api, path, content_type):
    client, _ = api
    response = client.get(path)
    assert response.status_code == 200
    assert response.headers["content-type"].startswith(content_type)
    assert "content-security-policy" in response.headers


def test_page_has_no_inline_code_the_policy_would_block():
    page = (WEB_DIR / "index.html").read_text()
    assert re.findall(r"<script(?![^>]*\bsrc=)", page) == []
    assert "<style" not in page and " style=" not in page
    assert re.findall(r"\son[a-z]+\s*=", page) == []
    script = (WEB_DIR / "app.js").read_text()
    # Server text is inserted with textContent; HTML parsing sinks are not used.
    assert not re.search(r"innerHTML|outerHTML|insertAdjacentHTML|document\.write|eval\(", script)


def test_api_docs_keep_their_default_policy(api):
    client, _ = api
    assert "content-security-policy" not in client.get("/docs").headers
    assert "content-security-policy" in client.get("/api/health").headers
