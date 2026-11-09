"""End-to-end regression flows across WP1 ingestion, WP2 BM25, WP3 semantic/hybrid, WP4 API/UI.

Each test drives real `liblens` processes and a live HTTP server (see conftest.py) and
accepts the run against expected results written down here, not against values the
code computes in-process. Run only these with `pytest -m regression`, or skip them
with `-m "not regression"`.
"""

from __future__ import annotations

import json
import re
import shutil
from dataclasses import dataclass
from pathlib import Path

import pytest
from harness import Server, Workspace, free_port, liblens

from liblens.search import CATEGORIES
from liblens.service import MISSING_EMBEDDINGS

pytestmark = pytest.mark.regression


@dataclass(frozen=True)
class Case:
    library: str
    query: str
    category: str
    heading: str  # expected in the heading path of the top hit's best passage
    semantic: bool = False  # the offline encoder shares enough vocabulary to rank it first


CASES = (
    Case("airflow", "task dependencies and retries in a DAG",
         "Data pipelines and workflow orchestration", "Tasks"),
    Case("scrapy", "start a new web scraping project with spiders",
         "HTTP and networking", "Creating a project"),
    Case("pymupdf", "open a PDF document and read pages",
         "Document parsing and extraction", "Opening a File", semantic=True),
    Case("lancedb", "connect to a vector database table",
         "Databases and storage", "Create a new table", semantic=True),
    Case("spacy", "named entities and part-of-speech tagging",
         "Text processing and retrieval", "Part-of-speech tagging"),
    Case("marshmallow", "custom field validation and error messages",
         "Serialization and validation", "Customizing error messages", semantic=True),
)
CASE_IDS = [case.library for case in CASES]


def search(workspace: Workspace, case_query: str, *options: str, **selection) -> dict:
    run = liblens("search", *workspace.selection(**selection), "--query", case_query,
                  *options, cwd=workspace.root)
    assert run.code == 0, run.stderr
    assert run.report["outcome"] == "succeeded"
    return run.report


def slugs(result: dict) -> list[str]:
    return [hit["library"]["slug"] for hit in result["hits"]]


def tree(path: Path) -> dict[str, bytes]:
    return {str(item.relative_to(path)): item.read_bytes()
            for item in sorted(path.rglob("*")) if item.is_file()}


# --- WP1: capture -> rebuild -> bundle --------------------------------------------------


def test_wp1_every_library_rebuilds_into_a_reproducible_bundle(workspace, tmp_path):
    for slug, run in workspace.rebuilds.items():
        assert run.code == 0, run.stderr
        assert run.report["outcome"] == "succeeded"
        assert run.report["library"] == slug
        bundle = workspace.bundles / run.report["result"]["snapshot_id"]
        assert {path.name for path in bundle.iterdir()} >= {
            "manifest.json", "libraries.jsonl", "documents.jsonl", "passages.jsonl", "raw",
        }
        (library,) = [json.loads(line) for line in (bundle / "libraries.jsonl").read_text().splitlines()]
        assert library["slug"] == slug
        assert (bundle / "passages.jsonl").read_text().strip()
        assert Path(run.report["report_path"]).is_file()
    assert len(set(workspace.snapshot_ids)) == len(workspace.rebuilds) == 6

    # Rebuilding the same capture offline gives the same snapshot, byte for byte.
    again = liblens("rebuild", "--library", "airflow",
                    "--capture", str(workspace.captures["airflow"]),
                    "--data-dir", str(workspace.data), "--out", str(tmp_path), cwd=workspace.root)
    snapshot = workspace.rebuilds["airflow"].report["result"]["snapshot_id"]
    assert again.report["result"]["snapshot_id"] == snapshot
    assert tree(tmp_path / snapshot) == tree(workspace.bundles / snapshot)


# --- WP1 -> WP2: bundles feed BM25 search ---------------------------------------------


@pytest.mark.parametrize("case", CASES, ids=CASE_IDS)
def test_wp2_bm25_ranks_the_expected_library_with_sourced_evidence(workspace, case):
    report = search(workspace, case.query, "--top-k", "3", "--evidence-k", "2")
    result = report["result"]
    assert sorted(result["snapshot_ids"]) == workspace.snapshot_ids
    top = result["hits"][0]
    assert top["library"]["slug"] == case.library
    assert top["category"] == case.category
    scores = [hit["score"] for hit in result["hits"]]
    assert scores == sorted(scores, reverse=True)
    best = top["evidence"][0]
    assert any(case.heading in heading for heading in best["heading_path"])
    assert best["snapshot_id"] == top["snapshot_id"]
    for passage in top["evidence"]:
        assert passage["source_url"].startswith(top["library"]["official_url"])
    # The saved report is the printed report.
    assert json.loads(Path(report["report_path"]).read_text()) == report


def test_wp2_category_filters_and_no_hit_queries(workspace):
    filtered = search(workspace, "open a document", "--category", "Document parsing and extraction")
    assert slugs(filtered["result"]) == ["pymupdf"]
    assert filtered["result"]["eligible_counts"]["libraries"] == 1

    # "pdf" occurs only in PyMuPDF's docs, so another category has no hit for it.
    assert slugs(search(workspace, "pdf")["result"]) == ["pymupdf"]
    other = search(workspace, "pdf", "--category", "Serialization and validation")
    assert other["result"]["hits"] == []
    assert other["result"]["eligible_counts"]["libraries"] == 1
    assert search(workspace, "xyzzy qwertyuiop")["result"]["hits"] == []


# --- WP1 -> WP3: bundles feed vector preparation and semantic/hybrid search ------------


def cache_state(cache: Path) -> dict[str, tuple[int, bytes]]:
    return {str(path.relative_to(cache)): (path.stat().st_mtime_ns, path.read_bytes())
            for path in sorted(cache.rglob("*")) if path.is_file()}


def test_wp3_prepare_covers_every_snapshot_and_reuses_the_cache(workspace, prepared):
    assert prepared.code == 0, prepared.stderr
    result = prepared.report["result"]
    assert sorted(result["snapshot_ids"]) == workspace.snapshot_ids
    cache = workspace.root / "embeddings"
    vectors = sorted(cache.rglob("vectors.jsonl"))
    assert len(vectors) == 6
    passages = sum(len((workspace.bundles / snapshot / "passages.jsonl").read_text().splitlines())
                   for snapshot in workspace.snapshot_ids)
    assert sum(len(path.read_text().splitlines()) for path in vectors) == passages

    before = cache_state(cache)
    snapshots = [item for snapshot in workspace.snapshot_ids for item in ("--snapshot", snapshot)]
    again = liblens("prepare-embeddings", *workspace.selection(), *snapshots, cwd=workspace.root)
    assert again.code == 0, again.stderr
    assert again.report["result"]["manifests"] == result["manifests"]
    assert cache_state(cache) == before


@pytest.mark.parametrize("case", [case for case in CASES if case.semantic],
                         ids=[case.library for case in CASES if case.semantic])
def test_wp3_semantic_search_uses_the_prepared_vectors(workspace, prepared, case):
    report = search(workspace, case.query, "--mode", "semantic", "--top-k", "3")
    assert report["embedding_config"] == prepared.report["result"]["embedding_config"]
    assert slugs(report["result"])[0] == case.library
    assert "bm25_scoring" not in report["result"]


@pytest.mark.parametrize("case", CASES[:3], ids=CASE_IDS[:3])
def test_wp3_hybrid_fuses_the_bm25_and_semantic_rankings(workspace, prepared, case):
    every = ("--top-k", "6", "--evidence-k", "1")
    bm25 = slugs(search(workspace, case.query, *every)["result"])
    semantic = slugs(search(workspace, case.query, "--mode", "semantic", *every)["result"])
    hybrid = search(workspace, case.query, "--mode", "hybrid", *every)["result"]
    k = hybrid["scoring"]["k"]
    for hit in hybrid["hits"]:
        slug = hit["library"]["slug"]
        assert hit["bm25_rank"] == (bm25.index(slug) + 1 if slug in bm25 else None)
        assert hit["semantic_rank"] == (semantic.index(slug) + 1 if slug in semantic else None)
        expected = sum(1 / (k + rank) for rank in (hit["bm25_rank"], hit["semantic_rank"])
                       if rank is not None)
        assert hit["score"] == pytest.approx(expected)
    scores = [hit["score"] for hit in hybrid["hits"]]
    assert scores == sorted(scores, reverse=True)
    assert set(slugs(hybrid)) == set(bm25) | set(semantic)


# --- WP2/WP3 -> WP4: the API serves the same results as the CLI -------------------------


@pytest.mark.parametrize("mode", ["bm25", "semantic", "hybrid"])
def test_wp4_api_returns_exactly_what_the_cli_returns(workspace, server, mode):
    for case in (CASES[2], CASES[5]):
        cli = search(workspace, case.query, "--mode", mode, "--top-k", "3", "--evidence-k", "2")
        response = server.get("/api/search", query=case.query, mode=mode, top_k=3, evidence_k=2)
        assert response.status == 200
        body = response.json()
        assert body["mode"] == mode
        assert body["result"] == cli["result"]


def test_wp4_catalog_and_health_describe_the_rebuilt_bundles(workspace, server):
    health = server.get("/api/health").json()
    assert health["status"] == "ok"
    assert sorted(health["snapshot_ids"]) == workspace.snapshot_ids
    assert health["semantic"] == {"available": True, "detail": None}
    passages = sum(len((workspace.bundles / snapshot / "passages.jsonl").read_text().splitlines())
                   for snapshot in workspace.snapshot_ids)
    assert health["counts"]["libraries"] == 6
    assert health["counts"]["passages"] == passages

    libraries = server.get("/api/libraries").json()
    by_slug = {item["library"]["slug"]: item for item in libraries}
    assert set(by_slug) == {case.library for case in CASES}
    for case in CASES:
        item = by_slug[case.library]
        assert item["category"] == case.category
        assert item["snapshot_id"] == workspace.rebuilds[case.library].report["result"]["snapshot_id"]

    categories = {item["category"]: item["libraries"] for item in server.get("/api/categories").json()}
    assert list(categories) == list(CATEGORIES)
    assert {category for category, count in categories.items() if count} == {
        case.category for case in CASES
    }
    filtered = server.get("/api/libraries", category="Document parsing and extraction").json()
    assert [item["library"]["slug"] for item in filtered] == ["pymupdf"]


def test_wp4_ui_page_loads_its_assets_and_every_api_call_it_makes(server):
    page = server.get("/")
    assert page.status == 200
    assert page.headers["content-type"].startswith("text/html")
    assert "default-src 'none'" in page.headers["content-security-policy"]
    html = page.body.decode()
    assets = re.findall(r'(?:src|href)="(/static/[^"]+)"', html)
    assert sorted(assets) == ["/static/app.css", "/static/app.js"]
    for asset in assets:
        assert server.get(asset).status == 200
    script = server.get("/static/app.js").body.decode()
    calls = sorted(set(re.findall(r"[\"`](/api/[a-z]+)", script)))
    assert calls == ["/api/categories", "/api/health", "/api/search"]
    for call in calls:
        response = server.get(call, query="tables") if call == "/api/search" else server.get(call)
        assert response.status == 200, call
        assert response.headers["content-type"] == "application/json"


# --- Degraded and broken states propagate consistently across WPs ----------------------


def test_without_prepared_vectors_bm25_keeps_working_and_semantic_explains(
    workspace, server, cold_server,
):
    cold, cache = cold_server
    assert cold.get("/api/health").json()["semantic"] == {
        "available": False, "detail": MISSING_EMBEDDINGS,
    }
    for mode in ("semantic", "hybrid"):
        response = cold.get("/api/search", query="open a PDF", mode=mode)
        assert response.status == 503
        assert response.json() == {"detail": MISSING_EMBEDDINGS}
        # The CLI gives the same instructions for the same state.
        run = liblens("search", *workspace.selection(cache=cache), "--mode", mode,
                      "--query", "open a PDF", cwd=workspace.root)
        assert run.code == 1
        assert run.report["error"] == f"UserFacingError: {MISSING_EMBEDDINGS}"
    query = {"query": "open a PDF document", "top_k": 3}
    assert cold.get("/api/search", **query).json()["result"] == \
        server.get("/api/search", **query).json()["result"]
    assert not cache.exists()


def test_a_tampered_bundle_is_rejected_by_search_and_serve(workspace, bundle_copy):
    snapshot = workspace.rebuilds["pymupdf"].report["result"]["snapshot_id"]
    passages = bundle_copy / snapshot / "passages.jsonl"
    passages.write_text(passages.read_text().replace("pymupdf", "pymupdf2", 1))

    run = liblens("search", *workspace.selection(bundles=bundle_copy), "--query", "open a PDF",
                  cwd=workspace.root)
    assert run.code == 1
    assert run.report["outcome"] == "failed"
    assert run.report["error"].startswith("IntegrityError")

    # serve must fail while loading, before it binds; a bound server would hang here.
    serve = liblens("serve", *workspace.selection(bundles=bundle_copy),
                    "--port", str(free_port()), cwd=workspace.root, timeout=60)
    assert serve.code == 1
    assert serve.report["outcome"] == "failed"
    assert serve.report["error"].startswith("IntegrityError")


def test_a_corrupt_vector_manifest_degrades_semantic_search_but_serves_bm25(
    workspace, server, prepared, tmp_path,
):
    # Damaged vectors and a damaged manifest must fail alike: semantic search reports
    # an integrity failure and BM25 keeps serving, rather than serve refusing to start.
    cache = tmp_path / "embeddings"
    shutil.copytree(workspace.root / "embeddings", cache)
    (manifest,) = [path for path in cache.rglob("manifest.json")
                   if workspace.rebuilds["pymupdf"].report["result"]["snapshot_id"] in str(path)]
    manifest.write_text("{not json")
    damaged = Server(workspace, *workspace.selection(cache=cache))
    try:
        assert damaged.get("/api/health").json()["semantic"] == {
            "available": False, "detail": "Prepared passage embeddings failed integrity checks.",
        }
        response = damaged.get("/api/search", query="open a PDF", mode="hybrid")
        assert response.status == 500
        assert response.json() == {"detail": "Search artifacts failed integrity checks."}
        query = {"query": "open a PDF document", "top_k": 3}
        assert damaged.get("/api/search", **query).json()["result"] == \
            server.get("/api/search", **query).json()["result"]
    finally:
        damaged.stop()
