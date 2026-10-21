import importlib.util
import json
import subprocess
from copy import deepcopy
from pathlib import Path
from types import SimpleNamespace

import pytest

from liblens.artifacts import load_bundle
from liblens.cli import parser, search_inputs
from liblens.lexical import LexicalIndex
from liblens.models import Block
from liblens.search import CATEGORIES, BM25Config, SearchQuery

GOLDEN = Path("tests/fixtures/airflow-golden/4083b76c5daca9485674011ea58b63e87efcb383a436b84b129c34f81cf2f0f4")


@pytest.fixture
def acceptance():
    spec = importlib.util.spec_from_file_location("search_acceptance", "scripts/search_acceptance.py")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


@pytest.fixture
def selection(acceptance):
    return {slug: f"{i:064x}" for i, slug in enumerate(sorted(acceptance.TASKS), 1)}


@pytest.fixture
def sample(acceptance, selection):
    original = load_bundle(GOLDEN)
    corpora = []
    for (slug, snapshot_id), category in zip(selection.items(), CATEGORIES, strict=True):
        library = original.manifest.capture.spec.library.model_copy(
            update={"slug": slug, "category": category},
        )
        manifest = original.manifest.model_copy(update={
            "capture": original.manifest.capture.model_copy(update={
                "spec": original.manifest.capture.spec.model_copy(update={"library": library}),
            }),
        })
        corpora.append(SimpleNamespace(snapshot_id=snapshot_id, manifest=manifest,
                                       documents=original.documents, passages=original.passages))
    return tuple(corpora)


def empty_payload(selection, details, query=None):
    counts = {key: sum(item["counts"][key] for item in details)
              for key in ("libraries", "documents", "passages", "tokens")}
    return {
        "query": (query or SearchQuery(text="!!!")).model_dump(mode="json"),
        "analysis": {"tokenizer_version": "lexical-v1", "include_headings": True,
                     "category_policy_version": "categories-v1"},
        "scoring": BM25Config().model_dump(mode="json"),
        "snapshot_ids": list(selection.values()), "index_counts": counts,
        "eligible_counts": dict(counts), "hits": [],
    }


def test_stable_comparison_ignores_only_envelope(acceptance, selection, sample):
    payload = empty_payload(selection, acceptance.validate_corpora(selection, sample))
    left = {"outcome": "succeeded", "result": payload, "duration_seconds": 1, "run_id": "a"}
    right = {**left, "duration_seconds": 20, "run_id": "b", "report_path": "elsewhere"}
    assert acceptance.compare_payloads(left, right)
    right = deepcopy(right)
    right["result"]["eligible_counts"]["passages"] -= 1
    assert not acceptance.compare_payloads(left, right)
    with pytest.raises(ValueError):
        acceptance.stable_payload({"outcome": "failed", "result": payload})


def test_no_hit_backend_mismatch_is_not_hidden(acceptance):
    corpus = load_bundle(GOLDEN)
    index = LexicalIndex((corpus,))
    empty = index.search(SearchQuery(text="zznomatchzz")).model_dump(mode="json")
    nonempty = index.search(SearchQuery(text="tasks")).model_dump(mode="json")
    assert nonempty["hits"]
    assert not acceptance.compare_payloads(
        {"outcome": "succeeded", "result": empty},
        {"outcome": "succeeded", "result": nonempty},
    )
    nonempty["hits"][0]["score"] += 1e-12
    nonempty["hits"][0]["evidence"][0]["score"] += 1e-12
    original = index.search(SearchQuery(text="tasks")).model_dump(mode="json")
    assert not acceptance.compare_payloads(
        {"outcome": "succeeded", "result": original},
        {"outcome": "succeeded", "result": nonempty},
    )


@pytest.mark.parametrize("mutation", ["five", "seven", "duplicate-id", "uppercase", "bad-slug", "not-string", "list"])
def test_selection_is_strict(acceptance, selection, tmp_path, mutation):
    if mutation == "five":
        selection.pop("marshmallow")
    elif mutation == "seven":
        selection["other"] = "f" * 64
    elif mutation == "duplicate-id":
        selection["airflow"] = selection["scrapy"]
    elif mutation == "uppercase":
        selection["airflow"] = "A" * 64
    elif mutation == "bad-slug":
        selection["other"] = selection.pop("airflow")
    elif mutation == "not-string":
        selection["airflow"] = 123
    elif mutation == "list":
        selection = list(selection.values())
    path = tmp_path / "selection.json"
    path.write_text(json.dumps(selection))
    with pytest.raises(ValueError):
        acceptance.read_selection(path)


def test_duplicate_json_keys_rejected(acceptance, selection, tmp_path):
    path = tmp_path / "selection.json"
    path.write_text(json.dumps(selection)[:-1] + ', "airflow": "' + "e" * 64 + '"}')
    with pytest.raises(ValueError, match="Duplicate"):
        acceptance.read_selection(path)


def test_selection_sorted_and_checked_against_loaded_identity(acceptance, selection, sample, tmp_path):
    path = tmp_path / "selection.json"
    path.write_text(json.dumps(dict(reversed(list(selection.items())))))
    assert list(acceptance.read_selection(path)) == sorted(selection)
    assert len(acceptance.validate_corpora(selection, sample)) == 6
    with pytest.raises(ValueError, match="explicit selection"):
        acceptance.validate_corpora(selection, sample[:-1])
    sample[0].snapshot_id = "f" * 64
    with pytest.raises(ValueError, match="explicit selection"):
        acceptance.validate_corpora(selection, sample)


def test_duplicate_categories_rejected(acceptance, selection, sample):
    sample[0].manifest = sample[1].manifest
    with pytest.raises(ValueError):
        acceptance.validate_corpora(selection, sample)
    sample[0].manifest = sample[1].manifest.model_copy(update={
        "capture": sample[1].manifest.capture.model_copy(update={
            "spec": sample[1].manifest.capture.spec.model_copy(update={
                "library": sample[1].manifest.capture.spec.library.model_copy(update={"slug": "airflow"}),
            }),
        }),
    })
    with pytest.raises(ValueError, match="categories"):
        acceptance.validate_corpora(selection, sample)


@pytest.mark.parametrize("words,in_budget", [(2999, False), (3000, True), (4000, True), (4001, False)])
def test_budget_counts_nested_text_once(acceptance, words, in_budget):
    corpus = load_bundle(GOLDEN)
    block = Block(kind="table", ordinal=1, text="table body", rows=(("duplicate " * 50,),),
                  heading_path=("metadata " * 30,), source_sha256="a" * 64, children=(
                      Block(kind="code", ordinal=0, text="print sample code", source_sha256="a" * 64),
                  ))
    heading = Block(kind="heading", ordinal=0, text="heading " * (words - 5), source_sha256="a" * 64)
    document = corpus.documents[0].model_copy(update={"blocks": (heading, block)})
    corpus = corpus.model_copy(update={"documents": (document,)})
    detail = acceptance.corpus_details(corpus)
    assert detail["words"] == words
    assert detail["within_proposal_word_target"] is in_budget
    assert detail["pages"][0]["code"][0]["text"] == "print sample code"


def test_no_hit_counts_must_still_match(acceptance, selection, sample):
    details = acceptance.validate_corpora(selection, sample)
    payload = empty_payload(selection, details)
    case = {"query": SearchQuery(text="!!!"), "expected_library": None, "no_hits": True}
    assert acceptance.check_result(payload, case=case, selection=selection, details=details, corpora=sample) == []
    payload["index_counts"]["documents"] = 0
    payload["eligible_counts"]["passages"] = 0
    errors = acceptance.check_result(payload, case=case, selection=selection, details=details, corpora=sample)
    assert "index_counts differs from selected corpus" in errors
    assert "eligible_counts differs from selected corpus" in errors


def test_positive_query_cannot_pass_with_identical_empty_results(acceptance, selection, sample):
    details = acceptance.validate_corpora(selection, sample)
    query = SearchQuery(text="schema validation serialization")
    payload = empty_payload(selection, details, query)
    errors = acceptance.check_result(
        payload, case={"query": query, "expected_library": None, "no_hits": False},
        selection=selection, details=details, corpora=sample,
    )
    assert errors == ["expected a lexical match"]


def test_category_filter_counts_only_eligible_library(acceptance, selection, sample):
    details = acceptance.validate_corpora(selection, sample)
    query = SearchQuery(text="!!!", category=details[0]["category"])
    payload = empty_payload(selection, details, query)
    case = {"query": query, "expected_library": None, "no_hits": True}
    errors = acceptance.check_result(payload, case=case, selection=selection, details=details, corpora=sample)
    assert errors == ["eligible_counts differs from selected corpus"]
    payload["eligible_counts"] = details[0]["counts"]
    assert acceptance.check_result(payload, case=case, selection=selection, details=details, corpora=sample) == []


def test_matching_wrong_nonempty_no_hit_results_fail(acceptance):
    corpus = load_bundle(GOLDEN)
    payload = LexicalIndex((corpus,)).search(SearchQuery(text="tasks")).model_dump(mode="json")
    errors = acceptance.check_result(
        payload, case={"query": SearchQuery(text="tasks"), "expected_library": None, "no_hits": True},
        selection={"airflow": corpus.snapshot_id}, details=[acceptance.corpus_details(corpus)], corpora=(corpus,),
    )
    assert errors == ["expected no hits"]


def test_case_inventory_has_six_tasks_filters_and_override(acceptance, selection, sample):
    cases = acceptance.query_cases(acceptance.validate_corpora(selection, sample))
    assert len(cases) == 15
    assert sum(case["query"].category is not None for case in cases) == 6
    assert {case["expected_library"] for case in cases if case["expected_library"]} == set(selection)
    assert sum(case["no_hits"] for case in cases) == 2
    assert cases[-1]["scoring"] == BM25Config(k1=0.9, b=0.4)


def test_cli_command_passes_same_explicit_selection_and_private_credentials(acceptance, selection, tmp_path, monkeypatch):
    calls = []
    monkeypatch.setattr(acceptance, "stable_payload", lambda envelope: envelope["result"])

    def run(command, **kwargs):
        calls.append((command, kwargs))
        return subprocess.CompletedProcess(command, 0, '{"result": {}}', "")

    monkeypatch.setattr(acceptance.subprocess, "run", run)
    case = {"query": SearchQuery(text="schema", category=CATEGORIES[1]),
            "scoring": BM25Config(k1=0.9, b=0.4)}
    for source in ("bundles", "database"):
        acceptance.run_cli(case=case, source=source, selection=selection, data_dir=tmp_path,
                           report_dir=tmp_path / source, database_url="secret-url")
    for command, kwargs in calls:
        command_parser = parser()
        parsed = command_parser.parse_args(command[3:])
        assert search_inputs(parsed, command_parser) == (case["query"], case["scoring"])
        assert ("--bundle-dir" in command) is (parsed.source == "bundles")
        assert command[:4] == ["uv", "run", "liblens", "search"]
        assert [command[i + 1] for i, value in enumerate(command) if value == "--snapshot"] == list(selection.values())
        assert command[command.index("--k1") + 1] == "0.9"
        assert command[command.index("--b") + 1] == "0.4"
        assert command[command.index("--category") + 1] == CATEGORIES[1]
        assert "secret-url" not in command
        assert kwargs["env"]["DATABASE_URL"] == "secret-url"
    assert calls[0][0][calls[0][0].index("--data-dir") + 1] != calls[1][0][calls[1][0].index("--data-dir") + 1]


def test_repeat_runs_write_isolated_reports_without_live_cli(acceptance, selection, sample, tmp_path, monkeypatch, capsys):
    path = tmp_path / "selection.json"
    path.write_text(json.dumps(selection))
    details = acceptance.validate_corpora(selection, sample)
    payload = empty_payload(selection, details)
    monkeypatch.setattr(acceptance, "load_bundle_corpora", lambda *a, **kw: sample)
    monkeypatch.setattr(acceptance, "query_cases", lambda _: [
        {"id": "tokenless", "query": SearchQuery(text="!!!"), "expected_library": None, "no_hits": True},
    ])
    calls = []

    def run(command, **kwargs):
        calls.append(command)
        return subprocess.CompletedProcess(command, 0, json.dumps({"outcome": "succeeded", "result": payload}), "")

    monkeypatch.setattr(acceptance.subprocess, "run", run)
    reports = []
    for _ in range(2):
        assert acceptance.main(["--selection", str(path), "--data-dir", str(tmp_path)]) == 0
        report = json.loads(capsys.readouterr().out)
        reports.append(report)
        assert json.loads(Path(report["report_path"]).read_text()) == report
        assert report["selection"] == selection
        assert report["corpus_status"].startswith("development")
        assert report["queries"][0]["results"]["bundles"]["hits"] == []
        assert report["queries"][0]["parity"]
    assert reports[0]["report_path"] != reports[1]["report_path"]
    assert len({command[command.index("--data-dir") + 1] for command in calls}) == 4


def test_failure_output_does_not_echo_credentials(acceptance, selection, sample, tmp_path, monkeypatch, capsys):
    path = tmp_path / "selection.json"
    path.write_text(json.dumps(selection))
    monkeypatch.setattr(acceptance, "load_bundle_corpora", lambda *a, **kw: sample)

    def fail(*args, **kwargs):
        raise RuntimeError("postgresql://username:password@host/database password")

    monkeypatch.setattr(acceptance.subprocess, "run", fail)
    out = tmp_path / "out.json"
    assert acceptance.main(["--selection", str(path), "--data-dir", str(tmp_path),
                            "--database-url", "postgresql://username:password@host/database",
                            "--out", str(out)]) == 1
    stdout = capsys.readouterr().out
    assert "password" not in stdout
    assert "username" not in out.read_text()
    report = json.loads(stdout)
    assert len(report["queries"]) == 15
    assert all(not entry["ok"] for entry in report["queries"])
    assert all(len(entry["errors"]) == 2 for entry in report["queries"])
