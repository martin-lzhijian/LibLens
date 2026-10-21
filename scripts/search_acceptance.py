from __future__ import annotations

import argparse
import json
import os
import re
import subprocess
from collections import Counter
from pathlib import Path
from urllib.parse import urldefrag
from uuid import uuid4

from liblens.artifacts import atomic_write
from liblens.corpus_selection import load_bundle_corpora
from liblens.ingestion import DEFAULT_DATABASE_URL
from liblens.lexical import tokenize
from liblens.models import canonical, utc_now
from liblens.search import CATEGORIES, BM25Config, SearchQuery, SearchResponse, canonical_category

TASKS = {
    "airflow": "airflow DAG scheduling",
    "scrapy": "scrapy spider selectors",
    "pymupdf": "PDF extract text",
    "lancedb": "vector similarity search",
    "spacy": "named entity recognition",
    "marshmallow": "schema validation serialization",
}
WORD_COUNT_RULE = (
    "Sum len(block.text.split()) once per document block, recursively. Includes headings "
    "and code. Excludes metadata, heading_path, passage copies, and duplicated table rows."
)


def read_selection(path: Path) -> dict[str, str]:
    def unique(pairs):
        result = {}
        for key, value in pairs:
            if key in result:
                raise ValueError("Duplicate selection key")
            result[key] = value
        return result

    selection = json.loads(path.read_text(), object_pairs_hook=unique)
    if not isinstance(selection, dict) or set(selection) != set(TASKS):
        raise ValueError("Selection must contain exactly the six sample libraries")
    if any(not isinstance(value, str) or not re.fullmatch(r"[0-9a-f]{64}", value)
           for value in selection.values()):
        raise ValueError("Snapshot IDs must be lowercase SHA256 digests")
    if len(set(selection.values())) != 6:
        raise ValueError("Selection must contain six distinct snapshot IDs")
    return dict(sorted(selection.items()))


def walk(blocks):
    for block in blocks:
        yield block
        yield from walk(block.children)


def corpus_details(corpus) -> dict:
    library = corpus.manifest.capture.spec.library
    pages = []
    for document in corpus.documents:
        blocks = tuple(walk(document.blocks))
        pages.append({
            "document_id": document.id,
            "source_url": document.final_url,
            "words": sum(len(block.text.split()) for block in blocks),
            "code": [
                {"text": block.text, "language": block.language, "variant": block.variant,
                 "source_sha256": block.source_sha256}
                for block in blocks if block.kind == "code"
            ],
        })
    words = sum(page["words"] for page in pages)
    return {
        "library": library.model_dump(mode="json"),
        "category": canonical_category(library.category),
        "snapshot_id": corpus.snapshot_id,
        "capture_finished_at": corpus.manifest.capture.finished_at,
        "record_files": [item.model_dump(mode="json") for item in corpus.manifest.files],
        "counts": {
            "libraries": 1, "documents": len(corpus.documents), "passages": len(corpus.passages),
            "tokens": sum(len(tokenize(" ".join((*p.heading_path, p.text))))
                          for p in corpus.passages),
        },
        "words": words,
        "within_proposal_word_target": 3000 <= words <= 4000,
        "pages": pages,
    }


def validate_corpora(selection, corpora):
    actual = {corpus.manifest.capture.spec.library.slug: corpus.snapshot_id for corpus in corpora}
    if len(corpora) != 6 or actual != selection:
        raise ValueError("Loaded libraries do not match the explicit selection")
    details = [corpus_details(corpus) for corpus in corpora]
    if {item["category"] for item in details} != set(CATEGORIES):
        raise ValueError("Selection must cover six distinct canonical categories")
    return details


def query_cases(details):
    cases = []
    for item in details:
        slug = item["library"]["slug"]
        cases.append({"id": f"task-{slug}", "query": SearchQuery(text=TASKS[slug]),
                      "expected_library": None, "no_hits": False})
        cases.append({"id": f"identifier-{slug}",
                      "query": SearchQuery(text=slug, category=item["category"]),
                      "expected_library": slug, "no_hits": False})
    for name, text in (("tokenless", "! ? ..."), ("no-hit", "zzliblensnomatchzz987654321")):
        cases.append({"id": name, "query": SearchQuery(text=text),
                      "expected_library": None, "no_hits": True})
    cases.append({"id": "bm25-override", "query": SearchQuery(text=TASKS["marshmallow"]),
                  "expected_library": None, "no_hits": False,
                  "scoring": BM25Config(k1=0.9, b=0.4)})
    return cases


def stable_payload(envelope: dict) -> dict:
    if envelope.get("outcome") != "succeeded":
        raise ValueError("CLI did not report success")
    payload = envelope["result"]
    SearchResponse.model_validate(payload)
    return payload


def compare_payloads(bundle: dict, database: dict) -> bool:
    return stable_payload(bundle) == stable_payload(database)


def run_cli(*, case, source, selection, data_dir, report_dir, database_url):
    query = case["query"]
    command = [
        "uv", "run", "liblens", "search", "--query", query.text, "--source", source,
        "--data-dir", str(report_dir),
        "--top-k", str(query.top_k), "--evidence-k", str(query.evidence_k),
    ]
    if source == "bundles":
        command.extend(("--bundle-dir", str(data_dir / "bundles")))
    for snapshot_id in selection.values():
        command.extend(("--snapshot", snapshot_id))
    if query.category is not None:
        command.extend(("--category", query.category))
    if "scoring" in case:
        command.extend(("--k1", str(case["scoring"].k1), "--b", str(case["scoring"].b)))
    env = {**os.environ, "DATABASE_URL": database_url}
    completed = subprocess.run(
        command, cwd=Path(__file__).resolve().parents[1], env=env,
        text=True, capture_output=True, timeout=180, check=False,
    )
    if completed.returncode:
        raise RuntimeError("CLI returned a nonzero exit code")
    return stable_payload(json.loads(completed.stdout))


def check_result(payload, *, case, selection, details, corpora):
    response = SearchResponse.model_validate(payload)
    errors = []
    if response.query != case["query"] or response.scoring != case.get("scoring", BM25Config()):
        errors.append("effective query or scoring differs")
    if response.analysis.model_dump() != {
        "tokenizer_version": "lexical-v1", "include_headings": True,
        "category_policy_version": "categories-v1",
    }:
        errors.append("effective analysis differs")
    if list(response.snapshot_ids) != list(selection.values()):
        errors.append("snapshot selection differs")
    eligible = [item for item in details
                if response.query.category is None or item["category"] == response.query.category]
    for field, items in (("index_counts", details), ("eligible_counts", eligible)):
        expected = {key: sum(item["counts"][key] for item in items)
                    for key in ("libraries", "documents", "passages", "tokens")}
        if getattr(response, field).model_dump() != expected:
            errors.append(f"{field} differs from selected corpus")
    if case["no_hits"] and response.hits:
        errors.append("expected no hits")
    if not case["no_hits"] and not response.hits:
        errors.append("expected a lexical match")
    slugs = [hit.library.slug for hit in response.hits]
    if case["expected_library"] is not None and case["expected_library"] not in slugs:
        errors.append("explicit identifier did not retrieve its library")
    if len(slugs) != len(set(slugs)) or len(slugs) > response.query.top_k:
        errors.append("invalid library hit count")
    if [hit.rank for hit in response.hits] != list(range(1, len(slugs) + 1)):
        errors.append("noncontiguous ranks")
    if [(-hit.score, hit.library.slug) for hit in response.hits] != sorted(
        (-hit.score, hit.library.slug) for hit in response.hits
    ):
        errors.append("library ranking order differs")
    by_slug = {c.manifest.capture.spec.library.slug: c for c in corpora}
    for hit in response.hits:
        corpus = by_slug.get(hit.library.slug)
        if corpus is None or hit.snapshot_id != selection[hit.library.slug]:
            errors.append("hit outside selection")
            continue
        category = canonical_category(corpus.manifest.capture.spec.library.category)
        if hit.category != category or (response.query.category and hit.category != response.query.category):
            errors.append("hit violates category filter")
        if hit.library != corpus.manifest.capture.spec.library:
            errors.append("library metadata differs")
        if len(hit.evidence) > response.query.evidence_k:
            errors.append("evidence exceeds cutoff")
        passages = {p.id: p for p in corpus.passages}
        documents = {d.id: d for d in corpus.documents}
        for evidence in hit.evidence:
            passage = passages.get(evidence.passage_id)
            if passage is None or evidence.document_id != passage.document_id:
                errors.append("unknown evidence passage")
                continue
            document = documents[passage.document_id]
            if (evidence.text, evidence.display_content, evidence.heading_path) != (
                passage.text, passage.display_content, passage.heading_path
            ) or urldefrag(evidence.source_url)[0] != urldefrag(document.final_url)[0]:
                errors.append("evidence text or source differs")
            code = [block for block in walk(document.blocks[passage.block_start:passage.block_end])
                    if block.kind == "code"]
            expected = Counter((b.text, b.language, b.variant, b.source_sha256) for b in code)
            actual = Counter((b.text, b.language, b.variant, b.source_sha256)
                             for b in evidence.code_snippets)
            if actual != expected or any(urldefrag(b.source_url)[0] != urldefrag(document.final_url)[0]
                                         for b in evidence.code_snippets):
                errors.append("code text or provenance differs")
    return errors


def accept(*, selection, data_dir, database_url, run_dir, report):
    corpora = load_bundle_corpora(data_dir / "bundles", snapshot_ids=tuple(selection.values()))
    details = validate_corpora(selection, corpora)
    report.update(
        provenance=details, word_count_rule=WORD_COUNT_RULE, proposal_word_target=[3000, 4000],
        within_proposal_word_target=all(item["within_proposal_word_target"] for item in details),
        corpus_status="development; not an evaluation freeze", queries=[],
    )
    for case in query_cases(details):
        entry = {"id": case["id"], "query": case["query"].model_dump(mode="json"),
                 "scoring": case.get("scoring", BM25Config()).model_dump(mode="json"),
                 "expected_library": case["expected_library"], "expect_no_hits": case["no_hits"],
                 "results": {}, "rankings": {}, "errors": []}
        report["queries"].append(entry)
        for source in ("bundles", "database"):
            try:
                payload = run_cli(
                    case=case, source=source, selection=selection, data_dir=data_dir,
                    report_dir=run_dir / case["id"] / source, database_url=database_url,
                )
                entry["results"][source] = payload
                entry["rankings"][source] = [[hit["library"]["slug"], hit["score"]]
                                             for hit in payload["hits"]]
                entry["errors"].extend(f"{source}: {error}" for error in check_result(
                    payload, case=case, selection=selection, details=details, corpora=corpora,
                ))
            except Exception as error:
                entry["errors"].append(f"{source}: {type(error).__name__}; CLI check failed")
        entry["parity"] = (
            len(entry["results"]) == 2
            and entry["results"]["bundles"] == entry["results"]["database"]
        )
        entry["ok"] = entry["parity"] and not entry["errors"]
    report["ok"] = all(entry["ok"] for entry in report["queries"])


def main(argv=None):
    parser = argparse.ArgumentParser(description="Check six-library CLI parity without DB writes.")
    parser.add_argument("--selection", type=Path, required=True)
    parser.add_argument("--data-dir", type=Path, default=Path("data"))
    parser.add_argument("--database-url", default=os.environ.get("DATABASE_URL", DEFAULT_DATABASE_URL))
    parser.add_argument("--out", type=Path)
    args = parser.parse_args(argv)
    run_dir = args.data_dir.resolve() / "reports" / f"search-acceptance-{uuid4()}"
    path = args.out or run_dir / "report.json"
    report = {"ok": False, "checked_at": utc_now(), "report_path": str(path),
              "cli_report_directory": str(run_dir), "selection": {}}
    try:
        report["selection"] = read_selection(args.selection)
        accept(selection=report["selection"], data_dir=args.data_dir.resolve(),
               database_url=args.database_url, run_dir=run_dir, report=report)
    except Exception as error:
        report["error"] = f"{type(error).__name__}; selection or corpus validation failed"
    try:
        atomic_write(path, canonical(report) + b"\n")
    except Exception as error:
        report["ok"] = False
        report["error"] = f"{type(error).__name__}; could not write acceptance report"
    print(json.dumps(report, indent=2, ensure_ascii=False))
    return 0 if report["ok"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
