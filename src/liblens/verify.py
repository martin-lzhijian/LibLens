from __future__ import annotations

from pathlib import Path
from time import perf_counter
from uuid import uuid4

from bs4 import BeautifulSoup

from liblens.artifacts import (
    IntegrityError,
    artifact_refs,
    atomic_write,
    read_artifact,
    record_files,
    validate_corpus,
)
from liblens.models import canonical, utc_now


def _saved_code(body: bytes, transform_version: str) -> set[str]:
    soup = BeautifulSoup(body.decode("utf-8"), "html.parser")
    texts = []
    for pre in soup.select("pre"):
        if transform_version == "docs-v1" and pre.select_one(".cm-content .cm-line"):
            continue
        texts.append(pre.get_text())
    if transform_version == "docs-v1":
        for editor in soup.select(".cm-content"):
            lines = editor.select(".cm-line")
            if lines:
                texts.append("\n".join("".join(line.strings) for line in lines))
        for content in soup.select('[data-component-part="code-group-tab-content"]'):
            if content.find("pre") is None and content.select_one(".cm-content") is None:
                texts.append("".join(content.strings))
    return {text.replace("\r\n", "\n").replace("\r", "\n") for text in texts}


def verify_snapshot(*, snapshot_id: str, database_url: str, data_dir: Path) -> dict:
    from liblens.ingestion import compile_capture, validate_document_content
    from liblens.storage import db_counts, read_published

    started = perf_counter()
    report = {"run_id": str(uuid4()), "snapshot_id": snapshot_id, "operation": "verify", "started_at": utc_now(), "ok": False, "checks": [], "failures": []}
    try:
        corpus = read_published(snapshot_id, database_url=database_url)
        if corpus.snapshot_id != snapshot_id:
            raise IntegrityError("Stored manifest identity mismatch")
        validate_corpus(corpus)
        report["library"] = corpus.manifest.capture.spec.library.slug
        report["scope"] = corpus.manifest.scope
        refs = artifact_refs(corpus.manifest.capture)
        for ref in refs:
            read_artifact(data_dir, ref)
        report["checks"].append("All artifact sizes and SHA-256 hashes match")
        rebuilt = compile_capture(corpus.manifest.capture, data_dir)
        if rebuilt != corpus or record_files(rebuilt) != record_files(corpus):
            raise IntegrityError("Database records differ from offline source reconstruction")
        report["checks"].append("Database records equal deterministic source reconstruction")
        captures = {c.page_key: c for c in corpus.manifest.capture.captures}
        page_specs = {p.key: p for p in corpus.manifest.capture.spec.pages}
        examples = []
        for document in corpus.documents:
            spec = page_specs[document.page_key]
            validate_document_content(document, spec)
            def code_blocks(blocks):
                for block in blocks:
                    if block.kind == "code":
                        yield block
                    yield from code_blocks(block.children)
            blocks = list(code_blocks(document.blocks))
            if spec.expect_code and not blocks:
                raise IntegrityError(f"Missing code examples in {document.page_key}")
            if not blocks:
                continue
            sources = {}
            for block in blocks:
                if block.source_sha256 not in sources:
                    source_ref = next(
                        a.artifact for a in captures[document.page_key].artifacts
                        if a.role in {"rendered", "variant"}
                        and a.artifact.sha256 == block.source_sha256
                    )
                    sources[block.source_sha256] = _saved_code(
                        read_artifact(data_dir, source_ref), corpus.manifest.transform.version
                    )
                if block.text not in sources[block.source_sha256]:
                    raise IntegrityError(f"Code differs from saved source in {document.page_key}")
            block = blocks[0]
            examples.append({"page": document.page_key, "document_id": document.id, "artifact_sha256": block.source_sha256, "code": block.text})
        if not examples:
            raise IntegrityError("No stored code example verified")
        report["checks"].append("Code examples match saved rendered HTML exactly")
        report["code_examples"] = examples
        report["database_counts"] = db_counts(snapshot_id, database_url=database_url)
        expected = len(corpus.manifest.capture.spec.pages)
        report["counts"] = {"expected": expected, "fetched": len(corpus.manifest.capture.captures), "extracted": len(corpus.documents), "stored": len(corpus.documents), "failed": expected - len(corpus.manifest.capture.captures), "fetch_failures": len(corpus.manifest.capture.failures), "passages": len(corpus.passages), "artifacts": len(refs), "artifact_bytes": sum(ref.size for ref in refs)}
        report["hashes"] = {file.name: file.sha256 for file in corpus.manifest.files}
        report["ok"] = True
    except Exception as error:
        report["failures"].append(f"{type(error).__name__}: {error}")
    report["duration_seconds"] = perf_counter() - started
    report["finished_at"] = utc_now()
    report_path = data_dir / "reports" / f"{report['run_id']}.json"
    report["report_path"] = str(report_path)
    atomic_write(report_path, canonical(report) + b"\n")
    return report
