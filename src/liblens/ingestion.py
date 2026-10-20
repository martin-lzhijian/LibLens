from __future__ import annotations

from importlib.metadata import version
from pathlib import Path
from time import perf_counter
from uuid import uuid4

from liblens.artifacts import (
    IntegrityError,
    atomic_write,
    file_digests,
    install_bundle,
    load_capture,
    read_artifact,
    validate_corpus,
    write_bundle,
)
from liblens.models import (
    CaptureManifest,
    Corpus,
    Document,
    PageSpec,
    SnapshotManifest,
    canonical,
    jsonl,
    load_sources,
    utc_now,
)

DEFAULT_DATABASE_URL = "postgresql+psycopg://liblens:liblens-local@127.0.0.1:55432/liblens"


def validate_document_content(document: Document, page: PageSpec) -> None:
    blocks = []

    def collect(items):
        for block in items:
            blocks.append(block)
            collect(block.children)

    collect(document.blocks)
    content = '\n'.join(block.text for block in blocks).casefold()
    if not all(marker.casefold() in content for marker in page.expected_markers):
        raise IntegrityError(f"Missing content marker in {page.key}")
    if page.expect_code and not any(block.kind == 'code' and block.text.strip() for block in blocks):
        raise IntegrityError(f"Missing code examples in {page.key}")

def compile_capture(capture: CaptureManifest, data_dir: Path) -> Corpus:
    from liblens.extract import extract_document
    from liblens.passages import make_passages

    capture = CaptureManifest.model_validate(capture.model_dump(mode="json"))
    transform = capture.spec.transform
    if transform.parser_version != version("beautifulsoup4"):
        raise IntegrityError("Replay requires the recorded Beautiful Soup version")
    captures = {c.page_key: c for c in capture.captures}
    documents = []
    passages = []
    for page in sorted(capture.spec.pages, key=lambda p: p.key):
        record = captures[page.key]
        rendered = {
            use.label: read_artifact(data_dir, use.artifact)
            for use in record.artifacts if use.role in {"rendered", "variant"}
        }
        document = extract_document(page, record, rendered, capture.spec.profile, transform, library_slug=capture.spec.library.slug)
        validate_document_content(document, page)
        documents.append(document)
        passages.extend(make_passages(document, transform))
    passages.sort(key=lambda p: (p.document_id, p.ordinal))
    files = {
        "libraries.jsonl": jsonl([capture.spec.library]),
        "documents.jsonl": jsonl(documents),
        "passages.jsonl": jsonl(passages),
    }
    manifest = SnapshotManifest(scope="airflow-only" if capture.spec.library.slug == "airflow" else "single-library", capture=capture, transform=transform, files=file_digests(files))
    corpus = Corpus(manifest=manifest, documents=tuple(documents), passages=tuple(passages))
    validate_corpus(corpus)
    return corpus


def rebuild(*, capture: Path, data_dir: Path, out: Path) -> Path:
    frozen = load_capture(capture, data_dir)
    corpus = compile_capture(frozen, data_dir)
    return write_bundle(corpus, data_dir, out)


def import_bundle(*, bundle: Path, data_dir: Path, database_url: str) -> dict:
    from liblens.storage import publish

    corpus, _ = install_bundle(bundle, data_dir)
    rebuilt = compile_capture(corpus.manifest.capture, data_dir)
    if rebuilt != corpus:
        raise IntegrityError("Bundle records differ from reconstruction of saved sources")
    return publish(corpus, database_url=database_url, data_dir=data_dir)


def export_snapshot(*, snapshot_id: str, database_url: str, data_dir: Path, out: Path) -> Path:
    from liblens.storage import read_published

    corpus = read_published(snapshot_id, database_url=database_url)
    return write_bundle(corpus, data_dir, out)


async def crawl(*, sources: Path, data_dir: Path) -> tuple[CaptureManifest, Path]:
    from liblens.crawl import capture_sources

    return await capture_sources(load_sources(sources), data_dir=data_dir)


async def ingest(*, sources: Path, data_dir: Path, database_url: str) -> dict:
    from liblens.crawl import CaptureError
    from liblens.storage import record_capture_failure
    from liblens.verify import verify_snapshot

    spec = load_sources(sources)
    run_id = str(uuid4())
    report = {"run_id": run_id, "operation": "ingest", "library": spec.library.slug, "selected_pages": len(spec.pages), "scope": "airflow-only" if spec.library.slug == "airflow" else "single-library", "started_at": utc_now(), "outcome": "running", "timings_seconds": {}}
    started = perf_counter()
    try:
        phase = perf_counter()
        try:
            capture, capture_path = await crawl(sources=sources, data_dir=data_dir)
        except CaptureError as error:
            record_capture_failure(error.run_id, error.started_at, error.failures, database_url=database_url, library_slug=spec.library.slug, package_name=spec.library.package_name)
            raise
        report["timings_seconds"]["capture"] = perf_counter() - phase
        report["capture_path"] = str(capture_path)
        phase = perf_counter()
        corpus = compile_capture(capture, data_dir)
        bundle = write_bundle(corpus, data_dir, data_dir / "bundles")
        report["timings_seconds"]["processing_and_bundle"] = perf_counter() - phase
        phase = perf_counter()
        publication = import_bundle(bundle=bundle, data_dir=data_dir, database_url=database_url)
        report["publication"] = publication
        report["snapshot_id"] = corpus.snapshot_id
        report["timings_seconds"]["import"] = perf_counter() - phase
        phase = perf_counter()
        verification = verify_snapshot(snapshot_id=corpus.snapshot_id, database_url=database_url, data_dir=data_dir)
        report["verification"] = verification
        report["timings_seconds"]["verification"] = perf_counter() - phase
        if not verification["ok"]:
            raise IntegrityError("Published snapshot failed verification")
        report["outcome"] = "succeeded"
        return report
    except Exception as error:
        report["outcome"] = "failed"
        report["error"] = f"{type(error).__name__}: {error}"
        raise
    finally:
        report["finished_at"] = utc_now()
        report["timings_seconds"]["total"] = perf_counter() - started
        report_path = data_dir / "reports" / f"{run_id}.json"
        report["report_path"] = str(report_path)
        atomic_write(report_path, canonical(report) + b"\n")
