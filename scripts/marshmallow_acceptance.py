from __future__ import annotations

import argparse
import json
import socket
from collections import Counter
from pathlib import Path
from unittest.mock import patch
from uuid import uuid4

from bs4 import BeautifulSoup

from liblens.artifacts import (
    atomic_write,
    load_bundle,
    load_capture,
    read_artifact,
    record_files,
)
from liblens.ingestion import rebuild, validate_document_content
from liblens.models import canonical, digest, utc_now


def walk(blocks):
    for block in blocks:
        yield block
        yield from walk(block.children)


def no_network(*args, **kwargs):
    raise AssertionError("Offline acceptance attempted network access")


def verify(*, capture: Path, bundle: Path, data_dir: Path, out: Path) -> dict:
    with (
        patch.object(socket, "socket", no_network),
        patch.object(socket, "create_connection", no_network),
        patch.object(socket, "getaddrinfo", no_network),
    ):
        corpus = load_bundle(bundle)
        frozen = load_capture(capture, data_dir)
        if frozen != corpus.manifest.capture or frozen.spec.library.slug != "marshmallow":
            raise ValueError("Expected matching Marshmallow capture and bundle")
        if len(frozen.captures) != 6:
            raise ValueError("Expected six captured pages")
        replays = [
            rebuild(capture=capture, data_dir=data_dir, out=out / label)
            for label in ("replay-a", "replay-b")
        ]
        expected_files = record_files(corpus)
        for replay in replays:
            replayed = load_bundle(replay)
            if replay.name != corpus.snapshot_id or replayed != corpus:
                raise ValueError("Offline replay changed the snapshot")
            if record_files(replayed) != expected_files:
                raise ValueError("Offline replay changed normalized records")
        pages = {page.key: page for page in frozen.spec.pages}
        captures = {record.page_key: record for record in frozen.captures}
        counts = []
        for document in corpus.documents:
            page = pages[document.page_key]
            record = captures[document.page_key]
            validate_document_content(document, page)
            if record.status != 200 or record.redirects:
                raise ValueError(f"Unexpected response or redirect for {page.key}")
            source = next(use for use in record.artifacts if use.role == "rendered")
            body = read_artifact(data_dir, source.artifact)
            soup = BeautifulSoup(body, "html.parser")
            articles = soup.select(frozen.spec.profile.article_selector)
            if len(articles) != 1:
                raise ValueError(f"Ambiguous article in {page.key}")
            article = articles[0]
            for selector in frozen.spec.profile.remove_selectors:
                for node in article.select(selector):
                    node.decompose()
            saved_code = Counter(
                node.get_text().replace("\r\n", "\n").replace("\r", "\n")
                for node in article.select("pre") if node.get_text()
            )
            blocks = list(walk(document.blocks))
            code = [block for block in blocks if block.kind == "code"]
            if Counter(block.text for block in code) != saved_code:
                raise ValueError(f"Code differs from saved article in {page.key}")
            if page.key == "custom-fields":
                fixture = Path(__file__).resolve().parents[1] / "tests/fixtures/marshmallow.html"
                fixture_code = Counter(
                    node.get_text()
                    for node in BeautifulSoup(fixture.read_bytes(), "html.parser").select("article pre")
                )
                if not fixture_code or fixture_code - saved_code:
                    raise ValueError("Fixture code does not match captured official examples")
            if any(block.source_sha256 != source.artifact.sha256 for block in blocks):
                raise ValueError(f"Unrelated source reference in {page.key}")
            counts.append({
                "page": page.key,
                "source_url": record.final_url,
                "status": record.status,
                "redirects": list(record.redirects),
                "words": sum(len(block.text.split()) for block in blocks),
                "non_code_words": sum(
                    len(block.text.split()) for block in blocks if block.kind != "code"
                ),
                "code_words": sum(len(block.text.split()) for block in code),
                "code_blocks": len(code),
                "diagnostics": list(record.diagnostics),
            })
        words = sum(page["words"] for page in counts)
        return {
            "ok": True,
            "checked_at": utc_now(),
            "library": "marshmallow",
            "snapshot_id": corpus.snapshot_id,
            "capture_path": str(capture),
            "bundle_path": str(bundle),
            "replay_paths": [str(path) for path in replays],
            "checks": [
                "All six captured pages returned HTTP 200 without redirects",
                "Two socket-denied rebuilds match the snapshot and exact normalized records",
                "All extracted code blocks match saved article code, including multiplicity",
                "Every extracted block references its saved rendered source",
                "Offline fixture code matches examples in the captured official page",
                "All inventory markers and required code are present",
            ],
            "network_denied": ["socket.socket", "socket.create_connection", "socket.getaddrinfo"],
            "record_sha256": {name: digest(body) for name, body in expected_files.items()},
            "capture_failures": [failure.model_dump(mode="json") for failure in frozen.failures],
            "documents": len(corpus.documents),
            "passages": len(corpus.passages),
            "code_blocks": sum(page["code_blocks"] for page in counts),
            "word_count_rule": (
                "Sum len(block.text.split()) for every document block recursively, exactly once. "
                "Includes headings and code. Excludes metadata, passage overlap, heading_path, "
                "and table rows duplicated by child blocks. Non-code words use the same rule "
                "but omit blocks whose kind is code."
            ),
            "words": words,
            "non_code_words": sum(page["non_code_words"] for page in counts),
            "code_words": sum(page["code_words"] for page in counts),
            "proposal_word_target": [3000, 4000],
            "within_proposal_word_target": 3000 <= words <= 4000,
            "corpus_status": "developmental; not an evaluation freeze",
            "pages": counts,
        }


def main() -> int:
    parser = argparse.ArgumentParser(description="Verify local Marshmallow capture without a database.")
    parser.add_argument("--capture", type=Path, required=True)
    parser.add_argument("--bundle", type=Path, required=True)
    parser.add_argument("--data-dir", type=Path, default=Path("data"))
    args = parser.parse_args()
    run_id = str(uuid4())
    out = args.data_dir / "acceptance" / f"marshmallow-{run_id}"
    try:
        report = verify(capture=args.capture, bundle=args.bundle, data_dir=args.data_dir, out=out)
    except Exception as error:
        report = {"ok": False, "error": f"{type(error).__name__}: {error}"}
    report["run_id"] = run_id
    path = args.data_dir / "reports" / f"marshmallow-acceptance-{run_id}.json"
    report["report_path"] = str(path)
    atomic_write(path, canonical(report) + b"\n")
    print(json.dumps(report, indent=2))
    return 0 if report["ok"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
