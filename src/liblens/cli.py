from __future__ import annotations

import argparse
import asyncio
import json
import os
import sys
from pathlib import Path
from time import perf_counter
from uuid import uuid4

from liblens.artifacts import atomic_write, load_bundle, load_capture
from liblens.ingestion import (
    DEFAULT_DATABASE_URL,
    crawl,
    export_snapshot,
    import_bundle,
    ingest,
    rebuild,
)
from liblens.models import SOURCE_FILES, canonical, load_sources, utc_now


def parser() -> argparse.ArgumentParser:
    root = argparse.ArgumentParser(prog="liblens", description="Capture and process selected library documentation with headless Chromium.")
    commands = root.add_subparsers(dest="command", required=True)
    for name in ("crawl", "rebuild", "import", "export", "verify", "ingest"):
        command = commands.add_parser(name)
        command.add_argument("--data-dir", type=Path, default=Path("data"))
        command.add_argument("--library", choices=tuple(SOURCE_FILES), help="Select a source, or assert the library of a frozen capture or snapshot.")
        if name in {"crawl", "ingest"}:
            command.add_argument("--sources", type=Path, help="Explicit source specification. Defaults to the selected library, or Airflow.")
        if name == "rebuild":
            command.add_argument("--capture", type=Path, required=True)
            command.add_argument("--out", type=Path, default=Path("data/bundles"))
        if name == "import":
            command.add_argument("--bundle", type=Path, required=True)
        if name in {"export", "verify"}:
            command.add_argument("--snapshot", required=True)
        if name == "export":
            command.add_argument("--out", type=Path, required=True)
        if name in {"import", "export", "verify", "ingest"}:
            command.add_argument("--database-url", default=os.environ.get("DATABASE_URL", DEFAULT_DATABASE_URL))
    return root


def selected_spec(args):
    if args.command in {"crawl", "ingest"}:
        args.sources = args.sources or Path("sources") / SOURCE_FILES[args.library or "airflow"]
        spec = load_sources(args.sources)
    elif args.command == "rebuild":
        spec = load_capture(args.capture, args.data_dir).spec
    elif args.command == "import":
        spec = load_bundle(args.bundle).manifest.capture.spec
    else:
        from liblens.storage import read_published
        spec = read_published(args.snapshot, database_url=args.database_url).manifest.capture.spec
    if args.library is not None and args.library != spec.library.slug:
        raise ValueError(f"Selected library {args.library!r} conflicts with source library {spec.library.slug!r}")
    return spec


def main() -> int:
    args = parser().parse_args()
    started = perf_counter()
    report = {"run_id": str(uuid4()), "operation": args.command, "started_at": utc_now()}
    exit_code = 0
    try:
        spec = selected_spec(args)
        report.update(library=spec.library.slug, scope="airflow-only" if spec.library.slug == "airflow" else "single-library", selected_pages=len(spec.pages))
        if args.command == "crawl":
            capture, path = asyncio.run(crawl(sources=args.sources, data_dir=args.data_dir))
            result = {"capture_path": str(path), "pages": len(capture.captures), "capture_run_id": capture.run_id}
        elif args.command == "rebuild":
            path = rebuild(capture=args.capture, data_dir=args.data_dir, out=args.out)
            result = {"snapshot_id": path.name, "bundle_path": str(path)}
        elif args.command == "import":
            result = import_bundle(bundle=args.bundle, data_dir=args.data_dir, database_url=args.database_url)
        elif args.command == "export":
            path = export_snapshot(snapshot_id=args.snapshot, database_url=args.database_url, data_dir=args.data_dir, out=args.out)
            result = {"snapshot_id": args.snapshot, "bundle_path": str(path)}
        elif args.command == "verify":
            from liblens.verify import verify_snapshot
            result = verify_snapshot(snapshot_id=args.snapshot, database_url=args.database_url, data_dir=args.data_dir)
            exit_code = 0 if result["ok"] else 1
        else:
            result = asyncio.run(ingest(sources=args.sources, data_dir=args.data_dir, database_url=args.database_url))
        report["result"] = result
        report["outcome"] = "succeeded" if exit_code == 0 else "failed"
    except Exception as error:
        report["outcome"] = "failed"
        detail = str(error)
        if hasattr(args, "database_url"):
            detail = detail.replace(args.database_url, "<database-url>")
        report["error"] = f"{type(error).__name__}: {detail}"
        exit_code = 1
    report["finished_at"] = utc_now()
    report["duration_seconds"] = perf_counter() - started
    path = args.data_dir / "reports" / f"{report['run_id']}.json"
    report["report_path"] = str(path)
    atomic_write(path, canonical(report) + b"\n")
    print(json.dumps(report, indent=2, ensure_ascii=False), file=sys.stdout if exit_code == 0 else sys.stderr)
    return exit_code


if __name__ == "__main__":
    raise SystemExit(main())
