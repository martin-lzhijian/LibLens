from __future__ import annotations

import argparse
import asyncio
import json
import os
import re
import sys
from collections.abc import Callable
from pathlib import Path
from time import perf_counter
from urllib.parse import unquote, urlsplit
from uuid import uuid4

from pydantic import ValidationError

from liblens.artifacts import atomic_write, load_bundle, load_capture
from liblens.errors import UserFacingError
from liblens.ingestion import (
    DEFAULT_DATABASE_URL,
    crawl,
    export_snapshot,
    import_bundle,
    ingest,
    rebuild,
)
from liblens.models import SOURCE_FILES, canonical, load_sources, utc_now
from liblens.search import CATEGORIES, BM25Config, RRFConfig, SearchQuery
from liblens.service import CorpusSelection, RetrievalService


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
    search = commands.add_parser("search", help="Rank libraries with passage evidence.")
    search.add_argument("--mode", choices=("bm25", "semantic", "hybrid"), default="bm25")
    search.add_argument("--rrf-k", type=int, default=60)
    search.add_argument("--query", required=True)
    search.add_argument("--category", choices=CATEGORIES)
    search.add_argument("--top-k", type=int, default=10)
    search.add_argument("--evidence-k", type=int, default=3)
    search.add_argument("--k1", type=float, default=1.2)
    search.add_argument("--b", type=float, default=0.75)
    prepare = commands.add_parser("prepare-embeddings", help="Prepare cached passage vectors using local pinned BGE weights.")
    serve = commands.add_parser("serve", help="Serve the search API over one snapshot selection.")
    serve.add_argument("--host", default="127.0.0.1")
    serve.add_argument("--port", type=int, default=8000)
    for command in (search, prepare, serve):
        command.add_argument("--source", choices=("bundles", "database"), default="bundles")
        command.add_argument("--data-dir", type=Path, default=Path("data"))
        command.add_argument("--bundle-dir", type=Path)
        command.add_argument("--snapshot", action="append", required=command is prepare,
                             help="Exact snapshot digest. Repeat for each library.")
        command.add_argument("--database-url", default=os.environ.get("DATABASE_URL", DEFAULT_DATABASE_URL))
        command.add_argument("--model-cache", type=Path, default=Path("data/models"))
        command.add_argument("--embedding-cache", type=Path, default=Path("data/embeddings"))
    return root


def search_inputs(args, command_parser: argparse.ArgumentParser) -> tuple[SearchQuery, BM25Config]:
    try:
        query = SearchQuery(text=args.query, category=args.category, top_k=args.top_k, evidence_k=args.evidence_k)
        scoring = BM25Config(k1=args.k1, b=args.b)
    except ValidationError as error:
        detail = "; ".join(
            f"--{item['loc'][0].replace('_', '-')}: {item['msg']}" for item in error.errors()
        )
        command_parser.error(detail)
    try:
        RRFConfig(k=args.rrf_k)
    except ValidationError:
        command_parser.error("--rrf-k must be a nonnegative integer")
    validate_selection(args, command_parser)
    return query, scoring


def validate_selection(args, command_parser):
    if args.snapshot is not None:
        if any(re.fullmatch(r"[0-9a-f]{64}", value) is None for value in args.snapshot):
            command_parser.error("--snapshot must be a lowercase SHA256 digest")
        if len(set(args.snapshot)) != len(args.snapshot):
            command_parser.error("--snapshot must not contain duplicate IDs")
    if args.source == "database" and args.bundle_dir is not None:
        command_parser.error("--bundle-dir requires --source bundles")


def search_error(error: Exception, args) -> str:
    # Driver errors can embed credentials or hosts, so database failures get a fixed
    # message. UserFacingError text is locally composed and stays actionable; it is
    # returned verbatim because redacting the URL's username (e.g. "liblens") would
    # also mangle the command names in its instructions.
    if isinstance(error, UserFacingError):
        return f"{type(error).__name__}: {error}"
    if args.source == "database":
        return (
            f"Database {args.command} failed. "
            "Check the connection, published snapshots, and corpus integrity."
        )
    detail = f"{type(error).__name__}: {error}"
    secrets = {args.database_url, unquote(args.database_url)}
    try:
        url = urlsplit(args.database_url)
        for value in (url.username, url.password):
            if value:
                secrets.update((value, unquote(value)))
    except ValueError:
        pass
    for secret in sorted(secrets, key=len, reverse=True):
        if secret:
            detail = detail.replace(secret, "<redacted>")
    return detail


def corpus_selection(args) -> CorpusSelection:
    return CorpusSelection(
        source=args.source, bundle_dir=args.bundle_dir or args.data_dir / "bundles",
        database_url=args.database_url,
        snapshot_ids=tuple(args.snapshot) if args.snapshot is not None else None,
    )


def run_prepare(args) -> int:
    def operation(report: dict) -> None:
        from liblens import embeddings
        from liblens.embedding_cache import prepare_embeddings

        prepared = prepare_embeddings(
            corpus_selection(args).load(), cache_dir=args.embedding_cache,
            encoder=embeddings.BGEEncoder(model_cache_dir=args.model_cache),
        )
        report["result"] = {
            "snapshot_ids": [manifest.snapshot_id for manifest in prepared.manifests],
            "embedding_config": prepared.config.model_dump(mode="json"),
            "manifests": [manifest.model_dump(mode="json") for manifest in prepared.manifests],
            "embedding_cache": str(args.embedding_cache),
        }

    return run_reported(args, operation)


def run_search(args, query: SearchQuery, scoring: BM25Config) -> int:
    def operation(report: dict) -> None:
        service = RetrievalService.from_selection(
            corpus_selection(args), embedding_cache=args.embedding_cache,
            model_cache=args.model_cache,
        )
        # The CLI keeps accepting every scoring flag; only those of the mode are applied.
        response = service.search(
            query, mode=args.mode,
            bm25=scoring if args.mode != "semantic" else None,
            rrf=RRFConfig(k=args.rrf_k) if args.mode == "hybrid" else None,
        )
        if args.mode != "bm25":
            report["embedding_config"] = service.embedding_config.model_dump(mode="json")
        report["result"] = response.model_dump(mode="json")

    return run_reported(args, operation, mode=args.mode)


def run_serve(args) -> int:
    """Load the selection and vectors before binding, so startup failures stay sanitized."""
    try:
        service = RetrievalService.from_selection(
            corpus_selection(args), embedding_cache=args.embedding_cache,
            model_cache=args.model_cache,
        )
        semantic = service.semantic_status()
    except Exception as error:
        report = {"operation": args.command, "source": args.source, "outcome": "failed",
                  "error": search_error(error, args)}
        print(json.dumps(report, indent=2, ensure_ascii=False), file=sys.stderr)
        return 1
    print(json.dumps({
        "operation": args.command, "source": args.source,
        "url": f"http://{args.host}:{args.port}",
        "snapshot_ids": list(service.snapshot_ids),
        "libraries": [item.library.slug for item in service.libraries],
        "semantic": semantic.model_dump(mode="json"),
    }, indent=2, ensure_ascii=False), file=sys.stderr)
    import uvicorn

    from liblens.api import create_app

    uvicorn.run(create_app(service), host=args.host, port=args.port)
    return 0


def run_reported(args, operation: Callable[[dict], None], **context) -> int:
    """Run a multi-library operation and always write and print its JSON report."""
    started = perf_counter()
    report = {
        "run_id": str(uuid4()), "operation": args.command, "scope": "multi-library",
        "source": args.source, "started_at": utc_now(), **context,
    }
    exit_code = 0
    try:
        operation(report)
        report["outcome"] = "succeeded"
    except Exception as error:
        report["outcome"] = "failed"
        report["error"] = search_error(error, args)
        exit_code = 1
    report["finished_at"] = utc_now()
    report["duration_seconds"] = perf_counter() - started
    path = args.data_dir / "reports" / f"{report['run_id']}.json"
    report["report_path"] = str(path)
    try:
        atomic_write(path, canonical(report) + b"\n")
    except Exception as error:
        report["outcome"] = "failed"
        report["error"] = search_error(error, args)
        report["report_saved"] = False
        exit_code = 1
    print(json.dumps(report, indent=2, ensure_ascii=False), file=sys.stdout if exit_code == 0 else sys.stderr)
    return exit_code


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
    command_parser = parser()
    args = command_parser.parse_args()
    if args.command == "prepare-embeddings":
        validate_selection(args, command_parser)
        return run_prepare(args)
    if args.command == "serve":
        validate_selection(args, command_parser)
        if not 0 <= args.port <= 65535:
            command_parser.error("--port must be between 0 and 65535")
        return run_serve(args)
    if args.command == "search":
        query, scoring = search_inputs(args, command_parser)
        return run_search(args, query, scoring)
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
