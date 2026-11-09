"""Process and HTTP helpers for the regression flows (see conftest.py)."""

from __future__ import annotations

import json
import os
import socket
import subprocess
import sys
import time
import urllib.error
import urllib.parse
import urllib.request
from dataclasses import dataclass
from pathlib import Path

from liblens.artifacts import put_artifact, save_capture
from liblens.models import (
    SOURCE_FILES,
    ArtifactUse,
    BrowserEvidence,
    CaptureManifest,
    CaptureRecord,
    identify,
    load_sources,
)

ROOT = Path(__file__).resolve().parents[2]
OFFLINE_CLI = Path(__file__).with_name("offline_cli.py")
FIXTURES = ROOT / "tests" / "fixtures"

# Saved DOM fixture page for each library inventory.
PAGES = {
    "airflow": "tasks", "scrapy": "tutorial", "pymupdf": "basics",
    "lancedb": "quickstart", "spacy": "entities", "marshmallow": "custom-fields",
}


@dataclass(frozen=True)
class Run:
    code: int
    report: dict
    stderr: str


@dataclass(frozen=True)
class Workspace:
    root: Path
    captures: dict[str, Path]
    rebuilds: dict[str, Run]

    @property
    def data(self) -> Path:
        return self.root / "data"

    @property
    def bundles(self) -> Path:
        return self.data / "bundles"

    @property
    def snapshot_ids(self) -> list[str]:
        return sorted(run.report["result"]["snapshot_id"] for run in self.rebuilds.values())

    def selection(self, *, bundles: Path | None = None, cache: Path | None = None) -> list[str]:
        return [
            "--data-dir", str(self.data), "--bundle-dir", str(bundles or self.bundles),
            "--embedding-cache", str(cache or self.root / "embeddings"),
            "--model-cache", str(self.root / "models"),
        ]


def liblens(*arguments: str, cwd: Path, timeout: float = 180) -> Run:
    """Run the CLI in a fresh process; reports go to stdout on success, stderr on failure."""
    completed = subprocess.run(
        [sys.executable, str(OFFLINE_CLI), *arguments], cwd=cwd,
        capture_output=True, text=True, timeout=timeout, check=False,
    )
    output = completed.stdout if completed.returncode == 0 else completed.stderr
    try:
        report = json.loads(output)
    except json.JSONDecodeError:
        report = {}
    return Run(completed.returncode, report, completed.stderr)


def store_capture(data: Path, slug: str) -> Path:
    """Save one saved-DOM page as the capture a live crawl would have produced."""
    spec = load_sources(ROOT / "sources" / SOURCE_FILES[slug])
    page = next(page for page in spec.pages if page.key == PAGES[slug])
    body = (FIXTURES / f"{slug}.html").read_bytes()
    # Fixtures are page excerpts; keep the inventory markers the excerpt contains.
    text = body.decode().casefold()
    markers = tuple(marker for marker in page.expected_markers if marker.casefold() in text)
    page = page.model_copy(update={"expected_markers": markers})
    spec = spec.model_copy(update={"pages": (page,)})
    ref = put_artifact(data, body)
    record = CaptureRecord(
        id="0" * 64, run_id="regression", page_key=page.key,
        requested_url=spec.page_url(page), final_url=spec.page_url(page),
        retrieved_at="2026-11-01T00:00:00+00:00", status=200,
        browser=BrowserEvidence(playwright_version="fixture", chromium_version="fixture"),
        artifacts=(
            ArtifactUse(artifact=ref, role="response", label="response", ordinal=0),
            ArtifactUse(artifact=ref, role="rendered", label="primary", ordinal=1),
        ),
    )
    record = record.model_copy(update={
        "id": identify("capture-v1", record.model_dump(mode="json", exclude={"id"})),
    })
    return save_capture(data, CaptureManifest(
        spec=spec, run_id="regression", started_at="2026-11-01T00:00:00+00:00",
        finished_at="2026-11-01T00:00:01+00:00", captures=(record,),
    ))


def free_port() -> int:
    with socket.socket() as probe:
        probe.bind(("127.0.0.1", 0))
        return probe.getsockname()[1]


@dataclass(frozen=True)
class Response:
    status: int
    headers: dict[str, str]
    body: bytes

    def json(self):
        return json.loads(self.body)


class Server:
    """A `liblens serve` process and a minimal HTTP client for it."""

    def __init__(self, workspace: Workspace, *selection: str):
        self.port = free_port()
        self.base = f"http://127.0.0.1:{self.port}"
        self.log = workspace.root / f"serve-{self.port}.log"
        with self.log.open("w") as log:
            self.process = subprocess.Popen(
                [sys.executable, str(OFFLINE_CLI), "serve", *selection, "--port", str(self.port)],
                cwd=workspace.root, stdout=log, stderr=subprocess.STDOUT,
                env={**os.environ, "PYTHONUNBUFFERED": "1"},
            )
        deadline = time.monotonic() + 60
        while time.monotonic() < deadline:
            if self.process.poll() is not None:
                raise RuntimeError(f"serve exited early:\n{self.log.read_text()}")
            try:
                if self.get("/api/health").status == 200:
                    return
            except OSError:
                time.sleep(0.2)
        self.stop()
        raise RuntimeError(f"serve did not become healthy:\n{self.log.read_text()}")

    def get(self, path: str, **params) -> Response:
        url = self.base + path
        if params:
            url += "?" + urllib.parse.urlencode(params)
        try:
            with urllib.request.urlopen(url, timeout=30) as response:
                return Response(response.status, dict(response.headers), response.read())
        except urllib.error.HTTPError as error:
            return Response(error.code, dict(error.headers), error.read())

    def stop(self) -> None:
        self.process.terminate()
        try:
            self.process.wait(timeout=10)
        except subprocess.TimeoutExpired:
            self.process.kill()
            self.process.wait()
