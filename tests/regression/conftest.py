"""Shared end-to-end workspace for regression flows.

Unlike the unit tests, nothing here calls retrieval code in-process. Every step runs
the real `liblens` CLI as a separate process (`rebuild`, `search`,
`prepare-embeddings`, `serve`) and the API is exercised over real HTTP. The only
stand-ins are the two boundaries that need the outside world:

* crawl output: each library's saved DOM fixture is stored as a capture, exactly as a
  live crawl would leave it, because crawling needs network and Chromium;
* model weights: `offline_cli.py` swaps in a deterministic hashing encoder.

The workspace is built once per session and shared read-only by the tests.
"""

import shutil
from pathlib import Path

import pytest
from harness import PAGES, Run, Server, Workspace, liblens, store_capture


@pytest.fixture(scope="session")
def workspace(tmp_path_factory) -> Workspace:
    """WP1: captures for all six libraries rebuilt into bundles by `liblens rebuild`."""
    root = tmp_path_factory.mktemp("regression")
    data = root / "data"
    captures = {slug: store_capture(data, slug) for slug in PAGES}
    rebuilds = {
        slug: liblens("rebuild", "--library", slug, "--capture", str(path),
                      "--data-dir", str(data), "--out", str(data / "bundles"), cwd=root)
        for slug, path in captures.items()
    }
    return Workspace(root, captures, rebuilds)


@pytest.fixture(scope="session")
def prepared(workspace) -> Run:
    """WP3: passage vectors for every rebuilt snapshot, via `liblens prepare-embeddings`."""
    snapshots = [item for snapshot in workspace.snapshot_ids for item in ("--snapshot", snapshot)]
    return liblens("prepare-embeddings", *workspace.selection(), *snapshots, cwd=workspace.root)


@pytest.fixture(scope="session")
def server(workspace, prepared):
    """WP4: one live server over the rebuilt bundles and prepared vectors."""
    assert prepared.code == 0, prepared.stderr
    live = Server(workspace, *workspace.selection())
    yield live
    live.stop()


@pytest.fixture(scope="session")
def cold_server(workspace, tmp_path_factory):
    """The same bundles served with an embedding cache that was never prepared."""
    cache = tmp_path_factory.mktemp("cold") / "embeddings"
    live = Server(workspace, *workspace.selection(cache=cache))
    yield live, cache
    live.stop()


@pytest.fixture
def bundle_copy(workspace, tmp_path) -> Path:
    target = tmp_path / "bundles"
    shutil.copytree(workspace.bundles, target)
    return target
