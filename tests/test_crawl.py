from __future__ import annotations

import json
import threading
import time
from collections import Counter
from datetime import UTC, datetime, timedelta
from email.utils import format_datetime
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from urllib.parse import urlsplit

import pytest
from playwright.async_api import Browser, BrowserContext

from liblens.artifacts import load_capture, read_artifact
from liblens.crawl import CaptureError, _retry_after, capture_sources
from liblens.models import Interaction, PageSpec, SourceSpec, identify, load_sources

pytestmark = pytest.mark.browser


class Site:
    def __init__(self):
        self.routes = {}
        self.requests = []
        site = self

        class Handler(BaseHTTPRequestHandler):
            def log_message(self, *_args):
                pass

            def do_POST(self):
                self.do_GET()

            def do_GET(self):
                site.requests.append((self.path, time.monotonic()))
                value = site.routes.get(urlsplit(self.path).path, (404, {}, b"not found"))
                if callable(value):
                    value = value()
                status, headers, body = value
                self.send_response(status)
                for name, content in headers.items():
                    self.send_header(name, content)
                self.send_header("Content-Length", str(len(body)))
                self.end_headers()
                try:
                    self.wfile.write(body)
                except (BrokenPipeError, ConnectionResetError):
                    pass

        self.server = ThreadingHTTPServer(("127.0.0.1", 0), Handler)
        self.thread = threading.Thread(target=self.server.serve_forever, daemon=True)
        self.thread.start()
        self.origin = f"http://127.0.0.1:{self.server.server_port}"
        self.routes["/robots.txt"] = (
            200,
            {"Content-Type": "text/plain"},
            b"User-agent: *\nAllow: /\n",
        )

    @property
    def counts(self):
        return Counter(path for path, _ in self.requests)

    def page(self, body="", *, path="/docs/page", markers="Ready"):
        html = f"<!doctype html><html><body><main><h1>{markers}</h1><pre>print(1)</pre>{body}</main></body></html>"
        self.routes[path] = (200, {"Content-Type": "text/html; charset=utf-8"}, html.encode())
        return self.routes[path][2]

    def close(self):
        self.server.shutdown()
        self.server.server_close()
        self.thread.join()


@pytest.fixture
def sites():
    allowed, forbidden = Site(), Site()
    try:
        yield allowed, forbidden
    finally:
        allowed.close()
        forbidden.close()


def spec_for(site: Site, *, path="page", attempts=1, interactions=(), interval=0, redirects=()):
    base = load_sources(Path(__file__).parents[1] / "sources" / "libraries.toml")
    values = base.model_dump(mode="json")
    values["library"]["official_url"] = site.origin + "/docs/"
    values["profile"].update(
        article_selector="main",
        resource_origins=[site.origin],
        resource_path_prefixes=["/assets/"],
        readiness_timeout_ms=600,
    )
    values["capture"].update(
        max_attempts=attempts,
        navigation_timeout_ms=2000,
        request_interval_seconds=interval,
        max_retry_after_seconds=0.15,
    )
    values["pages"] = [
        PageSpec(
            key="page",
            path=path,
            purpose="Local browser policy test",
            expected_markers=("Ready",),
            expect_code=True,
            interactions=interactions,
            allowed_redirect_urls=redirects,
        ).model_dump(mode="json")
    ]
    return SourceSpec.model_validate(values)


async def assert_failure(spec, tmp_path, match=None):
    with pytest.raises(CaptureError, match=match) as caught:
        await capture_sources(spec, data_dir=tmp_path)
    error = caught.value
    assert error.run_id and error.started_at and error.failures
    report = json.loads((tmp_path / "reports" / f"{error.run_id}.json").read_bytes())
    assert report["failures"] == [failure.model_dump(mode="json") for failure in error.failures]
    assert not list((tmp_path / "captures").glob("*/capture.json"))
    return error


async def test_capture_original_rendered_variant_and_cleanup(sites, tmp_path, monkeypatch):
    site, forbidden = sites
    original = site.page("""<p id="ready">Loading</p><button id="tab" onclick="document.querySelector('#variant').hidden=false">Tab</button>
        <div id="variant" hidden><pre>variant code</pre></div>
        <script>document.querySelector('#ready').textContent='Rendered content';</script>""")
    interactions = (
        Interaction(
            label="example",
            control_selector="#tab",
            ready_selector="#variant",
            region_selector="#variant",
            expected_markers=("variant code",),
        ),
    )
    closed = []
    browser_close = Browser.close
    context_close = BrowserContext.close

    async def close_browser(self, *args, **kwargs):
        await browser_close(self, *args, **kwargs)
        closed.append(("browser", self.is_connected()))

    async def close_context(self, *args, **kwargs):
        await context_close(self, *args, **kwargs)
        closed.append(("context", len(self.pages)))

    monkeypatch.setattr(Browser, "close", close_browser)
    monkeypatch.setattr(BrowserContext, "close", close_context)
    manifest, path = await capture_sources(
        spec_for(site, interactions=interactions), data_dir=tmp_path
    )
    assert load_capture(path, tmp_path) == manifest
    capture = manifest.captures[0]
    artifacts = {use.label: read_artifact(tmp_path, use.artifact) for use in capture.artifacts}
    assert artifacts["response"] == original
    assert b'<p id="ready">Rendered content</p>' in artifacts["primary"]
    assert b'<div id="variant" hidden="">' in artifacts["primary"]
    assert b'<div id="variant"><pre>variant code</pre></div>' in artifacts["example"]
    assert b'<main>' in artifacts["example"]
    assert capture.id == identify("capture-v1", capture.model_dump(mode="json", exclude={"id"}))
    assert capture.browser.response_representation == "chromium-decoded-body"
    assert capture.browser.chromium_version and capture.browser.playwright_version
    assert {use.role for use in manifest.evidence} == {"robots"}
    assert ("browser", False) in closed
    assert all(count == 0 for kind, count in closed if kind == "context")
    assert not forbidden.requests


@pytest.mark.parametrize("status", [302, 307, 308])
@pytest.mark.parametrize("kind", ["navigation", "resource", "fetch", "client", "popup", "iframe"])
async def test_forbidden_redirect_never_reaches_server(sites, tmp_path, kind, status):
    site, forbidden = sites
    redirect = "/docs/page" if kind == "navigation" else "/assets/redirect"
    site.routes[redirect] = (status, {"Location": forbidden.origin + "/forbidden"}, b"")
    url = site.origin + redirect
    if kind == "resource":
        site.page(f'<script src="{url}"></script>')
    elif kind == "fetch":
        site.page(
            f'<script>fetch({json.dumps(url)}).catch(() => {{}}).finally(() => document.querySelector("h1").textContent="Ready")</script>',
            markers="Loading",
        )
    elif kind == "client":
        site.page(f"<script>window.location.href={json.dumps(url)}</script>")
    elif kind == "popup":
        site.page(f'<script>window.open({json.dumps(url)}, "_blank")</script>')
    elif kind == "iframe":
        site.page(f'<iframe src="{url}"></iframe>')
    spec = spec_for(site)
    if kind in {"resource", "fetch"}:
        manifest, _ = await capture_sources(spec, data_dir=tmp_path)
        assert any("Blocked" in value for value in manifest.captures[0].diagnostics)
    else:
        await assert_failure(spec, tmp_path)
    assert forbidden.requests == []
    if kind in {"client", "popup", "iframe"}:
        assert site.counts["/assets/redirect"] == 0


async def test_allowed_redirect_then_forbidden_second_hop(sites, tmp_path):
    site, forbidden = sites
    site.routes["/docs/page"] = (302, {"Location": "/docs/approved"}, b"")
    site.routes["/docs/approved"] = (307, {"Location": forbidden.origin + "/forbidden"}, b"")
    await assert_failure(spec_for(site, redirects=(site.origin + "/docs/approved",)), tmp_path)
    assert site.counts["/docs/approved"] == 1
    assert forbidden.requests == []


async def test_approved_redirect_is_recorded(sites, tmp_path):
    site, _ = sites
    site.routes["/docs/page"] = (302, {"Location": "/docs/approved"}, b"")
    site.page(path="/docs/approved")
    manifest, _ = await capture_sources(
        spec_for(site, redirects=(site.origin + "/docs/approved",)), data_dir=tmp_path
    )
    assert manifest.captures[0].final_url == site.origin + "/docs/approved"
    assert manifest.captures[0].redirects == (site.origin + "/docs/page",)


async def test_same_origin_resource_outside_prefix_blocked(sites, tmp_path):
    site, forbidden = sites
    site.page(f'<img src="/outside/image"><img src="{forbidden.origin}/assets/image">')
    manifest, _ = await capture_sources(spec_for(site), data_dir=tmp_path)
    assert site.counts["/outside/image"] == 0
    assert forbidden.requests == []
    assert len(manifest.captures[0].diagnostics) >= 2


async def test_robots_denies_page_without_contact(sites, tmp_path):
    site, _ = sites
    site.routes["/robots.txt"] = (200, {}, b"User-agent: *\nDisallow: /docs/\n")
    site.page()
    await assert_failure(spec_for(site), tmp_path, "Robots")
    assert site.counts["/docs/page"] == 0


async def test_robots_redirect_denied_before_contact(sites, tmp_path):
    site, forbidden = sites
    site.routes["/robots.txt"] = (302, {"Location": forbidden.origin + "/robots.txt"}, b"")
    await assert_failure(spec_for(site), tmp_path, "Robots HTTP 302")
    assert forbidden.requests == []
    assert site.counts["/docs/page"] == 0


async def test_robots_denies_resource(sites, tmp_path):
    site, _ = sites
    site.routes["/robots.txt"] = (200, {}, b"User-agent: *\nDisallow: /assets/private\n")
    site.page('<script src="/assets/private"></script>')
    manifest, _ = await capture_sources(spec_for(site), data_dir=tmp_path)
    assert site.counts["/assets/private"] == 0
    assert manifest.captures[0].diagnostics


@pytest.mark.parametrize("fault", ["readiness", "interaction", "404"])
async def test_failure_report_no_frozen_inventory_and_browser_cleanup(
    sites, tmp_path, monkeypatch, fault
):
    site, _ = sites
    if fault == "readiness":
        site.page(markers="Not ready")
    else:
        site.page()
    interactions = ()
    if fault == "interaction":
        interactions = (
            Interaction(
                label="missing",
                control_selector="#missing",
                ready_selector="#variant",
                region_selector="#variant",
            ),
        )
    if fault == "404":
        site.routes["/docs/page"] = (404, {}, b"not found")
    closed = []
    original_close = Browser.close

    async def close(self, *args, **kwargs):
        await original_close(self, *args, **kwargs)
        closed.append(self.is_connected())

    monkeypatch.setattr(Browser, "close", close)
    error = await assert_failure(spec_for(site, attempts=2, interactions=interactions), tmp_path)
    assert closed == [False]
    assert site.counts["/docs/page"] == (1 if fault == "404" else 2)
    assert error.failures[-1].status == (404 if fault == "404" else None)


async def test_429_retry_is_bounded_and_retained(sites, tmp_path):
    site, _ = sites
    body = site.page()
    attempts = 0

    def response():
        nonlocal attempts
        attempts += 1
        return (
            (429, {"Retry-After": "0.15"}, b"slow down")
            if attempts == 1
            else (200, {"Content-Type": "text/html"}, body)
        )

    site.routes["/docs/page"] = response
    manifest, _ = await capture_sources(spec_for(site, attempts=2), data_dir=tmp_path)
    assert site.counts["/docs/page"] == 2
    assert len(manifest.failures) == 1 and manifest.failures[0].status == 429
    times = [stamp for path, stamp in site.requests if path == "/docs/page"]
    assert 0.14 <= times[1] - times[0] < 5
    assert len(manifest.captures) == 1


async def test_exhausted_429_does_not_freeze(sites, tmp_path):
    site, _ = sites
    site.routes["/docs/page"] = (429, {"Retry-After": "0"}, b"slow down")
    error = await assert_failure(spec_for(site, attempts=2), tmp_path)
    assert [failure.status for failure in error.failures] == [429, 429]
    assert site.counts["/docs/page"] == 2


async def test_each_resource_and_redirect_is_rate_limited(sites, tmp_path):
    site, _ = sites
    site.page(
        '<script src="/assets/one"></script><script src="/assets/two"></script><img src="/assets/three">'
    )
    site.routes["/assets/one"] = (302, {"Location": "/assets/four"}, b"")
    for path in ("two", "three", "four"):
        site.routes["/assets/" + path] = (200, {}, b"")
    await capture_sources(spec_for(site, interval=0.07), data_dir=tmp_path)
    assert all(
        site.counts[path] == 1
        for path in (
            "/robots.txt",
            "/docs/page",
            "/assets/one",
            "/assets/two",
            "/assets/three",
            "/assets/four",
        )
    )
    timestamps = [stamp for _, stamp in site.requests]
    assert all(
        right - left >= 0.055 for left, right in zip(timestamps, timestamps[1:], strict=False)
    )


async def test_partial_inventory_is_not_frozen(sites, tmp_path):
    site, _ = sites
    site.page()
    spec = spec_for(site)
    spec = spec.model_copy(
        update={
            "pages": (
                *spec.pages,
                PageSpec(key="missing", path="missing", purpose="404", expected_markers=("Ready",)),
            )
        }
    )
    await assert_failure(spec, tmp_path)
    assert site.counts["/docs/page"] == 1 and site.counts["/docs/missing"] == 1


async def test_robots_retry_preserves_evidence(sites, tmp_path):
    site, _ = sites
    site.routes["/robots.txt"] = (429, {"Retry-After": "0"}, b"retry robots")
    error = await assert_failure(spec_for(site, attempts=2), tmp_path)
    assert site.counts["/robots.txt"] == 2
    assert site.counts["/docs/page"] == 0
    report = json.loads((tmp_path / "reports" / f"{error.run_id}.json").read_bytes())
    assert len(report["evidence"]) == 4


@pytest.mark.parametrize("channel", ["worker", "shared-worker", "websocket", "beacon"])
async def test_other_network_targets_never_contact_forbidden(sites, tmp_path, channel):
    site, forbidden = sites
    target = forbidden.origin + "/forbidden"
    scripts = {
        "worker": f"new Worker({json.dumps(target)})",
        "shared-worker": f"new SharedWorker({json.dumps(target)})",
        "websocket": f"new WebSocket({json.dumps(target.replace('http:', 'ws:'))})",
        "beacon": f"navigator.sendBeacon({json.dumps(target)}, 'payload')",
    }
    site.page(f"<script>try {{ {scripts[channel]} }} catch (_) {{}}</script>")
    await capture_sources(spec_for(site), data_dir=tmp_path)
    assert forbidden.requests == []


@pytest.mark.parametrize("constructor", ["Worker", "SharedWorker"])
async def test_allowed_origin_worker_redirect_is_denied(sites, tmp_path, constructor):
    site, forbidden = sites
    site.routes["/assets/worker"] = (302, {"Location": forbidden.origin + "/forbidden"}, b"")
    site.page(f'<script>new {constructor}("/assets/worker")</script>')
    await capture_sources(spec_for(site), data_dir=tmp_path)
    assert forbidden.requests == []
    assert site.counts["/assets/worker"] == 0


async def test_inline_blob_worker_cannot_contact_network(sites, tmp_path):
    site, forbidden = sites
    script = f'fetch({json.dumps(forbidden.origin + "/forbidden")}); postMessage("done");'
    site.page(
        f"""<script>
        const source = new Blob([{json.dumps(script)}], {{type: 'application/javascript'}});
        const worker = new Worker(URL.createObjectURL(source));
        worker.onmessage = () => document.querySelector('h1').textContent = 'Ready';
        worker.onerror = () => document.querySelector('h1').textContent = 'Ready';
    </script>""",
        markers="Loading",
    )
    try:
        await capture_sources(spec_for(site), data_dir=tmp_path)
    except CaptureError:
        pass
    assert forbidden.requests == []


async def test_page_contexts_are_isolated(sites, tmp_path):
    site, _ = sites
    site.page(
        '<script>document.cookie="prior=secret"; localStorage.setItem("prior", "secret");</script>'
    )
    site.page(
        '<script>if (document.cookie || localStorage.getItem("prior")) document.querySelector("h1").textContent="Leaked state";</script>',
        path="/docs/second",
    )
    spec = spec_for(site)
    spec = spec.model_copy(
        update={
            "pages": (
                *spec.pages,
                PageSpec(
                    key="second", path="second", purpose="Isolation", expected_markers=("Ready",)
                ),
            )
        }
    )
    manifest, _ = await capture_sources(spec, data_dir=tmp_path)
    assert len(manifest.captures) == 2


def test_retry_after_dates_and_invalid_values():
    with pytest.raises(RuntimeError, match="exceeds wait budget"):
        _retry_after("9999", 2)
    assert _retry_after("-1", 2) == 0
    assert _retry_after("nan", 2) == 0
    assert _retry_after("invalid", 2) == 0
    assert _retry_after(None, 2) == 0
    future = format_datetime(datetime.now(UTC) + timedelta(seconds=30))
    with pytest.raises(RuntimeError, match="exceeds wait budget"):
        _retry_after(future, 2)


@pytest.mark.parametrize('path', ['/robots.txt', '/docs/page'])
async def test_long_retry_after_defers_without_early_retry(sites, tmp_path, path):
    site, _ = sites
    site.page()
    site.routes[path] = (429, {'Retry-After': '9000'}, b'slow down')
    error = await assert_failure(spec_for(site, attempts=2), tmp_path, 'capture deferred')
    assert site.counts[path] == 1
    assert error.failures[-1].status == 429


async def test_non_html_response_is_not_captured(sites, tmp_path):
    site, _ = sites
    body = site.page()
    site.routes['/docs/page'] = (200, {'Content-Type': 'text/plain'}, body)
    await assert_failure(spec_for(site, attempts=2), tmp_path, 'Unsupported content type')
    assert site.counts['/docs/page'] == 1
