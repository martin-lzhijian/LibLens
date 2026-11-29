from __future__ import annotations

import asyncio
import math
import time
from dataclasses import dataclass, field
from datetime import UTC, datetime
from email.utils import parsedate_to_datetime
from importlib.metadata import version
from pathlib import Path
from urllib.parse import unquote, urlsplit
from urllib.robotparser import RobotFileParser
from uuid import uuid4

from playwright.async_api import Browser, BrowserContext, Page, async_playwright

from liblens.artifacts import atomic_write, put_artifact, save_capture
from liblens.models import (
    ArtifactUse,
    BrowserEvidence,
    CaptureFailure,
    CaptureManifest,
    CaptureRecord,
    PageSpec,
    SourceSpec,
    canonical,
    identify,
    utc_now,
)


class CaptureError(RuntimeError):
    def __init__(self, run_id: str, started_at: str, failures: tuple[CaptureFailure, ...]):
        self.run_id = run_id
        self.started_at = started_at
        self.failures = failures
        super().__init__(f"Capture {run_id} failed: " + "; ".join(f.error for f in failures))


class _AttemptError(RuntimeError):
    def __init__(self, message: str, *, status: int | None = None, retry_after: float = 0, retryable: bool = True):
        self.status = status
        self.retry_after = retry_after
        self.retryable = retryable
        super().__init__(message)


def _origin(url: str) -> str:
    parsed = urlsplit(url)
    if (
        parsed.scheme not in {"http", "https"}
        or not parsed.hostname
        or parsed.username
        or parsed.password
    ):
        raise ValueError(f"Unsupported network URL: {url}")
    if parsed.port is not None and not 0 < parsed.port < 65536:
        raise ValueError(f"Invalid port: {url}")
    return f"{parsed.scheme}://{parsed.netloc}"


def _retry_after(value: str | None, maximum: float, *, status: int | None = None) -> float:
    if not value:
        return 0
    try:
        seconds = float(value)
    except ValueError:
        try:
            date = parsedate_to_datetime(value)
            seconds = (date.astimezone(UTC) - datetime.now(UTC)).total_seconds()
        except (ValueError, TypeError, OverflowError):
            return 0
    if math.isfinite(seconds) and seconds > maximum:
        raise _AttemptError(f"Retry-After {seconds:g}s exceeds wait budget {maximum:g}s; capture deferred", status=status, retryable=False)
    return max(0, seconds) if math.isfinite(seconds) else 0


@dataclass
class _OriginLimiter:
    interval: float
    last: dict[str, float] = field(default_factory=dict)
    locks: dict[str, asyncio.Lock] = field(default_factory=dict)

    async def wait(self, url: str) -> None:
        origin = _origin(url)
        async with self.locks.setdefault(origin, asyncio.Lock()):
            remaining = self.last.get(origin, 0) + self.interval - time.monotonic()
            if remaining > 0:
                await asyncio.sleep(remaining)
            self.last[origin] = time.monotonic()


@dataclass
class _Policy:
    spec: SourceSpec
    page_spec: PageSpec
    robots: dict[str, RobotFileParser]
    diagnostics: list[str] = field(default_factory=list)
    fatal: list[str] = field(default_factory=list)

    def permits(self, url: str, *, document: bool, method: str = "GET") -> bool:
        try:
            origin = _origin(url)
            parsed = urlsplit(url)
            path = unquote(parsed.path)
            if (
                method not in {"GET", "HEAD"}
                or parsed.fragment
                or "\\" in path
                or any(segment in {".", ".."} for segment in path.split("/"))
            ):
                return False
            if document:
                allowed = url in (
                    self.spec.page_url(self.page_spec),
                    *self.page_spec.allowed_redirect_urls,
                )
            else:
                allowed = origin in self.spec.profile.resource_origins and any(
                    parsed.path.startswith(prefix) and path.startswith(prefix)
                    for prefix in self.spec.profile.resource_path_prefixes
                )
            parser = self.robots.get(origin)
            return (
                allowed
                and parser is not None
                and parser.can_fetch(self.spec.capture.user_agent, url)
            )
        except (ValueError, UnicodeError):
            return False

    def blocked(self, url: str, reason: str, *, fatal: bool = False) -> None:
        # Requests embeds a third-party badge on every page. Block the request,
        # but do not reject the capture solely because that badge is unavailable.
        if self.spec.library.slug == "requests" and url == (
            "https://ghbtns.com/github-btn.html?user=psf&repo=requests"
            "&type=watch&count=true&size=large"
        ):
            fatal = False
        if self.spec.library.slug == "aiohttp" and url == (
            "https://ghbtns.com/github-btn.html?user=aio-libs&repo=aiohttp"
            "&type=star&count=true&size=large&v=2"
        ):
            fatal = False
        if self.spec.library.slug == "peewee" and url == (
            "https://ghbtns.com/github-btn.html?user=coleifer&repo=peewee"
            "&type=watch&count=true&size=large&v=2"
        ):
            fatal = False
        if self.spec.library.slug == "kedro" and url == "https://www.youtube.com/embed/YBY2Lcz7Gw4":
            fatal = False
        message = f"Blocked {reason}: {url}"
        if message not in self.diagnostics:
            self.diagnostics.append(message)
        if fatal and message not in self.fatal:
            self.fatal.append(message)

    def check(self) -> None:
        if self.fatal:
            raise _AttemptError("; ".join(self.fatal))


async def _guard(context: BrowserContext, page: Page, policy: _Policy, limiter: _OriginLimiter):
    session = await context.new_cdp_session(page)
    frame_id = (await session.send("Page.getFrameTree"))["frameTree"]["frame"]["id"]
    pending: set[asyncio.Task] = set()
    closing = False

    async def route_request(route):
        request = route.request
        try:
            protected = request.frame.page == page and request.frame == page.main_frame
        except Exception:
            protected = False
        document = request.is_navigation_request()
        allowed = protected and policy.permits(
            request.url, document=document, method=request.method
        )
        if allowed:
            await route.continue_()
        else:
            policy.blocked(request.url, "unprotected target or URL", fatal=document)
            await route.abort("blockedbyclient")

    async def paused(event):
        request = event["request"]
        document = event.get("resourceType") == "Document"
        allowed = (
            event.get("frameId") == frame_id
            and event.get("resourceType")
            in {"Document", "Stylesheet", "Image", "Media", "Font", "Script", "XHR", "Fetch"}
            and policy.permits(request["url"], document=document, method=request["method"])
        )
        try:
            if allowed:
                await limiter.wait(request["url"])
                await session.send("Fetch.continueRequest", {"requestId": event["requestId"]})
            else:
                policy.blocked(request["url"], "request policy", fatal=document)
                await session.send(
                    "Fetch.failRequest",
                    {"requestId": event["requestId"], "errorReason": "BlockedByClient"},
                )
        except Exception as exc:
            if not closing:
                policy.fatal.append(f"Request interception failed: {exc}")
                await context.close()

    def dispatch(event):
        task = asyncio.create_task(paused(event))
        pending.add(task)
        task.add_done_callback(pending.discard)

    async def block_socket(socket):
        policy.blocked(socket.url, "WebSocket")
        await socket.close()

    await context.route("**/*", route_request)
    await context.route_web_socket("**/*", block_socket)
    session.on("Fetch.requestPaused", dispatch)
    await session.send(
        "Fetch.enable", {"patterns": [{"urlPattern": "*", "requestStage": "Request"}]}
    )

    async def close():
        nonlocal closing
        closing = True
        await context.close()
        if pending:
            await asyncio.gather(*pending, return_exceptions=True)

    return close


async def _robots(
    browser: Browser,
    spec: SourceSpec,
    limiter: _OriginLimiter,
    data_dir: Path,
    run_id: str,
    failures: list[CaptureFailure],
    evidence: list[ArtifactUse],
):
    origins = sorted(
        {
            _origin(url)
            for url in (
                *(spec.page_url(page) for page in spec.pages),
                *(url for page in spec.pages for url in page.allowed_redirect_urls),
                *spec.profile.resource_origins,
            )
        }
    )
    parsers: dict[str, RobotFileParser] = {}
    context = await browser.new_context(user_agent=spec.capture.user_agent, service_workers="block")
    try:
        for origin in origins:
            url = origin + "/robots.txt"
            for attempt in range(1, spec.capture.max_attempts + 1):
                attempted_at = utc_now()
                try:
                    await limiter.wait(url)
                    response = await context.request.get(
                        url, max_redirects=0, timeout=spec.capture.navigation_timeout_ms
                    )
                    body = await response.body()
                    status = response.status
                    evidence.append(
                        ArtifactUse(
                            artifact=put_artifact(data_dir, body),
                            role="robots",
                            label=url,
                            ordinal=len(evidence),
                            media_type="text/plain",
                        )
                    )
                    evidence.append(
                        ArtifactUse(
                            artifact=put_artifact(
                                data_dir,
                                canonical(
                                    {
                                        "url": url,
                                        "status": status,
                                        "headers": response.headers,
                                        "retrieved_at": utc_now(),
                                        "attempt": attempt,
                                    }
                                ),
                            ),
                            role="robots",
                            label=url + "#http-evidence",
                            ordinal=len(evidence),
                            media_type="application/json",
                        )
                    )
                    await response.dispose()
                    if status == 429 or status >= 500:
                        raise _AttemptError(
                            f"Robots HTTP {status}: {url}",
                            status=status,
                            retry_after=_retry_after(
                                response.headers.get("retry-after"),
                                spec.capture.max_retry_after_seconds,
                                status=status,
                            ),
                        )
                    if status not in {404, 410} and not 200 <= status < 300:
                        raise _AttemptError(f"Robots HTTP {status}: {url}", status=status)
                    parser = RobotFileParser(url)
                    parser.parse(
                        []
                        if status in {404, 410}
                        else body.decode("utf-8", errors="replace").splitlines()
                    )
                    parsers[origin] = parser
                    break
                except Exception as exc:
                    failures.append(
                        CaptureFailure(
                            run_id=run_id,
                            page_key="robots",
                            requested_url=url,
                            attempted_at=attempted_at,
                            attempt=attempt,
                            error=str(exc),
                            status=getattr(exc, "status", None),
                        )
                    )
                    if not getattr(exc, "retryable", True) or attempt == spec.capture.max_attempts or (
                        isinstance(exc, _AttemptError)
                        and exc.status is not None
                        and exc.status != 429
                        and exc.status < 500
                    ):
                        raise
                    await asyncio.sleep(getattr(exc, "retry_after", 0))
    finally:
        await context.close()
    return parsers


async def _capture_page(
    browser: Browser,
    spec: SourceSpec,
    page_spec: PageSpec,
    robots: dict[str, RobotFileParser],
    limiter: _OriginLimiter,
    data_dir: Path,
    run_id: str,
) -> CaptureRecord:
    policy = _Policy(spec, page_spec, robots)
    requested_url = spec.page_url(page_spec)
    if not policy.permits(requested_url, document=True):
        raise _AttemptError(f"Robots or URL policy denies page: {requested_url}")
    context = await browser.new_context(
        user_agent=spec.capture.user_agent,
        locale=spec.capture.locale,
        timezone_id=spec.capture.timezone,
        service_workers="block",
        accept_downloads=False,
        viewport={"width": spec.capture.viewport_width, "height": spec.capture.viewport_height},
    )
    close = None
    try:
        page = await context.new_page()
        page.set_default_timeout(spec.profile.readiness_timeout_ms)
        close = await _guard(context, page, policy, limiter)
        response = await page.goto(
            requested_url, wait_until="domcontentloaded", timeout=spec.capture.navigation_timeout_ms
        )
        policy.check()
        if response is None:
            raise _AttemptError("Navigation produced no main response")
        headers = await response.all_headers()
        if not 200 <= response.status < 300:
            raise _AttemptError(
                f"Page HTTP {response.status}: {requested_url}",
                status=response.status,
                retry_after=_retry_after(
                    headers.get("retry-after"), spec.capture.max_retry_after_seconds, status=response.status
                ),
            )
        media_type = headers.get("content-type", "").split(";", 1)[0].strip().lower()
        if media_type not in {"text/html", "application/xhtml+xml"}:
            raise _AttemptError(f"Unsupported content type: {media_type or 'missing'}", status=response.status, retryable=False)
        response_body = await response.body()
        await page.wait_for_function(
            """({selector, markers, code}) => {
                const nodes = document.querySelectorAll(selector);
                if (nodes.length !== 1) return false;
                const article = nodes[0];
                return !!article.querySelector('h1') &&
                    markers.every(marker => article.innerText.includes(marker)) &&
                    (!code || [...article.querySelectorAll('pre')].some(node => node.textContent.trim()));
            }""",
            arg={
                "selector": spec.profile.article_selector,
                "markers": page_spec.expected_markers,
                "code": page_spec.expect_code,
            },
            timeout=spec.profile.readiness_timeout_ms,
        )
        await page.wait_for_load_state("load", timeout=spec.profile.readiness_timeout_ms)
        policy.check()
        artifacts = [
            ArtifactUse(
                artifact=put_artifact(data_dir, response_body),
                role="response",
                label="response",
                ordinal=0,
                media_type=headers.get("content-type", "text/html"),
            ),
            ArtifactUse(
                artifact=put_artifact(data_dir, (await page.content()).encode()),
                role="rendered",
                label="primary",
                ordinal=1,
            ),
        ]
        for interaction in page_spec.interactions:
            control = page.locator(interaction.control_selector)
            if await control.count() != 1:
                raise _AttemptError(f"Missing or ambiguous interaction: {interaction.label}")
            await control.click()
            await page.locator(interaction.ready_selector).wait_for(state="visible")
            region = page.locator(interaction.region_selector)
            if await region.count() != 1:
                raise _AttemptError(f"Missing or ambiguous interaction region: {interaction.label}")
            await region.wait_for(state="visible")
            await page.wait_for_function(
                """({selector, markers}) => {
                    const region = document.querySelector(selector);
                    return region && markers.every(marker => region.innerText.includes(marker));
                }""",
                arg={
                    "selector": interaction.region_selector,
                    "markers": interaction.expected_markers,
                },
                timeout=spec.profile.readiness_timeout_ms,
            )
            policy.check()
            artifacts.append(
                ArtifactUse(
                    artifact=put_artifact(
                        data_dir, (await page.content()).encode()
                    ),
                    role="variant",
                    label=interaction.label,
                    ordinal=len(artifacts),
                )
            )
        final_url = page.url
        if not policy.permits(final_url, document=True) or final_url != response.url:
            raise _AttemptError(f"Page changed after main response: {final_url}")
        redirects = []
        request = response.request.redirected_from
        while request is not None:
            redirects.append(request.url)
            request = request.redirected_from
        fields = dict(
            run_id=run_id,
            page_key=page_spec.key,
            requested_url=requested_url,
            final_url=final_url,
            retrieved_at=utc_now(),
            status=response.status,
            headers=tuple(sorted(headers.items())),
            browser=BrowserEvidence(
                playwright_version=version("playwright"), chromium_version=browser.version
            ),
            artifacts=tuple(artifacts),
            redirects=tuple(reversed(redirects)),
            diagnostics=tuple(policy.diagnostics),
        )
        record = CaptureRecord(id="0" * 64, **fields)
        await close()
        close = None
        policy.check()
        record = record.model_copy(update={"diagnostics": tuple(policy.diagnostics)})
        return record.model_copy(
            update={"id": identify("capture-v1", record.model_dump(mode="json", exclude={"id"}))}
        )
    finally:
        if close is not None:
            await close()
        else:
            await context.close()


async def capture_sources(spec: SourceSpec, *, data_dir: Path) -> tuple[CaptureManifest, Path]:
    run_id = str(uuid4())
    started_at = utc_now()
    failures: list[CaptureFailure] = []
    limiter = _OriginLimiter(spec.capture.request_interval_seconds)
    captures = []
    evidence: list[ArtifactUse] = []
    try:
        async with async_playwright() as playwright:
            browser = await playwright.chromium.launch(headless=True)
            try:
                robots = await _robots(browser, spec, limiter, data_dir, run_id, failures, evidence)
                for page_spec in spec.pages:
                    for attempt in range(1, spec.capture.max_attempts + 1):
                        attempted_at = utc_now()
                        try:
                            record = await _capture_page(
                                browser, spec, page_spec, robots, limiter, data_dir, run_id
                            )
                            captures.append(record)
                            break
                        except Exception as exc:
                            failures.append(
                                CaptureFailure(
                                    run_id=run_id,
                                    page_key=page_spec.key,
                                    requested_url=spec.page_url(page_spec),
                                    attempted_at=attempted_at,
                                    attempt=attempt,
                                    error=str(exc),
                                    status=getattr(exc, "status", None),
                                )
                            )
                            status = getattr(exc, "status", None)
                            if not getattr(exc, "retryable", True) or attempt == spec.capture.max_attempts or (
                                status is not None and status != 429 and status < 500
                            ):
                                break
                            await asyncio.sleep(getattr(exc, "retry_after", 0))
            finally:
                await browser.close()
        if len(captures) != len(spec.pages):
            raise _AttemptError("Capture inventory incomplete")
        manifest = CaptureManifest(
            spec=spec,
            run_id=run_id,
            started_at=started_at,
            finished_at=utc_now(),
            captures=tuple(captures),
            failures=tuple(failures),
            evidence=tuple(evidence),
        )
        return manifest, save_capture(data_dir, manifest)
    except Exception as exc:
        if not failures or len(captures) == len(spec.pages):
            failures.append(
                CaptureFailure(
                    run_id=run_id,
                    page_key="capture",
                    requested_url=spec.library.official_url,
                    attempted_at=utc_now(),
                    attempt=1,
                    error=str(exc),
                )
            )
        error = CaptureError(run_id, started_at, tuple(failures))
        atomic_write(
            data_dir / "reports" / f"{run_id}.json",
            canonical(
                {
                    "run_id": run_id,
                    "library": spec.library.slug,
                    "selected_pages": len(spec.pages),
                    "started_at": started_at,
                    "finished_at": utc_now(),
                    "failures": [failure.model_dump(mode="json") for failure in failures],
                    "captured_pages": [capture.page_key for capture in captures],
                    "evidence": [item.model_dump(mode="json") for item in evidence],
                }
            )
            + b"\n",
        )
        raise error from exc
