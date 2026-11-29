from __future__ import annotations

import hashlib
import json
import tomllib
from datetime import UTC, datetime
from pathlib import Path
from typing import Annotated, Any, Literal
from urllib.parse import urljoin, urlsplit

from pydantic import BaseModel, ConfigDict, Field, StringConstraints, model_validator

Digest = Annotated[str, StringConstraints(pattern=r"^[0-9a-f]{64}$")]
Identifier = Annotated[str, StringConstraints(pattern=r"^[a-z0-9]+(?:-[a-z0-9]+)*$")]
SOURCE_FILES = {
    "kedro": "kedro.toml",
    "prefect": "prefect.toml",
    "dagster": "dagster.toml",
    "rank-bm25": "rank-bm25.toml",
    "regex": "regex.toml",
    "rapidfuzz": "rapidfuzz.toml",
    "pymongo": "pymongo.toml",
    "beautifulsoup4": "beautifulsoup4.toml",
    "pdfplumber": "pdfplumber.toml",
    "msgspec": "msgspec.toml",
    "pydantic": "pydantic.toml",
    "treq": "treq.toml",
    "nltk": "nltk.toml",
    "luigi": "luigi.toml",
    "sqlalchemy": "sqlalchemy.toml",
    "redis-py": "redis-py.toml",
    "pypdf": "pypdf.toml",
    "cattrs": "cattrs.toml",
    "jsonschema": "jsonschema.toml",
    "psycopg": "psycopg.toml",
    "peewee": "peewee.toml",
    "python-docx": "python-docx.toml",
    "urllib3": "urllib3.toml",
    "aiohttp": "aiohttp.toml",
    "airflow": "libraries.toml",
    "scrapy": "scrapy.toml",
    "pymupdf": "pymupdf.toml",
    "lancedb": "lancedb.toml",
    "spacy": "spacy.toml",
    "marshmallow": "marshmallow.toml",
    "requests": "requests.toml",
    "httpx": "httpx.toml",
}
OFFICIAL_ROOTS = {
    "kedro": ("docs.kedro.org", "/en/stable/"),
    "prefect": ("www.prefect.io", "/"),
    "dagster": ("dagster.io", "/"),
    "rank-bm25": ("pypi.org", "/project/rank-bm25/"),
    "regex": ("pypi.org", "/project/regex/"),
    "rapidfuzz": ("rapidfuzz.github.io", "/RapidFuzz/"),
    "pymongo": ("www.mongodb.com", "/docs/languages/python/pymongo-driver/current/"),
    "beautifulsoup4": ("www.crummy.com", "/software/BeautifulSoup/bs4/doc/"),
    "pdfplumber": ("pypi.org", "/project/pdfplumber/"),
    "msgspec": ("pypi.org", "/project/msgspec/"),
    "pydantic": ("pydantic.dev", "/"),
    "treq": ("treq.readthedocs.io", "/en/latest/"),
    "nltk": ("www.nltk.org", "/"),
    "luigi": ("luigi.readthedocs.io", "/en/stable/"),
    "sqlalchemy": ("pypi.org", "/project/SQLAlchemy/"),
    "redis-py": ("redis.readthedocs.io", "/en/stable/"),
    "pypdf": ("pypdf.readthedocs.io", "/en/stable/"),
    "cattrs": ("catt.rs", "/en/stable/"),
    "jsonschema": ("python-jsonschema.readthedocs.io", "/en/stable/"),
    "psycopg": ("www.psycopg.org", "/psycopg3/docs/"),
    "peewee": ("docs.peewee-orm.com", "/en/latest/"),
    "python-docx": ("python-docx.readthedocs.io", "/en/latest/"),
    "urllib3": ("urllib3.readthedocs.io", "/en/stable/"),
    "aiohttp": ("docs.aiohttp.org", "/en/stable/"),
    "airflow": ("airflow.apache.org", "/docs/apache-airflow/"),
    "scrapy": ("docs.scrapy.org", "/en/"),
    "pymupdf": ("pymupdf.readthedocs.io", "/en/"),
    "lancedb": ("docs.lancedb.com", "/"),
    "spacy": ("spacy.io", "/"),
    "marshmallow": ("marshmallow.readthedocs.io", "/en/"),
    "requests": ("docs.python-requests.org", "/en/latest/"),
    "httpx": ("www.python-httpx.org", "/"),
}


class Record(BaseModel):
    model_config = ConfigDict(frozen=True, extra="forbid")


def canonical(value: Any) -> bytes:
    def encode(record):
        if isinstance(record, BaseModel):
            return record.model_dump(mode="json")
        raise TypeError(f"Unsupported canonical value: {type(record).__name__}")

    return json.dumps(value, default=encode, sort_keys=True, ensure_ascii=False, separators=(",", ":"), allow_nan=False).encode("utf-8")


def digest(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def identify(domain: str, value: Any) -> str:
    return digest(domain.encode() + b"\0" + canonical(value))


def utc_now() -> str:
    return datetime.now(UTC).isoformat(timespec="microseconds")


class LibrarySpec(Record):
    slug: Identifier = "airflow"
    package_name: Annotated[str, StringConstraints(pattern=r"^[A-Za-z0-9][A-Za-z0-9._-]*$")]
    name: str
    description: str
    category: str
    capability_tags: tuple[str, ...]
    version: str
    official_url: str
    license_name: str
    license_url: str
    license_evidence: str
    attribution: str


class Interaction(Record):
    label: str
    control_selector: str
    ready_selector: str
    region_selector: str
    expected_markers: tuple[str, ...] = ()


class PageSpec(Record):
    key: Annotated[str, StringConstraints(pattern=r"^[a-z0-9-]+$")]
    path: str
    purpose: str
    expected_markers: tuple[str, ...] = Field(min_length=1)
    expect_code: bool = False
    interactions: tuple[Interaction, ...] = ()
    allowed_redirect_urls: tuple[str, ...] = ()


class ExtractionProfile(Record):
    name: Identifier = "airflow-sphinx-v1"
    article_selector: str
    remove_selectors: tuple[str, ...]
    resource_origins: tuple[str, ...]
    resource_path_prefixes: tuple[str, ...]
    readiness_timeout_ms: int = Field(default=20000, gt=0)


class CaptureConfig(Record):
    user_agent: str
    locale: str = "en-US"
    timezone: str = "UTC"
    viewport_width: int = Field(default=1440, gt=0)
    viewport_height: int = Field(default=1000, gt=0)
    navigation_timeout_ms: int = Field(default=30000, gt=0)
    max_attempts: int = Field(default=3, ge=1, le=5)
    request_interval_seconds: float = Field(default=0.2, ge=0)
    max_retry_after_seconds: float = Field(default=30, ge=0)


class TransformConfig(Record):
    version: Literal["airflow-v1", "docs-v1"] = "airflow-v1"
    target_words: int = Field(default=350, gt=0)
    parser_version: str = ""


class SourceSpec(Record):
    schema_version: Literal[1] = 1
    library: LibrarySpec
    profile: ExtractionProfile
    capture: CaptureConfig
    transform: TransformConfig
    pages: tuple[PageSpec, ...] = Field(min_length=1)

    def page_url(self, page: PageSpec) -> str:
        return urljoin(self.library.official_url, page.path)

    @model_validator(mode="after")
    def valid_inventory(self) -> SourceSpec:
        urls = [self.page_url(p) for p in self.pages]
        if len(set(urls)) != len(urls) or len({p.key for p in self.pages}) != len(self.pages):
            raise ValueError("Duplicate page key or URL")
        root = urlsplit(self.library.official_url)
        for page, url in zip(self.pages, urls, strict=True):
            parsed = urlsplit(url)
            if parsed.scheme != root.scheme or parsed.netloc != root.netloc or not parsed.path.startswith(root.path):
                raise ValueError("Page escapes the source root")
            if parsed.query or parsed.fragment or ".." in page.path or "%" in page.path:
                raise ValueError("Ambiguous page path")
            if len({i.label for i in page.interactions}) != len(page.interactions):
                raise ValueError("Duplicate interaction label")
        return self


def load_sources(path: Path) -> SourceSpec:
    from importlib.metadata import version
    spec = SourceSpec.model_validate(tomllib.loads(path.read_text()))
    root = urlsplit(spec.library.official_url)
    official = OFFICIAL_ROOTS.get(spec.library.slug)
    if official is None or root.scheme != "https" or root.netloc != official[0] or not root.path.startswith(official[1]):
        raise ValueError("Production source must use the library's official HTTPS documentation")
    if root.query or root.fragment:
        raise ValueError("Source root cannot have a query or fragment")
    if spec.library.slug in {"airflow", "scrapy"}:
        if spec.library.version in {"stable", "latest", "current"} or f"/{spec.library.version}/" not in root.path:
            raise ValueError("Source must use an explicit release or release series")
    elif not spec.library.version.startswith("rolling-"):
        raise ValueError("Unversioned documentation must be labelled as a rolling capture")
    for page in spec.pages:
        for redirect in page.allowed_redirect_urls:
            target = urlsplit(redirect)
            if target.scheme != root.scheme or target.netloc != root.netloc or not target.path.startswith(root.path):
                raise ValueError("Production redirect escapes the official source root")
    return spec.model_copy(update={"transform": spec.transform.model_copy(update={"parser_version": version("beautifulsoup4")})})


class ArtifactRef(Record):
    sha256: Digest
    size: int = Field(ge=0)


class ArtifactUse(Record):
    artifact: ArtifactRef
    role: Literal["response", "rendered", "variant", "robots"]
    label: str
    ordinal: int = Field(ge=0)
    media_type: str = "text/html"


class BrowserEvidence(Record):
    playwright_version: str
    chromium_version: str
    response_representation: Literal["chromium-decoded-body"] = "chromium-decoded-body"


class CaptureRecord(Record):
    id: Digest
    run_id: str
    page_key: str
    requested_url: str
    final_url: str
    retrieved_at: str
    status: int = Field(ge=200, lt=300)
    headers: tuple[tuple[str, str], ...] = ()
    browser: BrowserEvidence
    artifacts: tuple[ArtifactUse, ...]
    redirects: tuple[str, ...] = ()
    diagnostics: tuple[str, ...] = ()

    @model_validator(mode="after")
    def complete_artifacts(self) -> CaptureRecord:
        roles = [a.role for a in self.artifacts]
        if roles.count("response") != 1 or roles.count("rendered") != 1:
            raise ValueError("Capture requires one response and one rendered artifact")
        if len({a.ordinal for a in self.artifacts}) != len(self.artifacts):
            raise ValueError("Duplicate artifact ordinal")
        return self


class CaptureFailure(Record):
    run_id: str
    page_key: str
    requested_url: str
    attempted_at: str
    attempt: int
    error: str
    status: int | None = None


class CaptureManifest(Record):
    schema_version: Literal[1] = 1
    spec: SourceSpec
    run_id: str
    started_at: str
    finished_at: str
    captures: tuple[CaptureRecord, ...]
    failures: tuple[CaptureFailure, ...] = ()
    evidence: tuple[ArtifactUse, ...] = ()

    @model_validator(mode="after")
    def complete_inventory(self) -> CaptureManifest:
        expected = {p.key for p in self.spec.pages}
        if {c.page_key for c in self.captures} != expected or len(self.captures) != len(expected):
            raise ValueError("Capture inventory does not match selected pages")
        if len({c.final_url for c in self.captures}) != len(self.captures):
            raise ValueError("Multiple pages resolve to the same URL")
        for c in self.captures:
            if c.id != identify("capture-v1", c.model_dump(mode="json", exclude={"id"})):
                raise ValueError("Capture identity does not match canonical provenance")
            page = next(p for p in self.spec.pages if p.key == c.page_key)
            if c.requested_url != self.spec.page_url(page) or c.run_id != self.run_id:
                raise ValueError("Capture source/run mismatch")
            if c.final_url not in (c.requested_url, *page.allowed_redirect_urls):
                raise ValueError("Capture final URL outside page allowlist")
            labels = {a.label for a in c.artifacts if a.role == "variant"}
            if labels != {i.label for i in page.interactions}:
                raise ValueError("Capture variant inventory mismatch")
        return self


class Link(Record):
    text: str
    url: str


class Block(Record):
    kind: Literal["heading", "paragraph", "list", "table", "admonition", "definition", "code"]
    ordinal: int = Field(ge=0)
    text: str
    heading_path: tuple[str, ...] = ()
    anchor: str | None = None
    language: str | None = None
    variant: str | None = None
    links: tuple[Link, ...] = ()
    children: tuple[Block, ...] = ()
    rows: tuple[tuple[str, ...], ...] = ()
    source_sha256: Digest


def semantic_block(block: Block) -> dict[str, Any]:
    value = block.model_dump(mode="json", exclude={"source_sha256", "children"})
    value["children"] = [semantic_block(child) for child in block.children]
    return value


class Document(Record):
    id: Digest
    library_slug: Identifier = "airflow"
    page_key: str
    capture_id: Digest
    source_url: str
    final_url: str
    title: str
    blocks: tuple[Block, ...] = Field(min_length=1)
    content_hash: Digest


class Passage(Record):
    id: Digest
    document_id: Digest
    ordinal: int = Field(ge=0)
    heading_path: tuple[str, ...]
    source_anchor: str | None
    block_start: int = Field(ge=0)
    block_end: int = Field(gt=0)
    text: str = Field(min_length=1)
    display_content: str = Field(min_length=1)
    content_hash: Digest
    oversized: bool = False

    @model_validator(mode="after")
    def valid_range(self) -> Passage:
        if self.block_end <= self.block_start:
            raise ValueError("Empty passage range")
        return self


class FileDigest(Record):
    name: Literal["libraries.jsonl", "documents.jsonl", "passages.jsonl"]
    sha256: Digest
    size: int = Field(ge=0)
    count: int = Field(ge=0)


class SnapshotManifest(Record):
    schema_version: Literal[1] = 1
    scope: Literal["airflow-only", "single-library"] = "airflow-only"
    capture: CaptureManifest
    transform: TransformConfig
    files: tuple[FileDigest, ...]

    @model_validator(mode="after")
    def valid_scope(self) -> SnapshotManifest:
        expected = "airflow-only" if self.capture.spec.library.slug == "airflow" else "single-library"
        if self.scope != expected:
            raise ValueError(f"Library requires {expected} scope, not {self.scope}")
        return self

    @property
    def snapshot_id(self) -> str:
        return identify("snapshot-v1", self)


class Corpus(Record):
    manifest: SnapshotManifest
    documents: tuple[Document, ...]
    passages: tuple[Passage, ...]

    @property
    def snapshot_id(self) -> str:
        return self.manifest.snapshot_id


def jsonl(records: tuple[Record, ...] | list[Record]) -> bytes:
    return b"".join(canonical(record) + b"\n" for record in records)
