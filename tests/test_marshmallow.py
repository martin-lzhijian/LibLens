import socket
from pathlib import Path
from urllib.robotparser import RobotFileParser

import pytest
from bs4 import BeautifulSoup

from liblens.crawl import _Policy
from liblens.extract import extract_document
from liblens.ingestion import validate_document_content
from liblens.models import (
    SOURCE_FILES,
    ArtifactRef,
    ArtifactUse,
    BrowserEvidence,
    CaptureRecord,
    digest,
    load_sources,
)
from liblens.passages import make_passages

ROOT = Path(__file__).resolve().parents[1]
SOURCE = ROOT / "sources" / "marshmallow.toml"


@pytest.mark.parametrize(
    ("slug", "category"),
    [
        ("airflow", "Data pipelines and workflow orchestration"),
        ("scrapy", "HTTP and networking"),
        ("pymupdf", "Document parsing and extraction"),
        ("lancedb", "Databases and storage"),
        ("spacy", "Text processing and retrieval"),
        ("marshmallow", "Serialization and validation"),
    ],
)
def test_production_sources_use_canonical_categories(slug, category):
    spec = load_sources(ROOT / "sources" / SOURCE_FILES[slug])
    assert spec.library.slug == slug
    assert spec.library.category == category


def test_marshmallow_production_inventory_is_rolling_and_bounded():
    spec = load_sources(SOURCE)
    assert spec.library.version == "rolling-2026-10-21"
    assert spec.library.official_url == "https://marshmallow.readthedocs.io/en/3.x-line/"
    assert spec.library.license_name == "MIT"
    assert spec.library.license_url == spec.library.official_url + "license.html"
    assert "Copyright Steven Loria and contributors" in spec.library.attribution
    assert "permission notice shall be included" in spec.library.attribution
    assert spec.transform.version == "docs-v1"
    assert spec.transform.parser_version
    assert spec.transform.target_words == 350
    assert {page.key: page.path for page in spec.pages} == {
        "quickstart": "quickstart.html",
        "nesting": "nesting.html",
        "custom-fields": "custom_fields.html",
        "processing-hooks": "extending/pre_and_post_processing_methods.html",
        "schema-validation": "extending/schema_validation.html",
        "package-json": "examples/validating_package_json.html",
    }
    assert all(page.expect_code and page.expected_markers for page in spec.pages)
    assert all(not page.interactions and not page.allowed_redirect_urls for page in spec.pages)
    assert spec.profile.resource_origins == ("https://marshmallow.readthedocs.io",)
    assert spec.profile.resource_path_prefixes == ("/en/3.x-line/_static/",)
    assert spec.capture == load_sources(ROOT / "sources" / "scrapy.toml").capture.model_copy(
        update={
            "user_agent": "LibLens/0.1 (Marshmallow documentation research; bounded manifest capture)"
        }
    )


@pytest.mark.parametrize(
    ("old", "new", "message"),
    [
        ('version = "rolling-2026-10-21"', 'version = "3.26.2"', "rolling capture"),
        ("https://marshmallow.readthedocs.io/en/", "https://example.org/en/", "official HTTPS"),
        ("https://marshmallow.readthedocs.io/en/", "http://marshmallow.readthedocs.io/en/", "official HTTPS"),
        ("https://marshmallow.readthedocs.io/en/", "https://marshmallow.readthedocs.io/other/", "official HTTPS"),
    ],
)
def test_production_loader_rejects_false_pinning_or_unofficial_roots(tmp_path, old, new, message):
    path = tmp_path / "source.toml"
    path.write_text(SOURCE.read_text().replace(old, new))
    with pytest.raises(ValueError, match=message):
        load_sources(path)


def test_marshmallow_network_policy_excludes_addons_and_unlisted_pages():
    spec = load_sources(SOURCE)
    robots = RobotFileParser()
    robots.parse(["User-agent: *", "Allow: /"])
    origin = spec.profile.resource_origins[0]
    for page in spec.pages:
        policy = _Policy(spec, page, {origin: robots})
        assert policy.permits(spec.page_url(page), document=True)
        assert policy.permits(origin + "/en/3.x-line/_static/documentation_options.js", document=False)
        assert not policy.permits(origin + "/_/static/javascript/readthedocs-addons.js", document=False)
        assert not policy.permits(origin + "/en/3.x-line/license.html", document=True)
        assert not policy.permits(origin + "/en/latest/quickstart.html", document=True)
        assert not policy.permits("https://example.org/tracker.js", document=False)


def test_offline_marshmallow_extraction_retains_official_code_and_structure(monkeypatch):
    def no_network(*args, **kwargs):
        raise AssertionError("Offline fixture extraction attempted network access")

    monkeypatch.setattr(socket, "socket", no_network)
    monkeypatch.setattr(socket, "getaddrinfo", no_network)
    spec = load_sources(SOURCE)
    page = next(page for page in spec.pages if page.key == "custom-fields")
    body = (ROOT / "tests" / "fixtures" / "marshmallow.html").read_bytes()
    ref = ArtifactRef(sha256=digest(body), size=len(body))
    capture = CaptureRecord(
        id="a" * 64,
        run_id="offline-excerpt-fixture",
        page_key=page.key,
        requested_url=spec.page_url(page),
        final_url=spec.page_url(page),
        retrieved_at="2026-10-21T00:00:00+00:00",
        status=200,
        browser=BrowserEvidence(playwright_version="fixture", chromium_version="fixture"),
        artifacts=(
            ArtifactUse(artifact=ref, role="response", label="response", ordinal=0),
            ArtifactUse(artifact=ref, role="rendered", label="primary", ordinal=1),
        ),
    )
    document = extract_document(
        page, capture, {"primary": body}, spec.profile, spec.transform, library_slug="marshmallow"
    )
    validate_document_content(document, page)
    assert document.library_slug == "marshmallow"
    assert document.title == "Custom fields"
    assert document.source_url == spec.page_url(page)
    assert any(block.kind == "list" and block.children for block in document.blocks)
    assert any(block.kind == "admonition" and block.children for block in document.blocks)
    code = [block for block in document.blocks if block.kind == "code"]
    assert [block.text for block in code] == [
        node.get_text() for node in BeautifulSoup(body, "html.parser").select("article pre")
    ]
    assert len(code) == 3
    assert all(block.language == "python" for block in code)
    assert code[1].text == (
        "from marshmallow import fields\n\n\n"
        "class MyDate(fields.Date):\n"
        '    default_error_messages = {"invalid": "Please provide a valid date."}\n'
    )
    assert code[0].anchor == "creating-a-field-class"
    assert code[0].heading_path == ("Custom fields", "Creating a field class")
    assert all(block.source_sha256 == digest(body) for block in document.blocks)
    passages = make_passages(document, spec.transform)
    assert all(sum(passage.text.count(block.text) for passage in passages) == 1 for block in code)
    assert all("¶" not in passage.text for passage in passages)
    assert any(
        link.url == spec.library.official_url + "top_level.html#marshmallow.Schema"
        for block in document.blocks for link in block.links
    )
