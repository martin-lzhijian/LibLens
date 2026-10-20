import socket
import tomllib
from importlib.metadata import version
from pathlib import Path
from urllib.parse import urlsplit
from urllib.robotparser import RobotFileParser

import pytest
from bs4 import BeautifulSoup
from test_extraction import TRANSFORM, extract, html

from liblens.crawl import _Policy
from liblens.extract import extract_document
from liblens.models import (
    ArtifactRef,
    ArtifactUse,
    BrowserEvidence,
    CaptureRecord,
    Interaction,
    SourceSpec,
    digest,
)
from liblens.passages import make_passages
from liblens.verify import _saved_code

ROOT = Path(__file__).resolve().parents[1]
CASES = (
    ("scrapy", "tutorial", "Scrapy Tutorial", "scrapy startproject tutorial\n"),
    (
        "pymupdf",
        "basics",
        "The Basics",
        'import pymupdf\n\ndoc = pymupdf.open("a.pdf") # open a document\n',
    ),
    (
        "lancedb",
        "quickstart",
        "Quickstart",
        'import lancedb\n\nuri = "ex_lancedb"\ndb = lancedb.connect(uri)',
    ),
    (
        "spacy",
        "entities",
        "Linguistic Features",
        'import spacy\n\nnlp = spacy.load("en_core_web_sm")\n'
        'doc = nlp("Apple is looking at buying U.K. startup for $1 billion")\n\n'
        "for token in doc:\n"
        "    print(token.text, token.lemma_, token.pos_, token.tag_, token.dep_,\n"
        "            token.shape_, token.is_alpha, token.is_stop)\n",
    ),
)


def source(slug):
    return SourceSpec.model_validate(tomllib.loads((ROOT / "sources" / f"{slug}.toml").read_text()))


@pytest.fixture(params=CASES, ids=[case[0] for case in CASES])
def saved_document(request, monkeypatch):
    slug, key, title, expected_code = request.param
    spec = source(slug)
    page = next(page for page in spec.pages if page.key == key)
    body = (ROOT / "tests" / "fixtures" / f"{slug}.html").read_bytes()
    ref = ArtifactRef(sha256=digest(body), size=len(body))
    capture = CaptureRecord(
        id="a" * 64,
        run_id="saved-dom-fixture",
        page_key=key,
        requested_url=spec.page_url(page),
        final_url=spec.page_url(page),
        retrieved_at="2026-10-20T02:25:00+00:00",
        status=200,
        browser=BrowserEvidence(playwright_version="fixture", chromium_version="fixture"),
        artifacts=(
            ArtifactUse(artifact=ref, role="response", label="response", ordinal=0),
            ArtifactUse(artifact=ref, role="rendered", label="primary", ordinal=1),
        ),
    )

    def forbidden(*args, **kwargs):
        raise AssertionError("Saved-DOM extraction attempted network access")

    monkeypatch.setattr(socket, "socket", forbidden)
    monkeypatch.setattr(socket, "getaddrinfo", forbidden)
    transform = spec.transform.model_copy(update={"parser_version": version("beautifulsoup4")})
    document = extract_document(
        page, capture, {"primary": body}, spec.profile, transform, library_slug=slug
    )
    return spec, document, body, title, expected_code


def test_saved_dom_preserves_identity_and_code(saved_document):
    spec, document, body, title, expected_code = saved_document
    assert document.library_slug == spec.library.slug
    assert document.title == title
    assert document.source_url.startswith(spec.library.official_url)
    assert expected_code in [block.text for block in document.blocks if block.kind == "code"]
    assert all(block.source_sha256 == digest(body) for block in document.blocks)
    passages = make_passages(document, spec.transform)
    assert sum(passage.text.count(expected_code) for passage in passages) == 1
    assert all("Editable Code" not in passage.text for passage in passages)
    assert all("Binder" not in passage.text for passage in passages)
    assert all("" not in passage.text and "¶" not in passage.text for passage in passages)
    saved_code = _saved_code(body, spec.transform.version)
    assert expected_code in saved_code
    assert all(block.text in saved_code for block in document.blocks if block.kind == "code")


def test_saved_dom_article_is_unambiguous(saved_document):
    spec, _, body, _, _ = saved_document
    soup = BeautifulSoup(body, "html.parser")
    (article,) = soup.select(spec.profile.article_selector)
    assert article.h1 is not None
    assert article.pre is not None


@pytest.mark.parametrize("saved_document", [CASES[2]], indirect=True, ids=["lancedb"])
def test_lancedb_hidden_sdk_programs_stay_separate(saved_document):
    spec, document, _, _, _ = saved_document
    code = [block for block in document.blocks if block.kind == "code"]
    passages = make_passages(document, spec.transform)
    assert all(sum(passage.text.count(block.text) for passage in passages) == 1 for block in code)
    assert [block.variant for block in code] == [
        "Python (sync)",
        "Python (async)",
        "TypeScript",
        "Rust",
    ]
    assert code[1].text == (
        'import lancedb\n\nuri = "ex_lancedb"\nasync_db = await lancedb.connect_async(uri)\n'
    )
    assert code[2].text == (
        'import * as lancedb from "@lancedb/lancedb";\n\n'
        "async function connectExample(uri: string) {\n"
        "  const db = await lancedb.connect(uri);\n  return db;\n}\n"
    )
    assert code[3].text == (
        "use lancedb::connect;\n\nasync fn connect_example(uri: &str) {\n"
        "    let db = connect(uri).execute().await.unwrap();\n    let _ = db;\n}\n"
    )


@pytest.mark.parametrize("saved_document", [CASES[2]], indirect=True, ids=["lancedb"])
def test_lancedb_enterprise_section_exclusion_preserves_following_oss_content(saved_document):
    spec, document, body, _, _ = saved_document
    assert b"Connect to LanceDB Enterprise" in body
    text = "\n".join(passage.text for passage in make_passages(document, spec.transform))
    assert "Connect to LanceDB Enterprise" not in text
    assert "host_override" not in text
    assert "3. Create a new table" in [
        block.text for block in document.blocks if block.kind == "heading"
    ]
    assert "kingdom of Camelot" in text


@pytest.mark.parametrize("slug", [case[0] for case in CASES])
def test_inventory_is_bounded_attributed_and_confined(slug):
    spec = source(slug)
    assert spec.library.slug == slug
    assert spec.profile.name.startswith(f"{slug}-")
    assert spec.transform.version == "docs-v1"
    assert 4 <= len(spec.pages) <= 6
    assert spec.library.license_url.startswith("https://")
    assert "2026-10-20" in spec.library.license_evidence
    assert spec.library.attribution
    assert len({page.key for page in spec.pages}) == len(spec.pages)
    assert spec.profile.resource_origins == (
        "https://" + urlsplit(spec.library.official_url).netloc,
    )
    assert "/" not in spec.profile.resource_path_prefixes
    assert all(prefix.endswith("/") for prefix in spec.profile.resource_path_prefixes)
    robots = RobotFileParser()
    robots.parse(["User-agent: *", "Allow: /"])
    policies = {origin: robots for origin in spec.profile.resource_origins}
    for page in spec.pages:
        policy = _Policy(spec, page, policies)
        assert policy.permits(spec.page_url(page), document=True)
        assert not policy.permits(spec.library.official_url + "not-in-inventory", document=True)
        assert not policy.permits("https://example.org/tracker.js", document=False)
        assert not policy.permits(spec.library.official_url + "api/run", document=False)
        for origin in spec.profile.resource_origins:
            for prefix in spec.profile.resource_path_prefixes:
                assert policy.permits(origin + prefix + "theme.js", document=False)
                assert not policy.permits(
                    origin + prefix + "theme.js", document=False, method="POST"
                )
    if slug == "scrapy":
        assert spec.library.version == "2.19"
        assert "/en/2.19/" in spec.library.official_url
    else:
        assert spec.library.version == "rolling-2026-10-20"
        assert "rolling" in spec.library.description.lower()


@pytest.mark.parametrize("transform_version", ["airflow-v1", "docs-v1"])
def test_code_dom_normalization_is_version_gated(transform_version):
    body = html(
        '<pre><h4>Editable Code</h4><div class="cm-content" data-language="python">'
        '<div class="cm-line">first()</div><div class="cm-line"><br></div>'
        '<div class="cm-line">    second()</div><div class="cm-line"><br></div>'
        '</div><button>Run</button></pre>'
        '<div role="tabpanel" id="hidden" aria-label="Hidden" hidden>'
        '<div data-component-part="code-group-tab-content">\n\tthird()\r\n</div></div>'
    )
    transform = TRANSFORM.model_copy(update={"version": transform_version})
    document = extract(body, transform=transform)
    code = [block for block in document.blocks if block.kind == "code"]
    if transform_version == "docs-v1":
        assert [block.text for block in code] == ["first()\n\n    second()\n", "\n\tthird()\n"]
        assert code[0].language == "python"
        assert code[1].variant == "Hidden"
    else:
        assert [block.text for block in code] == ["Editable Codefirst()    second()Run"]
    assert all(block.text in _saved_code(body.encode(), transform_version) for block in code)


def test_code_tab_activation_merges_without_duplicates():
    body = html(
        '<div id="owned"><div role="tabpanel" id="python" aria-label="Python">'
        '<div data-component-part="code-group-tab-content"><pre>first()\n</pre></div></div>'
        '<div role="tabpanel" id="rust" aria-label="Rust" hidden>'
        '<div data-component-part="code-group-tab-content">second()\n</div></div></div>'
    )
    activated = body.replace(' hidden', '').replace('>second()\n</div>', '><pre>second()\n</pre></div>')
    interaction = Interaction(
        label="rust-click", control_selector="#tab", ready_selector="#rust", region_selector="#owned"
    )
    document = extract(
        body, variants={"rust-click": activated.encode()}, interactions=(interaction,),
        transform=TRANSFORM.model_copy(update={"version": "docs-v1"}),
    )
    code = [block for block in document.blocks if block.kind == "code"]
    assert [(block.text, block.variant) for block in code] == [("first()\n", "Python"), ("second()\n", "Rust")]


def test_lancedb_robots_disallowed_paths_are_not_resources():
    spec = source("lancedb")
    robots = RobotFileParser()
    robots.parse(["User-agent: *", "Disallow: /_next/", "Disallow: /cdn-cgi/"])
    origin = spec.profile.resource_origins[0]
    policy = _Policy(spec, spec.pages[0], {origin: robots})
    assert policy.permits(origin + "/mintlify-assets/_next/static/chunks/docs.js", document=False)
    assert not policy.permits(origin + "/_next/static/chunks/docs.js", document=False)
    assert not policy.permits(origin + "/cdn-cgi/challenge", document=False)


def test_required_capability_pages_are_present():
    assert {page.key for page in source("scrapy").pages} >= {
        "overview",
        "tutorial",
        "spiders",
        "selectors",
        "item-pipelines",
        "feed-exports",
    }
    assert {page.key for page in source("pymupdf").pages} >= {
        "overview",
        "tutorial",
        "basics",
        "text",
        "images",
        "license",
    }
    assert {page.key for page in source("lancedb").pages} >= {
        "overview",
        "quickstart",
        "tables",
        "vector-search",
        "filtering",
    }
    assert {page.key for page in source("spacy").pages} == {
        "spacy-101",
        "pipelines",
        "entities",
        "rule-matching",
    }
