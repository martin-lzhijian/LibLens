from importlib.metadata import version
from pathlib import Path

import pytest

from liblens.extract import extract_document
from liblens.models import (
    ArtifactRef,
    ArtifactUse,
    BrowserEvidence,
    CaptureRecord,
    ExtractionProfile,
    Interaction,
    PageSpec,
    TransformConfig,
    digest,
    identify,
    semantic_block,
)
from liblens.passages import make_passages

FIXTURES = Path(__file__).parent / "fixtures"
PROFILE = ExtractionProfile(
    article_selector='div.body[role="main"]',
    remove_selectors=(".search-modal", ".pager", ".headerlink"),
    resource_origins=(),
    resource_path_prefixes=(),
)
TRANSFORM = TransformConfig(parser_version=version("beautifulsoup4"), target_words=35)


def extract(body, *, variants=None, interactions=(), transform=TRANSFORM, capture_id="a" * 64):
    if isinstance(body, str):
        body = body.encode()
    rendered = {"primary": body, **(variants or {})}
    artifacts = [
        ArtifactUse(
            artifact=ArtifactRef(sha256=digest(body), size=len(body)),
            role="response",
            label="response",
            ordinal=0,
        )
    ]
    artifacts.extend(
        ArtifactUse(
            artifact=ArtifactRef(sha256=digest(data), size=len(data)),
            role="rendered" if label == "primary" else "variant",
            label=label,
            ordinal=index,
        )
        for index, (label, data) in enumerate(rendered.items(), 1)
    )
    page = PageSpec(
        key="tasks",
        path="core-concepts/tasks.html",
        purpose="Tasks",
        expected_markers=("Tasks",),
        interactions=interactions,
    )
    capture = CaptureRecord(
        id=capture_id,
        run_id="fixture",
        page_key="tasks",
        requested_url="https://airflow.apache.org/docs/apache-airflow/3.3.2/core-concepts/tasks.html",
        final_url="https://airflow.apache.org/docs/apache-airflow/3.3.2/core-concepts/tasks.html",
        retrieved_at="2026-10-19T00:00:00+00:00",
        status=200,
        browser=BrowserEvidence(playwright_version="fixture", chromium_version="fixture"),
        artifacts=tuple(artifacts),
    )
    return extract_document(page, capture, rendered, PROFILE, transform, library_slug="airflow")


def descendants(blocks):
    for block in blocks:
        yield block
        yield from descendants(block.children)


def html(content):
    return (
        f'<div class="body" role="main"><section id="tasks"><h1>Tasks</h1>{content}</section></div>'
    )


def test_airflow_structure_content_and_provenance():
    body = (FIXTURES / "airflow.html").read_bytes()
    doc = extract(body)
    assert doc.title == "Tasks"
    prose = next(block for block in doc.blocks if "Unicode" in block.text)
    assert "café, Δ, 中文" in prose.text
    assert prose.links[0].text == "dependencies"
    assert (
        prose.links[0].url
        == "https://airflow.apache.org/docs/apache-airflow/3.3.2/core-concepts/dags.html#task-dependencies"
    )
    assert prose.anchor == "tasks"
    code = next(block for block in doc.blocks if block.kind == "code")
    assert code.text == 'def execute():\n    message = "hello"\n    return message\n'
    assert code.language == "python"
    assert code.heading_path == ("Tasks", "Relationships")
    assert code.anchor == "relationships"
    listing = next(block for block in doc.blocks if block.kind == "list")
    assert listing.children[0].children[0].text == "First task"
    assert listing.children[0].children[1].kind == "list"
    assert listing.children[0].children[1].children[0].children[0].text == "Nested detail"
    assert listing.children[1].children[0].text == "Second task"
    note = next(block for block in doc.blocks if block.kind == "admonition")
    assert note.text == "Note"
    assert note.children[0].text == "Retries are bounded."
    table = next(block for block in doc.blocks if block.kind == "table")
    assert table.rows == (("State", "Meaning"), ("queued", "Waiting"), ("success", "Finished"))
    definition = next(block for block in doc.blocks if block.kind == "definition")
    entry = definition.children[0]
    assert entry.text == "execute(value: str) → str"
    assert entry.anchor == "execute"
    assert entry.children[0].text == "Execute one value."
    assert entry.children[1].children[0].text == "Parameters"
    assert entry.children[1].children[0].children[0].text == "value: input text"
    assert doc.blocks[-1].text == "This sibling section must not be dropped."
    assert doc.blocks[-1].heading_path == ("Tasks", "Sibling section")
    assert doc.blocks[-1].anchor == "sibling"
    assert all(block.source_sha256 == digest(body) for block in descendants(doc.blocks))
    assert [block.ordinal for block in doc.blocks] == list(range(len(doc.blocks)))
    rendered = "\n".join(passage.text for passage in make_passages(doc, TRANSFORM))
    for marker in (
        "Nested detail",
        "Retries are bounded.",
        "Execute one value.",
        "value: input text",
        "First task",
    ):
        assert rendered.count(marker) == 1
    for marker in ("GLOBAL NAVIGATION", "SEARCH CHROME", "NEXT PAGE", "FOOTER", "¶"):
        assert marker not in rendered


def test_hidden_tabs_are_separate_labelled_programs():
    doc = extract((FIXTURES / "airflow-tabs.html").read_bytes())
    code = [block for block in doc.blocks if block.kind == "code"]
    assert [(block.language, block.variant) for block in code] == [
        ("python", "Python"),
        ("bash", "Shell"),
    ]
    assert code[0].text == "def task():\n    return 42\n"
    assert code[1].text == "printf '%s\\n' \"42\"\n"
    assert code[0].anchor == "python-panel"
    assert code[1].anchor == "shell-panel"
    passages = make_passages(doc, TRANSFORM)
    assert any("[Python]" in passage.text for passage in passages)
    assert any("[Shell]" in passage.text for passage in passages)
    assert not any("def task" in passage.text and "printf" in passage.text for passage in passages)
    assert sum(passage.text.count("Shared introduction.") for passage in passages) == 1


def test_repeat_processing_and_contract_identity():
    body = (FIXTURES / "airflow.html").read_bytes()
    first, second = extract(body), extract(body)
    assert first == second
    assert make_passages(first, TRANSFORM) == make_passages(second, TRANSFORM)
    assert first.content_hash == identify(
        "document-content-v1",
        {"title": first.title, "blocks": [semantic_block(block) for block in first.blocks]},
    )
    assert first.id == identify(
        "document-v1",
        {
            "library": "airflow",
            "page": "tasks",
            "url": first.final_url,
            "content_hash": first.content_hash,
            "transform": TRANSFORM.model_dump(mode="json"),
        },
    )
    noisy = body.replace(b"NEXT PAGE MUST NOT SURVIVE", b"Changed timestamp 2027")
    third = extract(noisy, capture_id="b" * 64)
    assert third.capture_id != first.capture_id
    assert third.blocks[0].source_sha256 != first.blocks[0].source_sha256
    assert third.content_hash == first.content_hash
    assert third.id == first.id
    assert make_passages(third, TRANSFORM) == make_passages(first, TRANSFORM)
    changed = extract(body.replace(b"Retries are bounded.", b"Retries are configurable."))
    assert changed.id != first.id
    other_transform = TRANSFORM.model_copy(update={"target_words": 10})
    assert extract(body, transform=other_transform).id != first.id


def test_every_nonheading_block_is_covered_once_and_oversized_is_intact():
    code = "def big():\n" + "".join(f'    step_{i} = "keep this exact text"\n' for i in range(100))
    paragraph = " ".join(f"word{i}" for i in range(100))
    doc = extract(
        html(
            f'<p>Before.</p><pre>{code}</pre><h2 id="more">More</h2><p>{paragraph}</p><p>After.</p>'
        )
    )
    passages = make_passages(doc, TRANSFORM)
    coverage = [
        index for passage in passages for index in range(passage.block_start, passage.block_end)
    ]
    assert coverage == [block.ordinal for block in doc.blocks if block.kind != "heading"]
    code_passage = next(passage for passage in passages if "def big" in passage.text)
    assert code in code_passage.text
    assert code_passage.oversized
    assert code_passage.block_end - code_passage.block_start == 1
    prose_passage = next(passage for passage in passages if "word0" in passage.text)
    assert paragraph == prose_passage.text
    assert prose_passage.oversized
    assert passages[-1].text == "After."
    assert [passage.ordinal for passage in passages] == list(range(len(passages)))


def test_legitimate_repetition_survives_and_no_synthetic_anchors():
    doc = extract(
        '<div class="body" role="main"><h1>Tasks</h1><p>Repeat.</p><h2>Next</h2><p>Repeat.</p></div>'
    )
    assert [block.text for block in doc.blocks].count("Repeat.") == 2
    assert all(block.anchor is None for block in doc.blocks)
    passages = make_passages(doc, TRANSFORM)
    assert len(passages) == 2
    assert all(passage.text == "Repeat." for passage in passages)
    assert passages[0].id != passages[1].id


def test_interaction_owned_region_merges_shared_content():
    body = html(
        '<p>Outside before.</p><div id="owned"><p>Shared region intro.</p><pre>first()</pre><p>Shared region end.</p></div><p>Outside after.</p>'
    )
    variant = body.replace("first()", "second()").replace("Outside before.", "Unrelated mutation.")
    interaction = Interaction(
        label="second",
        control_selector="#switch",
        ready_selector="#owned",
        region_selector="#owned",
    )
    doc = extract(body, variants={"second": variant.encode()}, interactions=(interaction,))
    texts = [block.text for block in doc.blocks]
    assert texts.count("Outside before.") == 1
    assert texts.count("Shared region intro.") == 1
    assert texts.count("Shared region end.") == 1
    assert texts.count("Outside after.") == 1
    assert "Unrelated mutation." not in texts
    code = [block for block in doc.blocks if block.kind == "code"]
    assert [(block.text, block.variant) for block in code] == [
        ("first()", "primary"),
        ("second()", "second"),
    ]
    assert code[0].source_sha256 == digest(body.encode())
    assert code[1].source_sha256 == digest(variant.encode())


def test_interaction_preserves_primary_hidden_panels_without_duplication():
    body = (FIXTURES / "airflow-tabs.html").read_bytes()
    variant = body.replace(b'aria-selected="false"', b'aria-selected="true"').replace(
        b" hidden", b""
    )
    interaction = Interaction(
        label="shell-click",
        control_selector="#shell-tab",
        ready_selector="#shell-panel",
        region_selector=".sphinx-tabs",
    )
    doc = extract(body, variants={"shell-click": variant}, interactions=(interaction,))
    assert len([block for block in doc.blocks if block.kind == "code"]) == 2
    assert [block.text for block in doc.blocks].count("Shared conclusion.") == 1


def test_nested_code_links_and_safe_display():
    body = html(
        '<ul><li><p>A <a href="../start.html">guide</a>.</p><pre class="language-python">\n\tif x &lt; 2:\r\n\t\tprint("中文")\r\n</pre></li></ul><p>&lt;script&gt;alert(1)&lt;/script&gt;</p>'
    )
    doc = extract(body)
    blocks = list(descendants(doc.blocks))
    code = next(block for block in blocks if block.kind == "code")
    assert code.text == '\n\tif x < 2:\n\t\tprint("中文")\n'
    assert code.language == "python"
    link = next(block for block in blocks if block.links).links[0]
    assert link.url.endswith("/3.3.2/start.html")
    passages = make_passages(doc, TRANSFORM)
    assert sum(passage.text.count('print("中文")') for passage in passages) == 1
    assert "&lt;script&gt;alert(1)&lt;/script&gt;" in passages[-1].display_content
    assert "<script>" not in passages[-1].display_content


@pytest.mark.parametrize(
    "body", [html(""), "<div>No article.</div>", html("<h2>Empty section</h2>")]
)
def test_invalid_or_empty_articles_fail(body):
    with pytest.raises(ValueError):
        extract(body)


def test_missing_ambiguous_or_overlapping_regions_fail():
    interaction = Interaction(
        label="second", control_selector="#x", ready_selector="#owned", region_selector="#owned"
    )
    with pytest.raises(ValueError):
        extract(
            html("<p>Text.</p>"),
            variants={"second": html("<p>Text.</p>").encode()},
            interactions=(interaction,),
        )
    body = html('<div id="owned"><p>One.</p></div><div id="owned"><p>Two.</p></div>')
    with pytest.raises(ValueError):
        extract(body, variants={"second": body.encode()}, interactions=(interaction,))
    body = html('<div id="owned"><div id="inner"><p>Text.</p></div></div>')
    inner = interaction.model_copy(update={"label": "third", "region_selector": "#inner"})
    with pytest.raises(ValueError):
        extract(
            body,
            variants={"second": body.encode(), "third": body.encode()},
            interactions=(interaction, inner),
        )


def test_owned_region_insertions_keep_shared_tail_at_original_position():
    body = html(
        '<div id="owned"><p>Region introduction.</p><pre>first()</pre><p>Shared tail.</p></div><p>Following section.</p>'
    )
    variant = body.replace(
        "<pre>first()</pre>", "<pre>second()</pre><p>Extra variant explanation.</p>"
    )
    interaction = Interaction(
        label="second",
        control_selector="#switch",
        ready_selector="#owned",
        region_selector="#owned",
    )
    doc = extract(body, variants={"second": variant.encode()}, interactions=(interaction,))
    assert [block.text for block in doc.blocks] == [
        "Tasks",
        "Region introduction.",
        "first()",
        "second()",
        "Extra variant explanation.",
        "Shared tail.",
        "Following section.",
    ]


def test_lazy_panel_inserted_before_shared_group_tail():
    body = html(
        '<div id="owned"><button role="tab" aria-controls="one">One</button><div role="tabpanel" id="one"><pre>first()</pre></div><p>Group tail.</p></div>'
    )
    variant = body.replace(
        "<p>Group tail.</p>",
        '<button role="tab" aria-controls="two">Two</button><div role="tabpanel" id="two" aria-label="Two"><pre>second()</pre></div><p>Group tail.</p>',
    )
    interaction = Interaction(
        label="second", control_selector="#switch", ready_selector="#two", region_selector="#owned"
    )
    doc = extract(body, variants={"second": variant.encode()}, interactions=(interaction,))
    assert [block.text for block in doc.blocks] == ["Tasks", "first()", "second()", "Group tail."]
    assert [block.variant for block in doc.blocks if block.kind == "code"] == ["One", "Two"]


def test_inline_list_links_line_breaks_and_heading_anchor():
    doc = extract(
        html(
            '<h2 id="details">Details</h2><ul><li>Read <a href="dags.html">Dags</a> before <strong>running</strong>.</li></ul><p>First<br>second.</p>'
        )
    )
    listing = next(block for block in doc.blocks if block.kind == "list")
    assert listing.anchor == "details"
    item = listing.children[0].children[0]
    assert item.text == "Read Dags before running."
    assert item.links[0].text == "Dags"
    assert doc.blocks[-1].text == "First second."
    assert doc.blocks[-1].anchor == "details"


def test_sphinx_design_hidden_panels_without_ids():
    doc = extract(
        html(
            '<div class="sd-tab-set"><input id="py" type="radio"><label class="sd-tab-label" for="py">Python</label><div class="sd-tab-content"><pre>first()</pre></div><input id="sh" type="radio"><label class="sd-tab-label" for="sh">Shell</label><div class="sd-tab-content" hidden><pre>second()</pre></div></div>'
        )
    )
    assert [block.variant for block in doc.blocks if block.kind == "code"] == ["Python", "Shell"]
    assert all(block.anchor == "tasks" for block in doc.blocks)


def test_nested_table_content_caption_and_oversized_retention():
    code = "\n".join(f"    row_{index} = value" for index in range(50))
    doc = extract(
        html(
            f'<table><caption>State reference</caption><tr><th>Name</th><th>Example</th></tr><tr><td><a href="dags.html">Dags</a><ul><li>Nested cell item</li></ul></td><td><pre>{code}</pre></td></tr></table>'
        )
    )
    table = next(block for block in doc.blocks if block.kind == "table")
    assert table.text == "State reference"
    assert table.rows[0] == ("Name", "Example")
    assert next(block for block in descendants(table.children) if block.kind == "code").text == code
    assert (
        next(block for block in descendants(table.children) if block.links).links[0].text == "Dags"
    )
    (passage,) = make_passages(doc, TRANSFORM)
    assert passage.oversized
    assert passage.text.count("State reference") == 1
    assert passage.text.count("Nested cell item") == 1
    assert code in passage.text


def test_extraction_and_passages_do_not_access_network(monkeypatch):
    import socket

    def forbidden(*args, **kwargs):
        raise AssertionError("Offline extraction attempted network access")

    monkeypatch.setattr(socket, "socket", forbidden)
    monkeypatch.setattr(socket, "getaddrinfo", forbidden)
    doc = extract((FIXTURES / "airflow.html").read_bytes())
    assert "This sibling section must not be dropped." in make_passages(doc, TRANSFORM)[-1].text


def test_duplicate_panel_ids_and_missing_interaction_marker_fail():
    body = html(
        '<div role="tabpanel" id="duplicate"><p>First.</p></div><div role="tabpanel" id="duplicate"><p>Second.</p></div>'
    )
    with pytest.raises(ValueError):
        extract(body)
    body = html('<div id="owned"><p>Original.</p></div>')
    interaction = Interaction(
        label="second",
        control_selector="#switch",
        ready_selector="#owned",
        region_selector="#owned",
        expected_markers=("Required lazy example",),
    )
    with pytest.raises(ValueError):
        extract(body, variants={"second": body.encode()}, interactions=(interaction,))


def test_parser_drift_and_variant_inventory_fail():
    with pytest.raises(ValueError):
        extract(
            html("<p>Text.</p>"), transform=TRANSFORM.model_copy(update={"parser_version": "0.0"})
        )
    with pytest.raises(ValueError):
        extract(html("<p>Text.</p>"), variants={"unexpected": b"other"})
