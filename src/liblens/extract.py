from __future__ import annotations

from collections.abc import Iterable
from dataclasses import dataclass, field
from difflib import SequenceMatcher
from importlib.metadata import version
from urllib.parse import urljoin

from bs4 import BeautifulSoup, Comment, NavigableString, Tag

from liblens.models import (
    Block,
    CaptureRecord,
    Document,
    ExtractionProfile,
    Link,
    PageSpec,
    TransformConfig,
    canonical,
    digest,
    identify,
    semantic_block,
)

_SKIP_SELECTOR = "script, style, noscript, nav, footer, .headerlink, .copybtn"
_HEADINGS = {f"h{level}": level for level in range(1, 7)}


def _prose(value: str) -> str:
    return " ".join(value.split())


def _text(node: Tag) -> str:
    return _prose(
        "".join(
            "\n" if isinstance(child, Tag) and child.name == "br" else str(child)
            for child in node.descendants
            if (isinstance(child, NavigableString) and not isinstance(child, Comment))
            or (isinstance(child, Tag) and child.name == "br")
        )
    )


def _article(body: bytes, profile: ExtractionProfile, transform: TransformConfig) -> Tag:
    soup = BeautifulSoup(body.decode("utf-8"), "html.parser")
    matches = soup.select(profile.article_selector)
    if len(matches) != 1:
        raise ValueError("Expected exactly one article container")
    article = matches[0]
    panel_ids = [
        panel["id"]
        for panel in article.select('[role="tabpanel"], .sphinx-tabs-panel, .sd-tab-content')
        if panel.get("id")
    ]
    if len(panel_ids) != len(set(panel_ids)):
        raise ValueError("Ambiguous duplicate tab panel identity")
    for selector in (*profile.remove_selectors, _SKIP_SELECTOR):
        for node in article.select(selector):
            node.decompose()
    if transform.version == "docs-v1":
        for content in article.select('[data-component-part="code-group-tab-content"]'):
            if content.find("pre") is None:
                code = soup.new_tag("pre")
                for child in list(content.contents):
                    code.append(child.extract())
                content.append(code)
        for editor in article.select(".cm-content"):
            lines = editor.select(".cm-line")
            if not lines:
                continue
            text = "\n".join(line.get_text() for line in lines)
            code = editor.find_parent("pre") or editor
            language = editor.get("data-language")
            code.name = "pre"
            code.clear()
            code.append(text)
            if language:
                code["data-language"] = language
    return article


def _anchor(node: Tag) -> str | None:
    for parent in (node, *node.parents):
        if isinstance(parent, Tag) and parent.get("id"):
            return str(parent["id"])
    return None


def _language(node: Tag) -> str | None:
    code = node.find("code", recursive=False)
    for parent in ((code,) if code else ()) + (node, *node.parents):
        if not isinstance(parent, Tag):
            continue
        for name in parent.get("class", []):
            for prefix in ("language-", "highlight-"):
                if name.startswith(prefix) and name != "highlight-default":
                    return name[len(prefix) :]
        if parent.get("data-language"):
            return str(parent["data-language"])
    return None


def _links(node: Tag, url: str, recursive: bool = True) -> tuple[Link, ...]:
    return tuple(
        Link(text=_text(link), url=urljoin(url, str(link["href"])))
        for link in node.find_all("a", href=True, recursive=recursive)
    )


def _renumber(blocks: Iterable[Block]) -> tuple[Block, ...]:
    return tuple(
        block.model_copy(update={"ordinal": index, "children": _renumber(block.children)})
        for index, block in enumerate(blocks)
    )


def _comparison(block: Block) -> dict:
    value = semantic_block(block)
    value.pop("ordinal")
    value.pop("variant")
    return value


@dataclass
class _Reader:
    url: str
    source: str
    labels: dict[str, str]
    headings: list[tuple[int, str]] = field(default_factory=list)
    regions: dict[int, list[tuple[str, Tag, str]]] = field(default_factory=dict)
    heading_anchor: str | None = None
    heading_container_anchor: str | None = None

    def block(self, kind: str, node: Tag, text: str = "", **values) -> Block:
        anchor = _anchor(node)
        if not node.get("id") and anchor == self.heading_container_anchor:
            anchor = self.heading_anchor or anchor
        return Block(
            kind=kind,
            ordinal=0,
            text=text,
            heading_path=tuple(title for _, title in self.headings),
            anchor=anchor,
            source_sha256=self.source,
            **values,
        )

    def walk(self, nodes: Iterable, variant: str | None = None) -> list[Block]:
        result: list[Block] = []
        pending: list[str] = []
        pending_links: list[Link] = []
        owner: Tag | None = None

        def flush() -> None:
            text = _prose("".join(pending))
            if text and owner is not None:
                result.append(
                    self.block(
                        "paragraph", owner, text, links=tuple(pending_links), variant=variant
                    )
                )
            pending.clear()
            pending_links.clear()

        for node in nodes:
            if isinstance(node, Comment):
                continue
            if isinstance(node, NavigableString):
                pending.append(str(node))
                owner = node.parent
                continue
            if not isinstance(node, Tag):
                continue
            if node.name in ("a", "span", "em", "strong", "code", "b", "i", "br"):
                pending.append("\n" if node.name == "br" else node.get_text())
                owner = node.parent
                if node.name == "a" and node.get("href"):
                    pending_links.append(
                        Link(text=_text(node), url=urljoin(self.url, str(node["href"])))
                    )
                pending_links.extend(_links(node, self.url))
                continue
            flush()
            if id(node) in self.regions:
                result.extend(self.region(node, variant))
                continue
            classes = node.get("class", [])
            panel = node.get("role") == "tabpanel" or any(
                name in classes for name in ("sphinx-tabs-panel", "sd-tab-content")
            )
            if panel:
                label = self.labels.get(str(node.get("id")), node.get("data-label"))
                if not label:
                    control_ids = str(node.get("aria-labelledby", "")).split()
                    controls = [node.find_parent().find(id=key) for key in control_ids]
                    label = " ".join(_text(control) for control in controls if control)
                if not label and "sd-tab-content" in classes:
                    control = node.find_previous_sibling("label")
                    label = _text(control) if control else None
                if not label:
                    label = node.get("aria-label") or node.get("id")
                if not label:
                    raise ValueError("Tab panel has no stable identity or label")
                reader = _Reader(
                    self.url,
                    self.source,
                    self.labels,
                    self.headings.copy(),
                    self.regions,
                    self.heading_anchor,
                    self.heading_container_anchor,
                )
                result.extend(reader.walk(node.children, str(label)))
            elif node.name in _HEADINGS:
                level = _HEADINGS[node.name]
                title = _text(node)
                while self.headings and self.headings[-1][0] >= level:
                    self.headings.pop()
                self.headings.append((level, title))
                self.heading_anchor = _anchor(node)
                self.heading_container_anchor = _anchor(node.parent)
                result.append(self.block("heading", node, title, variant=variant))
            elif node.name == "pre":
                text = node.get_text().replace("\r\n", "\n").replace("\r", "\n")
                if text:
                    result.append(
                        self.block("code", node, text, language=_language(node), variant=variant)
                    )
            elif node.name in ("ul", "ol"):
                items = []
                for item in node.find_all("li", recursive=False):
                    children = self.walk(item.children, variant)
                    items.append(
                        self.block("list", item, children=tuple(children), variant=variant)
                    )
                if items:
                    result.append(self.block("list", node, children=tuple(items), variant=variant))
            elif node.name == "table":
                rows = []
                children = []
                caption = node.find("caption", recursive=False)
                for row in node.find_all("tr"):
                    if row.find_parent("table") is not node:
                        continue
                    cells = row.find_all(["td", "th"], recursive=False)
                    rows.append(tuple(_text(cell) for cell in cells))
                    cell_blocks = tuple(
                        self.block(
                            "paragraph",
                            cell,
                            children=tuple(self.walk(cell.children, variant)),
                            variant=variant,
                        )
                        for cell in cells
                    )
                    children.append(self.block("list", row, children=cell_blocks, variant=variant))
                if rows:
                    result.append(
                        self.block(
                            "table",
                            node,
                            _text(caption) if caption else "",
                            links=_links(caption, self.url) if caption else (),
                            rows=tuple(rows),
                            children=tuple(children),
                            variant=variant,
                        )
                    )
            elif node.name == "dl":
                entries: list[Block] = []
                for child in node.children:
                    if not isinstance(child, Tag):
                        continue
                    if child.name == "dt":
                        entries.append(
                            self.block(
                                "definition",
                                child,
                                _text(child),
                                links=_links(child, self.url),
                                variant=variant,
                            )
                        )
                    elif child.name == "dd":
                        content = self.walk(child.children, variant)
                        if entries:
                            last = entries[-1]
                            entries[-1] = last.model_copy(
                                update={"children": last.children + tuple(content)}
                            )
                        else:
                            entries.extend(content)
                if entries:
                    result.append(
                        self.block("definition", node, children=tuple(entries), variant=variant)
                    )
            elif "admonition" in classes or node.name == "aside":
                title = node.find(class_="admonition-title", recursive=False)
                content = self.walk(
                    (child for child in node.children if child is not title), variant
                )
                result.append(
                    self.block(
                        "admonition",
                        node,
                        _text(title) if title else "",
                        children=tuple(content),
                        variant=variant,
                    )
                )
            elif node.name in ("p", "dt", "summary", "caption"):
                text = _text(node)
                if text:
                    result.append(
                        self.block(
                            "paragraph", node, text, links=_links(node, self.url), variant=variant
                        )
                    )
            elif node.name in ("button", "input", "label"):
                continue
            else:
                result.extend(self.walk(node.children, variant))
        flush()
        return result

    def region(self, node: Tag, variant: str | None) -> list[Block]:
        snapshots = [(None, node, self.source), *self.regions[id(node)]]
        groups = []
        heading_state = None
        for label, region, source in snapshots:
            reader = _Reader(
                self.url,
                source,
                self.labels,
                self.headings.copy(),
                heading_anchor=self.heading_anchor,
                heading_container_anchor=self.heading_container_anchor,
            )
            groups.append((label, reader.walk([region], variant)))
            if label is None:
                heading_state = (
                    reader.headings,
                    reader.heading_anchor,
                    reader.heading_container_anchor,
                )
        self.headings, self.heading_anchor, self.heading_container_anchor = heading_state
        primary = groups[0][1]
        if any(block.variant is not None for _, blocks in groups for block in blocks):
            merged = list(primary)
            for _, blocks in groups[1:]:
                keys = dict.fromkeys(
                    (block.variant, block.anchor) for block in blocks if block.variant is not None
                )
                for key in keys:
                    incoming = [block for block in blocks if (block.variant, block.anchor) == key]
                    positions = [
                        index
                        for index, block in enumerate(merged)
                        if (block.variant, block.anchor) == key
                    ]
                    if positions:
                        if [_comparison(merged[index]) for index in positions] == [
                            _comparison(block) for block in incoming
                        ]:
                            continue
                        start = positions[0]
                        merged = [
                            block for index, block in enumerate(merged) if index not in positions
                        ]
                    else:
                        following = blocks[blocks.index(incoming[-1]) + 1 :]
                        start = next(
                            (
                                index
                                for candidate in following
                                for index, existing in enumerate(merged)
                                if _comparison(existing) == _comparison(candidate)
                            ),
                            len(merged),
                        )
                    merged[start:start] = incoming
            return merged
        alternatives = [[block] for block in primary]
        insertions: list[list[Block]] = [[] for _ in range(len(primary) + 1)]
        for label, blocks in groups[1:]:
            matcher = SequenceMatcher(
                a=[canonical(_comparison(block)) for block in primary],
                b=[canonical(_comparison(block)) for block in blocks],
                autojunk=False,
            )
            for operation, start, end, other_start, other_end in matcher.get_opcodes():
                if operation == "equal":
                    continue
                incoming = [_with_variant(block, label) for block in blocks[other_start:other_end]]
                if start == end:
                    insertions[start].extend(incoming)
                else:
                    for index in range(start, end):
                        alternatives[index][0] = _with_variant(
                            alternatives[index][0], variant or "primary"
                        )
                    alternatives[end - 1].extend(incoming)
        merged = []
        for index, choices in enumerate(alternatives):
            merged.extend(insertions[index])
            merged.extend(choices)
        merged.extend(insertions[-1])
        return merged


def _with_variant(block: Block, label: str) -> Block:
    return block.model_copy(
        update={
            "variant": label,
            "children": tuple(_with_variant(child, label) for child in block.children),
        }
    )


def extract_document(
    page: PageSpec,
    capture: CaptureRecord,
    rendered: dict[str, bytes],
    profile: ExtractionProfile,
    transform: TransformConfig,
    *,
    library_slug: str,
) -> Document:
    if transform.parser_version and transform.parser_version != version("beautifulsoup4"):
        raise ValueError("Parser version does not match the frozen transform")
    if page.key != capture.page_key:
        raise ValueError("Capture does not belong to this page")
    expected = {"primary", *(interaction.label for interaction in page.interactions)}
    if len(expected) != len(page.interactions) + 1 or set(rendered) != expected:
        raise ValueError("Rendered variant labels do not match page interactions")
    artifacts = {
        artifact.label: artifact
        for artifact in capture.artifacts
        if artifact.role in ("rendered", "variant")
    }
    if set(artifacts) != expected:
        raise ValueError("Capture artifact labels do not match rendered inputs")
    for label, body in rendered.items():
        if (
            digest(body) != artifacts[label].artifact.sha256
            or len(body) != artifacts[label].artifact.size
        ):
            raise ValueError("Rendered bytes do not match capture artifact")
    primary = _article(rendered["primary"], profile, transform)
    original = BeautifulSoup(rendered["primary"].decode("utf-8"), "html.parser")
    labels = {}
    for body in rendered.values():
        dom = BeautifulSoup(body.decode("utf-8"), "html.parser")
        for control in dom.select('[role="tab"][aria-controls]'):
            key = str(control["aria-controls"])
            label = _text(control)
            if key in labels and labels[key] != label:
                raise ValueError("Conflicting tab labels across saved DOMs")
            labels[key] = label
    reader = _Reader(capture.final_url, digest(rendered["primary"]), labels)
    for interaction in page.interactions:
        matches = primary.select(interaction.region_selector)
        variant_article = _article(rendered[interaction.label], profile, transform)
        variants = variant_article.select(interaction.region_selector)
        if any(marker not in _text(variant_article) for marker in interaction.expected_markers):
            raise ValueError("Required interaction marker is absent from saved DOM")
        if len(matches) != 1 or len(variants) != 1:
            raise ValueError("Interaction region must match exactly once in each article")
        region = matches[0]
        if any(id(parent) in reader.regions for parent in region.parents) or any(
            id(child) in reader.regions for child in region.descendants if isinstance(child, Tag)
        ):
            raise ValueError("Interaction regions must not overlap")
        reader.regions.setdefault(id(region), []).append(
            (interaction.label, variants[0], digest(rendered[interaction.label]))
        )
    blocks = _renumber(reader.walk(primary.children))
    if not any(block.kind != "heading" for block in blocks):
        raise ValueError("Article contains no meaningful content")
    title = next((block.text for block in blocks if block.kind == "heading"), "")
    if not title:
        title_tag = original.find("title")
        title = _text(title_tag) if title_tag else page.key
    content_hash = identify(
        "document-content-v1",
        {"title": title, "blocks": [semantic_block(block) for block in blocks]},
    )
    document_id = identify(
        "document-v1",
        {
            "library": library_slug,
            "page": page.key,
            "url": capture.final_url,
            "content_hash": content_hash,
            "transform": transform.model_dump(mode="json"),
        },
    )
    return Document(
        id=document_id,
        library_slug=library_slug,
        page_key=page.key,
        capture_id=capture.id,
        source_url=capture.requested_url,
        final_url=capture.final_url,
        title=title,
        blocks=blocks,
        content_hash=content_hash,
    )
