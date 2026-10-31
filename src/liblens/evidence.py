"""Source evidence formatting shared by lexical and semantic retrieval."""

from __future__ import annotations

from urllib.parse import quote, urlsplit, urlunsplit

from liblens.models import Block, Document, Passage
from liblens.search import CodeSnippet


def _source_url(url: str, anchor: str | None) -> str:
    if not anchor:
        return url
    return urlunsplit(urlsplit(url)._replace(fragment=quote(anchor, safe="")))


def _code_snippets(
    blocks: tuple[Block, ...], url: str, anchor: str | None,
) -> tuple[CodeSnippet, ...]:
    snippets = []
    for block in blocks:
        source_anchor = block.anchor or anchor
        if block.kind == "code":
            snippets.append(CodeSnippet(
                text=block.text,
                language=block.language,
                variant=block.variant,
                source_sha256=block.source_sha256,
                source_url=_source_url(url, source_anchor),
            ))
        snippets.extend(_code_snippets(block.children, url, source_anchor))
    return tuple(snippets)


def evidence_fields(snapshot_id: str, document: Document, passage: Passage) -> dict[str, object]:
    """Preserve frozen text and nested code from this passage's original block range."""
    return {
        "snapshot_id": snapshot_id,
        "document_id": document.id,
        "passage_id": passage.id,
        "page_title": document.title,
        "heading_path": passage.heading_path,
        "text": passage.text,
        "display_content": passage.display_content,
        "source_url": _source_url(document.final_url, passage.source_anchor),
        "code_snippets": _code_snippets(
            document.blocks[passage.block_start:passage.block_end],
            document.final_url, passage.source_anchor,
        ),
    }
