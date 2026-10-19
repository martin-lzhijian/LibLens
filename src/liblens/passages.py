from __future__ import annotations

from html import escape

from liblens.models import Block, Document, Passage, TransformConfig, identify


def _render(block: Block, depth: int = 0) -> str:
    if block.kind == "code":
        label = f"[{block.variant}]\n" if block.variant else ""
        language = f" ({block.language})" if block.language else ""
        return f"{label}Code{language}\n{block.text}"
    if block.kind == "table":
        if block.children:
            rows = "\n".join(
                " | ".join(_render(cell, depth) for cell in row.children) for row in block.children
            )
        else:
            rows = "\n".join(" | ".join(row) for row in block.rows)
        label = f"[{block.variant}]\n" if block.variant else ""
        return label + "\n".join(part for part in (block.text, rows) if part)
    children = [_render(child, depth + (block.kind == "list")) for child in block.children]
    if (
        block.kind == "list"
        and block.children
        and all(child.kind == "list" for child in block.children)
    ):
        content = "\n".join("  " * depth + "- " + text for text in children)
    else:
        content = "\n".join(part for part in (block.text, *children) if part)
    if block.variant and block.kind != "code":
        content = f"[{block.variant}]\n{content}"
    return content


def make_passages(document: Document, transform: TransformConfig) -> tuple[Passage, ...]:
    passages: list[Passage] = []
    pending: list[Block] = []
    words = 0

    def flush() -> None:
        nonlocal words
        if not pending:
            return
        text = "\n\n".join(_render(block) for block in pending)
        display = escape(text, quote=False)
        first = pending[0]
        payload = {
            "heading_path": list(first.heading_path),
            "source_anchor": first.anchor,
            "block_start": first.ordinal,
            "block_end": pending[-1].ordinal + 1,
            "text": text,
            "display_content": display,
            "oversized": words > transform.target_words,
        }
        content_hash = identify("passage-content-v1", payload)
        ordinal = len(passages)
        passage_id = identify(
            "passage-v1",
            {
                "document_id": document.id,
                "ordinal": ordinal,
                "content_hash": content_hash,
                "transform": transform.model_dump(mode="json"),
            },
        )
        passages.append(
            Passage(
                id=passage_id,
                document_id=document.id,
                ordinal=ordinal,
                content_hash=content_hash,
                **payload,
            )
        )
        pending.clear()
        words = 0

    for index, block in enumerate(document.blocks):
        if block.ordinal != index:
            raise ValueError("Document block ordinals must be dense and ordered")
        if block.kind == "heading":
            flush()
            continue
        size = len(_render(block).split())
        if pending and (
            pending[0].heading_path != block.heading_path
            or pending[0].variant != block.variant
            or words + size > transform.target_words
        ):
            flush()
        pending.append(block)
        words += size
        if words > transform.target_words:
            flush()
    flush()
    return tuple(passages)
