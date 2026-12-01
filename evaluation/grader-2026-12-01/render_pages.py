"""Fetch checksum-pinned source inputs and verify the released HTML evidence pages."""

import hashlib
import html
import io
import json
import re
import subprocess
import tarfile
import textwrap
from pathlib import Path

import httpx
from bs4 import BeautifulSoup, Comment

ROOT = Path(__file__).resolve().parent
ORIGINAL_TITLES = {
    "nltk": "Tokenize maintenance notes and count adjacent words",
    "psycopg": "Store and query instrument readings in PostgreSQL",
    "pymupdf": "Extract PDF text, render a clip, and inspect tables",
}
TEXT_TAGS = set(
    "p pre code ul ol li h1 h2 h3 h4 h5 h6 strong em table thead tbody tr td th blockquote br dl dt dd".split()
)


def render(text, fmt):
    if fmt == "python":
        return "<pre><code>" + html.escape(text) + "</code></pre>"
    text = re.sub(
        r"<(CodeExample|CliInvocationExample|img|iframe)\b[^>]*?/?>", "", text, flags=re.S | re.I
    )
    text = re.sub(
        r"^\s*\.\. (image|figure|include|literalinclude|raw|toctree)::[^\n]*(?:\n(?:[ \t]+[^\n]*|$))*",
        "",
        text,
        flags=re.M,
    )
    text = re.sub(r"(?m)^([ \t]*)```\{(?:doctest|code-block)\}[^\n]*", r"\1```python", text)
    text = re.sub(r'(?m)^(#+ .+?) \{id="[^\n]+?"\}\s*$', r"\1", text)
    result = subprocess.run(
        ["pandoc", "--sandbox", "--from", fmt, "--to", "html5", "--no-highlight", "--wrap=none"],
        input=text,
        text=True,
        capture_output=True,
        check=True,
    )
    soup = BeautifulSoup(result.stdout, "html.parser")
    for comment in soup.find_all(string=lambda node: isinstance(node, Comment)):
        comment.extract()
    for tag in soup.find_all(
        "script style img iframe svg video audio object embed input button form".split()
    ):
        tag.decompose()
    for tag in soup.find_all(True):
        if tag.name not in TEXT_TAGS:
            tag.unwrap()
        else:
            tag.attrs = {}
            if tag.name == "h1":
                tag.name = "h2"
    for tag in soup.find_all(["p", "li", "pre", "h2", "h3"]):
        if not tag.get_text(strip=True):
            tag.decompose()
    return str(soup)


def origin_text(origin):
    source = origin["source"]
    if origin["kind"] == "original":
        data = (ROOT / source).read_bytes()
    else:
        url = source.replace("https://github.com/", "https://raw.githubusercontent.com/").replace(
            "/blob/", "/"
        )
        response = httpx.get(url, timeout=60, follow_redirects=True)
        response.raise_for_status()
        data = response.content
        if "archive_member" in origin:
            with tarfile.open(fileobj=io.BytesIO(data)) as archive:
                data = archive.extractfile(origin["archive_member"]).read()
    if hashlib.sha256(data).hexdigest() != origin["sha256"]:
        raise ValueError(f"Input changed: {source}")
    return data.decode()


def make_page(row):
    blocks, links = [], []
    slug = row["library"]
    for origin in row["origins"]:
        url = origin["source"]
        text = origin_text(origin)
        links.append(html.escape(origin.get("reference", url), quote=True))
        if url.endswith(".ipynb"):
            for cell in json.loads(text)["cells"]:
                content = "".join(cell["source"])
                if cell["cell_type"] == "code":
                    blocks.append(render(content, "python"))
                elif cell["cell_type"] == "markdown":
                    blocks.append(render(content, "gfm"))
        elif origin["kind"] == "original":
            blocks.append(render(text, "gfm"))
        else:
            fmt = (
                "rst"
                if url.endswith(".rst") or "archive_member" in origin
                else ("python" if url.endswith(".py") else "gfm")
            )
            lines = text.splitlines()
            for start, end in origin["lines"]:
                snippet = "\n".join(lines[start - 1 : end])
                blocks.append(
                    render(textwrap.dedent(snippet) if slug == "prefect" else snippet, fmt)
                )
    soup = BeautifulSoup("".join(blocks), "html.parser")
    for index, tag in enumerate(soup.find_all(re.compile(r"^h[2-6]$")), 1):
        tag["id"] = f"section-{index}"
    title = "documentation excerpts"
    source_label = "Upstream sources"
    if slug in ORIGINAL_TITLES:
        title = "original grader example: " + ORIGINAL_TITLES[slug]
        source_label = "Official reference"
    title = html.escape(row["name"] + " — " + title)
    items = "".join(f'<li><a href="{link}">{link}</a></li>' for link in links)
    return (
        f'<!DOCTYPE html><html lang="en"><head><meta charset="utf-8"><title>{title}</title></head>'
        f"<body><article><h1>{title}</h1>{soup}</article><footer><p>{row['adaptation']}</p>"
        f"<p>{source_label}</p><ul>{items}</ul></footer></body></html>"
    )


if __name__ == "__main__":
    for row in json.loads((ROOT / "source-inventory.json").read_text()):
        if make_page(row).encode() != (ROOT / row["document"]).read_bytes():
            raise ValueError(f"Rendered page differs for {row['library']}")
    print("All 30 rendered pages match the frozen evidence.")
