## Create a small PDF, then extract its text

A document pipeline needs to check whether a generated packing slip contains its dispatch reference. PyMuPDF can create a PDF in memory and insert a line of text at a page coordinate. Reopen the serialized bytes to exercise the same extraction path used for an incoming PDF. The assertion checks the reference after the write-and-read round trip.

```python
import pymupdf

with pymupdf.open() as slip:
    page = slip.new_page(width=300, height=200)
    page.insert_text((28, 45), "Dispatch reference: LIME-482")
    payload = slip.tobytes()

with pymupdf.open(stream=payload, filetype="pdf") as incoming:
    text = incoming[0].get_text("text")
    assert "LIME-482" in text
```

## Inspect a page region visually

When extraction order is surprising, a raster preview shows what the reader actually sees. Rendering a rectangle around the expected reference makes a small PNG suitable for inspection. Render a page while its owning document is open. Pixels carry visual evidence; text extraction needs a text layer or a separate OCR step for image-only pages.

```python
with pymupdf.open(stream=payload, filetype="pdf") as incoming:
    crop = pymupdf.Rect(15, 15, 280, 75)
    preview = incoming[0].get_pixmap(clip=crop, dpi=120, alpha=False)
    png = preview.tobytes("png")
    assert png.startswith(bytes.fromhex("89504e470d0a1a0a"))
```

## Inspect candidate tables before exporting rows

On a PDF with tabular layouts, call page.find_tables() and iterate over its tables while the page is open. Each table's extract() returns rows and cells. Check the expected column count and a header before importing them into a spreadsheet. A page without detected tables can legitimately yield no rows; text extraction and page rendering remain available independently.
