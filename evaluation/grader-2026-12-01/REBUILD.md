# Rebuild the December 1 grader edition

The tagged release preserves the tested ZIP. The committed inputs reproduce its 30 snapshot IDs without accessing any publisher website. The original application code was tested at `e8bc0b4ceae0b3a9fd87dcc51b3f669bd4796978`. The release commit also contains the build tools and grader instructions.

From the repository root, run:

```sh
uv sync --python 3.12 --locked --extra semantic
.venv/bin/python evaluation/grader-2026-12-01/rebuild.py data/rebuild/liblens-grader-30
.venv/bin/python data/rebuild/liblens-grader-30/run_grader.py --verify-only
.venv/bin/python data/rebuild/liblens-grader-30/run_grader.py
```

Choose a new output directory. For a fully offline rebuild after installing the dependencies, append `--model-cache /path/to/extracted/liblens-grader-30/models` to the rebuild command. Otherwise it downloads the inference files pinned in `model-provenance.json` and checks each SHA-256. Recomputing vectors may take several minutes. Floating-point results can vary by platform. The release ZIP checksum applies to the original published bytes.

## Build inputs

- `source-inventory.json` identifies the revisions, file digests, line ranges, terms and attribution for 27 upstream libraries and the original worked examples for NLTK, Psycopg, and PyMuPDF. `originals/` and `notices/` accompany those inputs.
- `pages/` contains the curated HTML and robots file. To independently re-render and compare every HTML page, install Pandoc 3.9 on your PATH and run `.venv/bin/python evaluation/grader-2026-12-01/render_pages.py`. This optional check fetches the pinned upstream source files and verifies their digests before rendering. It leaves the committed pages untouched.
- `captures/` preserves the original loopback capture records, including the timestamps and run IDs that determine each snapshot identity. `artifacts/` contains the additional content-addressed bytes needed for replay, including HTTP evidence for the local robots file and browser-normalized HTML where it differs from the input page.
- `rebuild.py` verifies each captured artifact, compiles documents and passages with LibLens, verifies every resulting ID against `selection.json`, and generates the passage vectors and file checksums. The grader launcher verifies those checksums before serving the demo.

For the release test results, including searches with network access blocked, see [verification.json](verification.json). This grader corpus is independent of the held-out evaluation run.
