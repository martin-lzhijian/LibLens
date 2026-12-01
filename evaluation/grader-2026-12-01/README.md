# LibLens offline grader corpus

This December 1, 2026 edition contains all 30 project libraries across the six search categories. The archive includes the search bundles, passage vectors, pinned BGE model and tokenizer, and readable local evidence pages. Keep the extracted folder together.

## Run the demo

On macOS or Linux, install uv and unzip the corpus. Use a LibLens checkout at commit `e8bc0b4ceae0b3a9fd87dcc51b3f669bd4796978`. Obtain the application and its locked dependencies once, while online or from a prepared package cache.

```sh
git clone https://github.com/martin-lzhijian/LibLens.git
cd LibLens
git checkout --detach e8bc0b4ceae0b3a9fd87dcc51b3f669bd4796978
uv sync --python 3.12 --locked --extra semantic
```

From the checkout, set the path to the extracted corpus and run the launcher. These commands work with the internet disconnected.

```sh
export CORPUS="/absolute/path/to/liblens-grader-30"
.venv/bin/python "$CORPUS/run_grader.py" --verify-only
.venv/bin/python "$CORPUS/run_grader.py"
```

Open **http://127.0.0.1:8000/**. Search for **extract tables from PDF pages**, switch between BM25, semantic and hybrid, then open a passage’s source. Try **tokenize documents and count adjacent words** and **schedule tasks and track pipeline dependencies** to explore different categories. The launcher binds the application and the evidence files to loopback. Port 8765 must be available for the fixed evidence URLs. Use `--port 8001` if the search application’s default port is occupied. Press Ctrl+C to stop both services.

## What the grader is searching

There are 30 curated reference pages and 248 passages. Each library has one page, which may combine excerpts from multiple sources at pinned revisions. Five libraries represent each category. The graded material has varying depth. The per-library passage and word counts are in `source-inventory.json`.

For 27 libraries, LibLens converted selected upstream text and code into HTML. It removed host-site UI, media, executable page elements, and notebook outputs. The PyMongo page uses the driver repository README. NLTK, Psycopg and PyMuPDF use original examples created for distribution with this course demo. Their official documentation is linked as optional further reading. All evidence pages and search modes work locally after application setup. Visiting an external publisher link requires internet access.

## Provenance and verification

- `selection.json` pins the 30 snapshot IDs. `source-inventory.json` identifies each source revision or source distribution, file digest, excerpt ranges or notebook selection, reuse terms, and applicable notices. The hashes for source files refer to complete inputs before excerpting.
- `pages/` holds the local reference pages. `originals/` holds the three original Markdown files. `notices/` contains upstream licenses, attributions and notices, including the Python 1.6 terms carried for the regex project.
- `bundles/` holds replayable snapshots built from the local pages. Their URLs and capture metadata describe the loopback capture. Their upstream publishing URLs are recorded separately. Each local HTTP capture used an allowlist of content headers.
- `models/` contains the inference files from BAAI/bge-small-en-v1.5 at revision `5c38ec7c405ec4b44b94cc5a9bb96e735b38267a`, including the safetensors weights. See `model-provenance.json` and `notices/BGE--LICENSE`. `embeddings/` contains passage vectors for this exact selection.
- `SHA256SUMS` covers the archive’s files. The launcher checks their hashes on startup.

Use this selection for a new grader run. Haw’s original judgment pool and timings belong to his original snapshots. Comparing retrieval quality on this edition requires collecting its rankings and checking the new candidate pool before scoring.
