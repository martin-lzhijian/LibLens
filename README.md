# LibLens

LibLens searches Python library documentation by task and returns ranked libraries with source evidence. It supports BM25, semantic search, and hybrid retrieval. The repository has capture recipes for the 30 proposed libraries, plus Scrapy and LanceDB; a recipe alone does not establish corpus quality or reuse rights.

Each collaborator can search local snapshot bundles without a shared cloud database.

Read the [held-out evaluation results](evaluation/held-out-results.md) for the nDCG@10 and latency comparison across 33 queries, including how the relevance ratings were produced.

## Run the frozen 30-library grader demo

The [December 1 grader ZIP](https://github.com/martin-lzhijian/LibLens/releases/download/grader-corpus-2026-12-01/liblens-grader-30-2026-12-01.zip) contains the frozen passages, local evidence pages, passage vectors, and pinned BGE model and tokenizer. All three search modes run offline after the one-time application install. This demo has its own snapshot selection. Use the matching original selection for the held-out evaluation.

**ZIP SHA-256**

`d524eeb3bb6f01807da455f6fb4d47c93a3edf1cb90533a3d26264bb93a834ab`

From a clean repository checkout, use Python 3.12 and uv. Download the ZIP from the link above or use the commands below with GitHub CLI. For a private repository, sign in to GitHub with an account that has read access.

```sh
uv sync --python 3.12 --locked --extra semantic
mkdir -p data/grader
gh release download grader-corpus-2026-12-01 --repo martin-lzhijian/LibLens \
  --pattern liblens-grader-30-2026-12-01.zip --dir data/grader
(cd data/grader && shasum -a 256 -c ../../evaluation/grader-2026-12-01/release.sha256)
unzip -q data/grader/liblens-grader-30-2026-12-01.zip -d data/grader
.venv/bin/python data/grader/liblens-grader-30/run_grader.py
```

Open [the local application](http://127.0.0.1:8000/) and search for `extract tables from PDF pages`. Switch between BM25, semantic, and hybrid, then open a passage to inspect the bundled evidence. Keep port 8765 free for the evidence server. Press Ctrl+C to stop the demo. The [grader instructions](evaluation/grader-2026-12-01/README.md), [rebuild guide](evaluation/grader-2026-12-01/REBUILD.md), and [offline test results](evaluation/grader-2026-12-01/verification.json) document this edition.

## Capture or load another corpus

These instructions are for macOS or Linux, using a terminal from the repository root. Use [uv](https://docs.astral.sh/uv/) and Python 3.12 for the three search modes. The locked PyTorch release has no Python 3.15 wheel for Apple Silicon. The first setup requires network access for dependencies, Chromium if you crawl, and the model. Docker and PostgreSQL are optional for the local bundle workflow below.

### 1. Get the code and install dependencies

```bash
git clone https://github.com/martin-lzhijian/LibLens.git
cd LibLens
uv sync --python 3.12 --locked --extra semantic
```

The sync command selects Python 3.12 for the project environment. Keep `--extra semantic` on subsequent `uv run` commands that use semantic or hybrid retrieval.

### 2. Obtain the 30-library corpus

Choose **one** of these paths. The source settings describe how to capture documents; they do not contain the captured documents themselves.

**A. Reproduce an existing corpus.** Obtain the exact bundle directories and their matching selection JSON from your team. Copy the bundle directories into `data/bundles/` and the selection into the checkout. Replace the example paths below with the actual paths supplied by your team:

```bash
mkdir -p data/bundles
cp -R /path/to/shared/bundles/. data/bundles/
cp /path/to/shared/selection-30.json evaluation/shared-selection.json
export LIBLENS_SELECTION=evaluation/shared-selection.json
```

The checked-in `evaluation/selection-30.json` identifies one existing selection, but its original bundles require a separate handoff. The published grader ZIP uses a different selection. Check documentation reuse terms before sharing. A new crawl generally produces different snapshot IDs, so copying the same frozen bundles is necessary to reproduce an existing evaluation.

**B. Capture a new local corpus.** Install Chromium, then capture the 30 proposed libraries. The collector writes a new selection only when every capture succeeds:

```bash
uv run --extra semantic playwright install chromium
uv run --extra semantic python - <<'PY'
import json
import subprocess
from pathlib import Path

categories = json.loads(Path('evaluation/proposed_libraries.json').read_text())
libraries = [slug for entries in categories.values() for slug in entries]
command = ['.venv/bin/python', 'scripts/collect_corpus.py', '--libraries', *libraries,
           '--out', 'evaluation/local-selection.json']
subprocess.run(command, check=True)
PY
```

Only if the collector ends successfully with `Wrote 30 snapshots`, select the new file:

```bash
export LIBLENS_SELECTION=evaluation/local-selection.json
```

Live capture needs network access and may take a long time. Websites, page layouts, redirects, robots policies, and content can change, so a capture can fail. Inspect the printed error and `data/reports/`; resolve failures before retrying. The collector refuses to overwrite an existing selection: choose a new output path if needed. This creates a new corpus, not an identical replay of a teammate's existing snapshots.

Verify the selected bundles:

```bash
uv run --extra semantic python - <<'PY'
import json
import os
from pathlib import Path
from liblens.corpus_selection import load_bundle_corpora

selection = json.loads(Path(os.environ['LIBLENS_SELECTION']).read_text())
corpora = load_bundle_corpora(Path('data/bundles'), snapshot_ids=tuple(selection.values()))
actual = {c.manifest.capture.spec.library.slug: c.snapshot_id for c in corpora}
if actual != selection or len(actual) != 30:
    raise SystemExit('Selection must match 30 distinct, available library bundles')
print('Verified libraries:', len(actual))
for slug in sorted(actual):
    print(slug)
PY
```

### 3. Prepare the model and passage vectors

Download the pinned model once, then prepare vectors for the selected snapshots. Preparation may take several minutes and requires disk space:

```bash
uv run --extra semantic python -c \
  "from liblens.embeddings import prepare_bge_model; prepare_bge_model()"

uv run --extra semantic python - <<'PY'
import json
import os
import subprocess
from pathlib import Path

selection = json.loads(Path(os.environ['LIBLENS_SELECTION']).read_text())
command = ['.venv/bin/liblens', 'prepare-embeddings']
for snapshot in selection.values():
    command.extend(['--snapshot', snapshot])
subprocess.run(command, check=True)
PY
```

The model download needs network access. Searches use saved vectors and model files locally. Changing the selection or embedding configuration may require preparing vectors again.

### 4. Start the application and search

Keep the server terminal open:

```bash
uv run --extra semantic python - <<'PY'
import json
import os
from pathlib import Path

selection = json.loads(Path(os.environ['LIBLENS_SELECTION']).read_text())
command = ['.venv/bin/liblens', 'serve']
for snapshot in selection.values():
    command.extend(['--snapshot', snapshot])
os.execv(command[0], command)
PY
```

Open [http://127.0.0.1:8000/](http://127.0.0.1:8000/), search for `extract tables from PDF`, and select BM25, semantic, or hybrid. [The library endpoint](http://127.0.0.1:8000/api/libraries) lists the loaded libraries. Press `Ctrl+C` in the server terminal to stop it. If you open a new terminal, export `LIBLENS_SELECTION` again.

### 5. Run the development evaluation

```bash
uv run --extra semantic python scripts/benchmark.py collect \
  --selection "$LIBLENS_SELECTION" --queries evaluation/queries.json \
  --split development --out evaluation/output/dev
```

This runs the three modes on 15 development queries and creates `judgment_sheet.csv` and `run.json`. Use a new `--out` directory for each run: the command overwrites files with those names in an existing directory. Give two judges separate copies of the sheet; keep the matching run file for scoring. See [evaluation/README.md](evaluation/README.md) for the judging protocol, held-out queries, and scoring. A new capture is a different corpus, so it does not reproduce a run made with another selection.

## Further setup and ingestion options

The remaining sections describe PostgreSQL, individual captures, and lower-level search options. They are not required for the local bundle quickstart above.

---

## Prerequisites

- **Python** 3.12 for the setup below
- **[uv](https://docs.astral.sh/uv/)** (package & virtual environment manager)
- **Docker** (with `docker compose` for local PostgreSQL 17 + `pgvector`)

---

## 1. Spin Up the Environment

Clone the repository and configure your local environment variables:

```bash
cp .env.example .env
```

Install locked Python dependencies and the headless Chromium browser used by Playwright:

```bash
uv sync --python 3.12 --locked
uv run playwright install chromium
```

`uv sync --locked` also installs the search API server (FastAPI and Uvicorn). Run it again after pulling changes to `uv.lock`: commands run through `.venv/bin/` do not sync the environment, and `liblens serve` fails without these packages. `uv sync` removes optional extras you do not request, so add `--extra semantic` if you use semantic retrieval (Section 5). Chromium is used only for crawling and `browser` tests, and PostgreSQL only for database sources and `integration` tests; searching local bundles, the API, and the web interface need neither.

Start the local PostgreSQL 17 container (`127.0.0.1:55432`) and apply all database migrations:

```bash
docker compose up -d
uv run alembic upgrade head
```

---

## 2. Run the Ingestion Pipeline Yourself

### Option A: Full End-to-End Ingest (Crawl + Rebuild + Publish to Local PostgreSQL)

To crawl the official documentation, compile structured passages, write a portable snapshot bundle under `data/bundles/<snapshot_id>/`, and atomically publish it into your local PostgreSQL container:

```bash
# Ingest a single library
uv run liblens ingest --library airflow

# Or ingest all six library inventories
for lib in airflow scrapy pymupdf lancedb spacy marshmallow; do
  uv run liblens ingest --library "$lib"
done
```

Each command prints a JSON run report with `result.snapshot_id`, document/passage counts, and the path to the saved report in `data/reports/`.

### Option B: Run Crawl & Offline Compilation Without Touching PostgreSQL

If you only want to fetch the documentation and compile local JSONL bundles (`libraries.jsonl`, `documents.jsonl`, `passages.jsonl`) on disk without inserting into PostgreSQL:

```bash
# 1. Live crawl into data/captures/<manifest-digest>/capture.json and data/raw/sha256/
uv run liblens crawl --library scrapy

# 2. Deterministically compile the saved capture offline (no browser or network used)
uv run liblens rebuild --capture data/captures/<manifest-digest>/capture.json
```

This creates a self-contained directory at `data/bundles/<snapshot_id>/` containing:
- `manifest.json` — full capture provenance, SHA-256 digests, and transform config
- `libraries.jsonl` — library metadata
- `documents.jsonl` — extracted document blocks and section trees
- `passages.jsonl` — heading-aware passages with intact code blocks
- `raw/sha256/...` — content-addressed raw HTML, DOM snapshots, and `robots.txt`

You can later import any local bundle into PostgreSQL whenever you want:

```bash
uv run liblens import --bundle data/bundles/<snapshot_id>
```

---

## 3. Access the Data

### Read Directly from Local JSONL Files (No Database Needed)

Every compiled or exported snapshot bundle in `data/bundles/<snapshot_id>/` is plain UTF-8 JSON / JSONL:

```bash
ls -la data/bundles/<snapshot_id>/
head -n 1 data/bundles/<snapshot_id>/passages.jsonl | python3 -m json.tool
```

### Connect to Your Local PostgreSQL Instance

The Docker Compose service exposes PostgreSQL on port `55432` (`postgresql://liblens:liblens-local@127.0.0.1:55432/liblens`).

Connect via `psql` inside the container:

```bash
docker compose exec postgres psql -U liblens -d liblens
```

Example queries:

```sql
-- View published snapshots per library
SELECT s.snapshot_id, sl.library_slug, sl.version,
       (s.manifest #>> '{capture,finished_at}')::timestamptz
         AT TIME ZONE 'UTC' AS capture_finished_at_utc
FROM snapshots s
JOIN snapshot_libraries sl USING (snapshot_id)
WHERE s.state = 'published'
ORDER BY capture_finished_at_utc DESC, s.snapshot_id DESC;

-- Count documents and passages by library
SELECT d.library_slug,
       COUNT(DISTINCT d.document_id) AS documents,
       COUNT(p.passage_id) AS passages
FROM documents d
LEFT JOIN passages p
  ON p.snapshot_id = d.snapshot_id AND p.document_id = d.document_id
GROUP BY d.library_slug
ORDER BY d.library_slug;
```

---

## 4. Verify & Run Tests

Verify a published snapshot against its saved raw HTML and SHA-256 checksums:

```bash
uv run liblens verify --snapshot <snapshot_id>
```

Run the full acceptance check (two network-blocked offline rebuilds, repeated imports, concurrent imports into a fresh database, and byte-identical cross-database export):

```bash
uv run scripts/acceptance.py --snapshot <snapshot_id>
```

Run the test suite and linter:

```bash
uv run pytest -q
uv run ruff check src scripts tests migrations
```

`tests/regression/` holds end-to-end regression flows, marked `regression`, that run the real CLI as separate processes and query a live `liblens serve` over HTTP. They store each library's saved DOM fixture as a capture, rebuild all six bundles with `liblens rebuild`, check BM25 rankings and evidence against expected results, prepare vectors and run semantic and hybrid search, check that the API returns exactly what the CLI returns and that the page's assets and API calls resolve, and check that missing vectors and tampered bundles fail the same way in the CLI and the API. They need no network, browser, database, or model weights: `tests/regression/offline_cli.py` substitutes a deterministic hashing encoder for BGE, so they test the semantic pipeline, not semantic quality. Run only these, or everything else:

```bash
uv run pytest -q -m regression
uv run pytest -q -m "not regression"
```

---

## 5. Search local library documentation

Search frozen bundles without a browser, network access, or PostgreSQL:

```bash
uv run liblens search --query "extract tables from PDF"
uv run liblens search --query "validate nested schemas" \
  --category "Serialization and validation" --top-k 10 --evidence-k 3
```

By default, the command reads `data/bundles/` and saves a JSON report under `data/reports/`. `--data-dir` changes both locations. `--bundle-dir` overrides only the input location:

```bash
uv run liblens search --query "task dependencies" \
  --bundle-dir /path/to/frozen/bundles --data-dir /path/to/search-output
```

Successful searches print JSON to stdout and exit with code 0, including searches with no hits. The `result` contains library metadata, ranked passage evidence, source URLs, code snippets, resolved snapshot IDs, index counts, and effective settings. The command groups passages by library before applying `--top-k`.

Invalid arguments print an argparse error to stderr and exit with code 2 before reading corpora or writing reports. Operational failures print a JSON report to stderr and exit with code 1. Database failures omit driver details to avoid exposing credentials. If the report cannot be saved, stderr contains `report_saved: false`.

### Select exact snapshots

For reproducible runs, repeat `--snapshot` once per library. Replace each placeholder with a lowercase 64-character SHA-256 snapshot ID:

```bash
uv run liblens search --query "task dependencies" \
  --snapshot <airflow-snapshot-id> --snapshot <scrapy-snapshot-id>

uv run liblens search --source database --query "task dependencies" \
  --snapshot <airflow-snapshot-id> --snapshot <scrapy-snapshot-id>
```

Database search uses `--database-url`, then `DATABASE_URL`, then the local ingestion database default. Search reads published snapshots without importing data, running migrations, or changing snapshot state. It never falls back to another source if selection fails. `--bundle-dir` is invalid with `--source database`.

Bundle loading verifies the saved normalized records and raw artifacts. Database loading uses the published-snapshot reader and its integrity checks. A search result is not an offline replay verification. Use `liblens verify` to check a published snapshot against saved raw artifacts.

Without explicit IDs, each backend chooses one snapshot per library by the latest capture `finished_at`, parsed in UTC, then snapshot ID. This is capture time, not publication time or filesystem modification time. The two backends can contain different snapshots. For backend comparisons or evaluation, use identical explicit IDs and compare `result`, not report UUIDs, paths, or durations. Missing IDs, duplicate IDs, and two snapshots for one library fail rather than silently changing the corpus.

### Search from Python

Build one index and reuse it across queries and scoring settings:

```python
from pathlib import Path

from liblens.corpus_selection import load_bundle_corpora
from liblens.lexical import LexicalIndex
from liblens.search import AnalysisConfig, BM25Config, SearchQuery

corpora = load_bundle_corpora(Path("data/bundles"))
index = LexicalIndex(corpora, analysis=AnalysisConfig())
response = index.search(
	SearchQuery(text="task dependencies", top_k=10, evidence_k=3),
	scoring=BM25Config(k1=1.2, b=0.75),
)
print(response.ranking())
```

For a fixed corpus, pass `snapshot_ids=("<snapshot-id>", ...)` to the loader. `load_database_corpora(database_url=..., snapshot_ids=...)` provides the same corpus interface for published snapshots.

### Semantic and hybrid retrieval

The CLI and Python evaluation workflow support BM25, local BGE semantic retrieval, and RRF hybrid retrieval. `liblens search` defaults to BM25 and does not require semantic dependencies. Existing BM25 options, evidence, and scoring remain unchanged.

Install the optional, locked CPU dependencies, then prepare the model once with network access:

```bash
uv sync --python 3.12 --locked --extra semantic
uv run --extra semantic python -c "from liblens.embeddings import prepare_bge_model; prepare_bge_model()"
```

The encoder pins [`BAAI/bge-small-en-v1.5`](https://huggingface.co/BAAI/bge-small-en-v1.5) to revision `5c38ec7c405ec4b44b94cc5a9bb96e735b38267a`. Model files live in `data/models/`; the safetensors weights are approximately 133 MB, plus small configuration/tokenizer files. `BGEEncoder` always loads local files only. Missing weights fail with preparation instructions, without retrying online.

Prepare passage embeddings explicitly after the model setup above. For the local PyMuPDF corpus, run from the repository root in Bash:

```bash
snapshot=085f8aa4524832d245c04af7a6744b3d2fba2b585eb880e893e35a6589ba52e0
.venv/bin/liblens prepare-embeddings --snapshot "$snapshot" \
  --bundle-dir data/bundles --model-cache data/models --embedding-cache data/embeddings

.venv/bin/liblens search --mode semantic --snapshot "$snapshot" \
  --query "extract tables from PDF" --model-cache data/models --embedding-cache data/embeddings

.venv/bin/liblens search --mode hybrid --snapshot "$snapshot" \
  --query "extract tables from PDF" --rrf-k 60 --k1 1.2 --b 0.75 \
  --model-cache data/models --embedding-cache data/embeddings

# Existing default remains BM25:
.venv/bin/liblens search --snapshot "$snapshot" --query "extract tables from PDF"
```

`prepare-embeddings` requires one or more explicit `--snapshot` values and uses only local model weights. Repeat `--snapshot` for multiple libraries. It verifies and reuses existing cache entries; corrupt entries fail rather than being replaced. Both commands support the existing `--source bundles|database` selection. `--bundle-dir` applies only to bundles; `--data-dir` controls corpus/report defaults. Model and embedding locations default independently to `data/models` and `data/embeddings`; override them explicitly for other locations.

Normal search only loads prepared passage vectors and encodes queries locally. It never calls model preparation or passage preparation. Missing dependencies, weights, or vectors fail without an online retry or automatic regeneration. `--rrf-k` is an integer from 0 to 10000 (default 60) used by hybrid retrieval; `--k1` and `--b` apply to BM25 and hybrid. `--category`, `--top-k`, and `--evidence-k` work across all modes. Successful and failed operations produce the existing JSON reports in `<data-dir>/reports/`; search reports include their mode and semantic searches also record the embedding configuration.

The same prepared artifacts can be used from Python:

```python
from pathlib import Path

from liblens.corpus_selection import load_bundle_corpora
from liblens.embedding_cache import load_semantic_index, prepare_embeddings
from liblens.embeddings import BGEEncoder
from liblens.hybrid import HybridIndex
from liblens.lexical import LexicalIndex
from liblens.search import SearchQuery

corpora = load_bundle_corpora(
    Path("data/bundles"), snapshot_ids=("<snapshot-id>",),
)
encoder = BGEEncoder(model_cache_dir=Path("data/models"))
prepare_embeddings(corpora, encoder=encoder, cache_dir=Path("data/embeddings"))

# Later/offline: load prepared passage vectors; only queries need encoding.
semantic = load_semantic_index(
    corpora, encoder=encoder, cache_dir=Path("data/embeddings"),
)
query = SearchQuery(text="extract tables from PDF", top_k=10, evidence_k=3)
print(semantic.search(query).ranking())
print(HybridIndex(LexicalIndex(corpora), semantic).search(query).ranking())
```

The adapter uses the model's CLS pooling and query instruction, `Represent this sentence for searching relevant passages: `, on queries only. Passages use the existing heading/text convention without a prompt. It tokenizes the entire input without truncation, processes overlapping token windows (512 tokens including special tokens and any query instruction, 64 content tokens of overlap), normalizes each window vector, averages them in order, and normalizes again. Every passage retains its original identity and full source evidence. Long queries use the same window policy with the instruction repeated in each window.

Each `data/embeddings/<snapshot_id>/<configuration_fingerprint>/` directory contains canonical `manifest.json` and `vectors.jsonl` files. The fingerprint covers the exact model revision, heading policy, window sizes, pooling, and implementation version. The manifest records runtime package versions. Loading verifies file hashes, ordered passage membership, content/input digests, dimensions, finite values, and unit norms. Missing entries require explicit preparation; corrupt entries fail without overwriting them. An entry directory that lacks either file is corrupt, not missing: remove it and prepare again. Changing snapshots or encoding configuration creates separate entries. Corpus bundles are unchanged.

`load_embeddings()` reads prepared vectors without importing model packages. They can also be passed directly to `SemanticIndex(..., vectors=prepared.vectors)` together with explicit query vectors. Text queries require both the optional dependencies and locally prepared weights. Use `load_semantic_index()` to keep passage and query conventions matched; the BGE adapter exposes separate passage/query methods rather than an ambiguous `encode()` method.

Semantic scores are cosine similarities, including zero and negative values. There is no relevance threshold. Library scores are their best passage scores. Hybrid library scores are RRF scores (default constant 60), and evidence retains separate BM25/cosine scores and branch ranks. Runtime versions are recorded for reproducibility, but inference rebuilt on different hardware or dependency versions can differ slightly; reuse saved vectors and a fixed runtime when comparing runs.

Default tests use fakes and never download weights. After model preparation, run the real-model smoke tests separately in PowerShell:

```powershell
$env:LIBLENS_RUN_MODEL_SMOKE = "1"
uv run --extra semantic pytest -q tests/test_embeddings_smoke.py
Remove-Item Env:LIBLENS_RUN_MODEL_SMOKE
```

In Bash, use `LIBLENS_RUN_MODEL_SMOKE=1 uv run --extra semantic pytest -q tests/test_embeddings_smoke.py`. Set `LIBLENS_MODEL_CACHE` if prepared weights are stored elsewhere. The smoke tests also use local-only loading and block socket access during cached search.

### Comparing retrieval modes in evaluation

Evaluation remains a Python workflow. Existing `evaluate()`, `sweep()`, and `evaluation-v1`/`sweep-v1` files retain their BM25 interfaces and formats. `compare_retrieval()` returns BM25, semantic, and hybrid results in that order, with identical explicit snapshots, queries, judgments, split, and cutoff:

```python
from pathlib import Path
from liblens.corpus_selection import load_bundle_corpora
from liblens.embeddings import BGEEncoder
from liblens.evaluation import EvaluationQuery, compare_retrieval, save_result
from liblens.search import BM25Config, RRFConfig

snapshots = ("085f8aa4524832d245c04af7a6744b3d2fba2b585eb880e893e35a6589ba52e0",)
corpora = load_bundle_corpora(Path("data/bundles"), snapshot_ids=snapshots)
queries = {"tables": EvaluationQuery(text="extract tables from PDF")}
qrels = {"tables": {"pymupdf": 2}}  # Illustrative development judgment.
runs = compare_retrieval(
    corpora, queries, qrels, snapshot_ids=snapshots, split="development", k=10,
    scoring=BM25Config(k1=1.2, b=0.75), rrf=RRFConfig(k=60),
    cache_dir=Path("data/embeddings"),
    encoder=BGEEncoder(model_cache_dir=Path("data/models")),
)
for mode, result in zip(("bm25", "semantic", "hybrid"), runs, strict=True):
    print(mode, result.metrics)
    save_result(result, Path(f"{mode}-evaluation.json"), qrels=qrels)
```

The comparison helper reads validated cached vectors; it never prepares them. For an already constructed semantic/hybrid index, use `evaluate_retrieval(..., embedding_config=encoder.config, snapshot_ids=..., split=...)`. That lower-level API checks dimensions and analysis, but the caller is responsible for asserting the actual model configuration used to create injected vectors.

Semantic/hybrid results use `kind="retrieval-evaluation"`, `version="retrieval-evaluation-v1"`, and record mode, snapshots, embedding configuration (including pinned model/revision), and applicable BM25/RRF settings. Existing BM25 results retain their original kind and format, which identify BM25. `save_result()`, `load_result()`, and `verify_result()` support both formats and continue recomputing metrics against supplied judgments. Older LibLens versions can read BM25 files but cannot read the new retrieval result kind. BM25 sweeps remain development-only and unchanged; automatic cross-mode tuning is outside this phase.

A one-library PyMuPDF run verifies the workflow, not ranking quality across libraries. Use multiple frozen libraries and meaningful development/held-out judgments for comparisons. The existing linear-gain NDCG and fixed-denominator precision conventions apply to every mode.

### Analysis, scoring, and search limits

`AnalysisConfig` fixes tokenization, heading inclusion, and category projection when the index is built. Changing analysis requires a new index. Legacy category labels map to canonical search categories without changing frozen metadata or content hashes. Scrapy belongs to `HTTP and networking` for this project's category policy.

The `lexical-v1` tokenizer casefolds text, removes a fixed stopword set, and recognizes ASCII alphanumeric components joined by dots or underscores. It emits the compound and its components. For example, `find_tables` emits `find_tables`, `find`, and `tables`. Non-ASCII characters that remain after casefolding separate tokens. There is no stemming, singularization, or synonym expansion, so `table` and `tables` remain different terms.

`BM25Config` changes scoring without rebuilding the index. Defaults are `k1=1.2` and `b=0.75`. Both values must be finite, with `k1 >= 0` and `0 <= b <= 1`. CLI overrides use `--k1` and `--b`. Category filters restrict candidates but retain full-index statistics. Library scores are the maximum matching passage score, not the sum of all evidence scores.

`BM25_STARTER` uses `0.9, 0.4`, `BM25_LUCENE` uses `1.2, 0.75`, and `BM25_MP1_TUNED` uses `2.0, 1.0`. These are MP1 reference presets, not measured LibLens tuning recommendations. MP1 compatibility covers evaluation conventions and ranking export, not Lucene tokenization, scores, or ranking parity.

A positive lexical match does not prove that a library meets every query constraint. No hits means no positive lexical match among eligible passages. It does not reliably detect unsupported tasks.

The six-library sample is a development corpus, not a held-out benchmark. Inventory coverage alone does not establish the proposal's approximately 3,000–4,000-word corpus target or successful six-library backend parity. Check extracted word counts and freeze an explicit snapshot selection before evaluation. Precision@10 uses denominator 10 even when fewer libraries are returned. With six candidate libraries, its maximum is 0.6.

---

## 6. Search API

`liblens serve` loads one snapshot selection once, builds the BM25 index, loads any prepared passage vectors, and then serves HTTP. It takes the same selection options as `search` (`--source`, `--bundle-dir`, `--snapshot`, `--database-url`, `--model-cache`, `--embedding-cache`) plus `--host` (default `127.0.0.1`) and `--port` (default `8000`). Startup prints a JSON summary of the selected snapshots and whether semantic retrieval is available; if the selection cannot be loaded, it prints a failure report (sanitized for database sources) and exits 1 without binding.

```bash
.venv/bin/liblens serve --bundle-dir data/bundles \
  --model-cache data/models --embedding-cache data/embeddings
curl "http://127.0.0.1:8000/api/search?query=extract%20tables%20from%20PDF&mode=hybrid&top_k=5"
```

| Endpoint | Purpose |
| --- | --- |
| `GET /api/search` | Rank libraries. Parameters: `query` (1–500 characters), `mode` (`bm25`, `semantic`, `hybrid`; default `bm25`), `category` (canonical name), `top_k` (1–50, default 10), `evidence_k` (1–10, default 3), `k1`/`b` (bm25 and hybrid only), `rrf_k` (0–10000, hybrid only). Returns `{mode, took_ms, result}`, where `result` is the same response model the CLI reports. |
| `GET /api/libraries` | Selected libraries with canonical category, snapshot ID, and document/passage counts; optional `category` filter. |
| `GET /api/categories` | All canonical categories with the number of selected libraries in each. |
| `GET /api/health` | Snapshot IDs, index counts, and whether prepared vectors loaded (`semantic.available`, with the reason when not). |

Open `http://127.0.0.1:8000/` for the search interface: a task query box, a BM25/semantic/hybrid mode selector, a category filter, result and passage counts, and optional scoring parameters. Each ranked library shows its description, category and capability tags, supporting passages with heading paths and links to the original documentation, sourced code examples where available, and license attribution. Hybrid results also show each library's keyword and semantic ranks. Searches are reflected in the page URL, so a result page can be shared or reloaded. Once results are shown, changing the mode, category, or either count reruns the search; typed scoring parameters apply when you press Search. The category list shows names only; `/api/categories` reports how many indexed libraries each category has, not how many match a query. Semantic and hybrid modes are disabled, with the reason, when prepared vectors are not available. The page is plain HTML, CSS, and JavaScript in `src/liblens/web/` with no build step or external assets.

Interactive OpenAPI documentation is at `/docs`. Unlike the CLI, the API rejects scoring parameters the selected mode does not use, and unknown parameters, with status 422. Semantic or hybrid requests without prepared vectors, or without the `semantic` extra or local model weights, return 503 with the same instructions as the CLI, while BM25 keeps working. Corrupt artifacts return a generic 500. Health checks vectors only; model weights load on the first semantic or hybrid query.

## Original Six-Library Source Inventories

| Library (`--library`) | Inventory File | Version Strategy | Selected Pages |
| :--- | :--- | :--- | ---: |
| `airflow` | `sources/libraries.toml` | Pinned release (`3.3.2`) | 9 |
| `scrapy` | `sources/scrapy.toml` | Pinned series (`2.19`) | 6 |
| `pymupdf` | `sources/pymupdf.toml` | Rolling official docs | 6 |
| `lancedb` | `sources/lancedb.toml` | Rolling OSS docs | 5 |
| `spacy` | `sources/spacy.toml` | Rolling official docs | 4 |
| `marshmallow` | `sources/marshmallow.toml` | Rolling maintenance docs (`3.x-line`) | 6 |

### Evaluation and release workflow

See [evaluation/README.md](evaluation/README.md) for the development query pilot,
relevance rubric, double-blind judging instructions, benchmark runner, reproduction
steps, and release checklist. The pilot queries are not a final held-out set; final
judgments and comparisons require the team to freeze the corpus and retrieval settings.
