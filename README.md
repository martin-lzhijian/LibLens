# LibLens

Reproducible Python documentation capture, deterministic extraction, immutable corpus storage, and BM25 library search. Source inventories cover **Apache Airflow**, **Scrapy**, **PyMuPDF**, **LanceDB (OSS)**, **spaCy**, and **Marshmallow**. An inventory is not evidence of a completed capture or verified six-library backend parity.

Each collaborator runs their own local pipeline (headless Chromium + Beautiful Soup + local PostgreSQL 17 in Docker) from the checked-in `sources/*.toml` inventories. No shared cloud database is required.

---

## Prerequisites

- **Python** `>= 3.12`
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
uv sync --locked
uv run playwright install chromium
```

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

### Analysis, scoring, and search limits

`AnalysisConfig` fixes tokenization, heading inclusion, and category projection when the index is built. Changing analysis requires a new index. Legacy category labels map to canonical search categories without changing frozen metadata or content hashes. Scrapy belongs to `HTTP and networking` for this project's category policy.

The `lexical-v1` tokenizer casefolds text, removes a fixed stopword set, and recognizes ASCII alphanumeric components joined by dots or underscores. It emits the compound and its components. For example, `find_tables` emits `find_tables`, `find`, and `tables`. Non-ASCII characters that remain after casefolding separate tokens. There is no stemming, singularization, or synonym expansion, so `table` and `tables` remain different terms.

`BM25Config` changes scoring without rebuilding the index. Defaults are `k1=1.2` and `b=0.75`. Both values must be finite, with `k1 >= 0` and `0 <= b <= 1`. CLI overrides use `--k1` and `--b`. Category filters restrict candidates but retain full-index statistics. Library scores are the maximum matching passage score, not the sum of all evidence scores.

`BM25_STARTER` uses `0.9, 0.4`, `BM25_LUCENE` uses `1.2, 0.75`, and `BM25_MP1_TUNED` uses `2.0, 1.0`. These are MP1 reference presets, not measured LibLens tuning recommendations. MP1 compatibility covers evaluation conventions and ranking export, not Lucene tokenization, scores, or ranking parity.

A positive lexical match does not prove that a library meets every query constraint. No hits means no positive lexical match among eligible passages. It does not reliably detect unsupported tasks.

The six-library sample is a development corpus, not a held-out benchmark. Inventory coverage alone does not establish the proposal's approximately 3,000–4,000-word corpus target or successful six-library backend parity. Check extracted word counts and freeze an explicit snapshot selection before evaluation. Precision@10 uses denominator 10 even when fewer libraries are returned. With six candidate libraries, its maximum is 0.6.

---

## Supported Libraries & Source Inventories

| Library (`--library`) | Inventory File | Version Strategy | Selected Pages |
| :--- | :--- | :--- | ---: |
| `airflow` | `sources/libraries.toml` | Pinned release (`3.3.2`) | 9 |
| `scrapy` | `sources/scrapy.toml` | Pinned series (`2.19`) | 6 |
| `pymupdf` | `sources/pymupdf.toml` | Rolling official docs | 6 |
| `lancedb` | `sources/lancedb.toml` | Rolling OSS docs | 5 |
| `spacy` | `sources/spacy.toml` | Rolling official docs | 4 |
| `marshmallow` | `sources/marshmallow.toml` | Rolling maintenance docs (`3.x-line`) | 6 |
