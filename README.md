# LibLens

Reproducible Python documentation capture, deterministic extraction, and immutable corpus storage for **Apache Airflow**, **Scrapy**, **PyMuPDF**, **LanceDB (OSS)**, and **spaCy**.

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

# Or ingest all five libraries
for lib in airflow scrapy pymupdf lancedb spacy; do
  uv run liblens ingest --library "$lib"
done
```

Each command prints a JSON run report with `result.snapshot_id`, document/passage counts, and the path to the saved report in `data/reports/`.

### Option B: Run Crawl & Offline Compilation Without Touching PostgreSQL

If you only want to fetch the documentation and compile local JSONL bundles (`libraries.jsonl`, `documents.jsonl`, `passages.jsonl`) on disk without inserting into PostgreSQL:

```bash
# 1. Live crawl into data/captures/<run_id>.json and data/sources/sha256/
uv run liblens crawl --library scrapy

# 2. Deterministically compile the saved capture offline (no browser or network used)
uv run liblens rebuild --capture data/captures/<run_id>.json
```

This creates a self-contained directory at `data/bundles/<snapshot_id>/` containing:
- `manifest.json` — full capture provenance, SHA-256 digests, and transform config
- `libraries.jsonl` — library metadata
- `documents.jsonl` — extracted document blocks and section trees
- `passages.jsonl` — heading-aware passages with intact code blocks
- `sources/sha256/...` — content-addressed raw HTML, DOM snapshots, and `robots.txt`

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
SELECT s.snapshot_id, sl.library_slug, sl.version, s.published_at
FROM snapshots s
JOIN snapshot_libraries sl USING (snapshot_id)
WHERE s.state = 'published'
ORDER BY s.published_at DESC;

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

## Supported Libraries & Source Inventories

| Library (`--library`) | Inventory File | Version Strategy | Selected Pages |
| :--- | :--- | :--- | ---: |
| `airflow` | `sources/libraries.toml` | Pinned release (`3.3.2`) | 9 |
| `scrapy` | `sources/scrapy.toml` | Pinned series (`2.19`) | 6 |
| `pymupdf` | `sources/pymupdf.toml` | Rolling official docs | 6 |
| `lancedb` | `sources/lancedb.toml` | Rolling OSS docs | 5 |
| `spacy` | `sources/spacy.toml` | Rolling official docs | 4 |
