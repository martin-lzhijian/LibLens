# Evaluation and release playbook

This is a draft query set, not a completed held-out evaluation. `queries.json`
contains 15 development queries; `heldout_queries.json` contains 33 held-out
queries. Together they cover the six categories with eight queries each. Review
the queries with the team before freezing them. Keep held-out queries and judgments
out of tuning; separate files and split labels alone cannot enforce this. If their
contents have influenced tuning, replace them before the final evaluation.

## Thirty-library capture status

`proposed_libraries.json` lists the 30 proposed entries; `selection-30.json`
selects the locally captured snapshots for those entries. Bundles and model files
are local data, so teammates need the exact bundles before using that selection.
This is a development capture, not an approved final corpus: several new sources
use the project's PyPI description, documentation reuse terms are unverified,
and coverage and word counts are not yet within the proposed 3,000–4,000-word
budget for every library. Review source pages, code examples, extraction quality,
category balance and permissions before freezing or distributing the corpus.

To capture configured libraries without a database, use the batch tool. It runs
`crawl` and `rebuild` for each library and writes a selection only when all
requested captures succeed; choose a new output filename to avoid overwrites:

```bash
uv run python scripts/collect_corpus.py --libraries requests httpx \
  --out evaluation/new-selection.json
```

For semantic and hybrid searches, prepare embeddings for the exact selected IDs:

```bash
uv run --extra semantic python - <<'PY'
import json
import subprocess
from pathlib import Path

selection = json.loads(Path('evaluation/selection-30.json').read_text())
command = ['uv', 'run', '--extra', 'semantic', 'liblens', 'prepare-embeddings']
for snapshot_id in selection.values():
    command.extend(['--snapshot', snapshot_id])
subprocess.run(command, check=True)
PY
```

The model must first be prepared as described in the root README. To generate
judgment sheets, use `selection-30.json` with the `collect` command below and a
new output directory. Do not reuse the previous five-library sheets for this run.

`diagnostic_queries.json` contains four proposed unsupported requests, separate
from the 48 ranking queries. Check that they are unsupported against the final
frozen corpus before using them, and report their recommendations separately;
do not include these queries in the ranking benchmark or its aggregate metrics.

## Judging protocol

The unit of judgment is a **library for a query**, not a passage. Evaluate whether
that library's documented capabilities address the request. Use the same evidence
standard for every candidate; consult its official documentation when its name and
description are insufficient. The sheet hides retrieval mode, score, and rank, and
shows a consistent library description rather than mode-specific retrieved passages.
It therefore does not evaluate the quality of the returned evidence.

- **2:** directly and substantially supports the requested task.
- **1:** partially useful or supports only part of the request.
- **0:** does not meaningfully support the request, or the documentation does not
  establish support after reasonable inspection.

Before full judging, have the team independently score a few examples, discuss
ambiguous cases, and agree on how to apply the rubric. Assign every candidate to
two distinct people; each fills a separate copy without seeing the other's grades.
Keep the two completed CSV files and record source URLs or rationale in each
library's `comment_N` column.
The sheet contains the union of top-10 library results from all selected modes,
deduplicated by query and library. Each row is one query, with candidate libraries
in shuffled order. Keep query text and library slugs unchanged, and use the
matching run.json when scoring.
Pooling can miss relevant libraries that no mode
returns; unjudged libraries count as zero in the existing metric implementation.

Discuss disagreements and record final grades by query ID and library slug, for
example `{"dev-01": {"pymupdf": 2}}`. Keep a separate record of the decision
and rationale. Both original ratings remain required. Do not share `run.json` with
judges before they finish: it contains the mode-specific rankings and candidate map.
The script does not enforce independent work; coordination is a team responsibility.

## Reproduction

1. Follow the root README setup, obtain the frozen bundles and create a JSON selection
   mapping each library slug to its exact snapshot ID, for example
   `{"pymupdf": "<64-character snapshot ID>"}`. The team must agree on the corpus,
   modes, queries and settings before collecting held-out results. Snapshot IDs and
   the query list are saved in `run.json`; bundles are not committed with this repo.
2. For semantic or hybrid modes, follow the root README's semantic setup and prepare
   embeddings for **every selected snapshot**. Use the same model/cache across runs.
3. Run from the repository root (replace paths with your own):

   ```bash
   uv run --extra semantic python scripts/benchmark.py collect \
     --selection evaluation/selection-30.json --queries evaluation/queries.json \
     --split development --out evaluation/output/dev
   ```

   For a BM25-only pilot without the optional model, add `--modes bm25`. The default
   compares BM25, semantic and hybrid, with top 10, BM25 k1=1.2/b=0.75 and RRF k=60.
   Run `collect --help` for configuration and cache options. The query category is a
   reporting label; searches are deliberately **not** filtered by category.
   After the corpus and settings are frozen, run the held-out set separately with
   `--queries evaluation/heldout_queries.json --split held-out` and a different
   output directory. Run diagnostics separately and inspect their recommendations;
   do not combine their results with the ranking report.
4. Give two assigned judges separate copies of `judgment_sheet.csv`. Each enters a
   unique `judge` name on every row and grade 0–2 for each listed library. Save as separate CSV files.
   Once disputes are resolved, run:

   ```bash
   uv run python scripts/benchmark.py score --run evaluation/output/dev/run.json \
     --judgments evaluation/output/dev/judge1.csv evaluation/output/dev/judge2.csv \
     --adjudication evaluation/output/dev/adjudication.json \
     --out evaluation/output/dev/report.json
   ```

   Omit `--adjudication` if there are no disagreements. Scoring fails on missing,
   duplicate, or disagreeing ratings without a decision. The report includes final
   qrels, per-query and macro nDCG@10, precision@10, exclusions, and group summaries.

The nDCG implementation uses linear gains and log2(rank+1) discount. Queries with no
judgments or zero ideal DCG are excluded from the nDCG mean and reported explicitly.
Precision uses a fixed denominator of 10; with six libraries its maximum is 0.6.
Inspect `run.json` alongside `report.json` for settings, rankings, timings and
candidate mapping. Digests identify the saved inputs, but are not proof of no leakage
or of retrieval provenance. Retain raw outputs, judgments, adjudications, frozen
bundles, model assets, and software versions for another teammate to reproduce.

Latency samples measure `index.search` including query encoding, excluding index/model
loading. Each query/mode gets one warmup and three measured repetitions by default;
reports take each query's median, then the median across queries. Hardware, load,
cache state and mode order affect latency; record the machine and avoid concurrent
work for formal measurements. Timings are not expected to reproduce exactly.

## Reporting and release checklist

- [ ] Confirm frozen corpus, library coverage and retrieval settings with owners.
- [ ] Freeze a separate held-out set and document how it was kept out of tuning.
- [ ] Perform independent double judging; resolve and document every disagreement.
- [ ] Run the frozen comparison; report counts, exclusions, overall and grouped
      nDCG@10 and latency, plus representative failures and judgment limitations.
- [ ] Collect setup and component notes from all package owners; review each other's work.
- [ ] Have a teammate use a fresh environment to follow the root README, run tutorial
      searches, prepare required model assets and reproduce the comparison.
- [ ] Archive frozen inputs, raw outputs and final report in an agreed shared location.
