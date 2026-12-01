# LibLens held-out retrieval evaluation

On 33 held-out queries, hybrid search achieved the highest mean nDCG@10 (0.8570), narrowly ahead of semantic search (0.8522). BM25 scored 0.8002 and returned rankings in a median of 0.54 ms. These results describe Haw’s original 30-library corpus and relevance judgments. The December 1 public grader corpus uses different snapshots.

## Relevance judgments and measurement

Haw rated each query–library pair on a three-point scale, with 0 for irrelevant, 1 for partially relevant, and 2 for directly relevant. Pooling the top ten libraries from each mode produced 453 distinct pairs. **Haw was the sole human judge. The second set of ratings was AI-drafted.** The AI draft differed from Haw on 43 pairs across 24 queries. Every disagreement was resolved in favor of Haw, and all 453 grades used for scoring match his ratings. This run therefore provides no measure of agreement between two independent human judges.

We compared BM25, semantic search with the CPU-based BGE-small-en-v1.5 encoder, and hybrid search with reciprocal rank fusion (k = 60). We calculated nDCG@10 using the 0–2 grades as linear gains and a logarithmic rank discount, then averaged across all 33 queries. Each query had at least one relevant judged library. The ideal ranking uses the judged pool, so the benchmark cannot establish recall across every library.

## Results

| Search mode | Mean nDCG@10 | Median search latency |
|---|---:|---:|
| BM25 | 0.8002 | 0.54 ms |
| Semantic | 0.8522 | 39.71 ms |
| Hybrid | 0.8570 | 41.48 ms |

After one warm-up per query and mode, the benchmark timed three index searches and took their median. The table reports the median of those query medians. Timings include query encoding and exclude index and model loading. Haw’s run recorded Python 3.13.13 on ARM64 macOS 26.6.2. Browser rendering and network transit fall outside the timing window.

Hybrid gained 0.0568 nDCG@10 over BM25. Compared with semantic search, its gain was 0.0048 at an additional 1.77 ms of median latency. That small observed lead warrants caution given the 33-query sample and single human judge.

### Mean nDCG@10 by category and query type

| Group | Queries | BM25 | Semantic | Hybrid |
|---|---:|---:|---:|---:|
| Data pipelines and workflow orchestration | 6 | 0.825 | 0.950 | 0.950 |
| Databases and storage | 6 | 0.808 | 0.839 | 0.882 |
| Document parsing and extraction | 5 | 0.864 | 0.835 | 0.861 |
| HTTP and networking | 5 | 0.937 | 0.957 | 0.986 |
| Serialization and validation | 5 | 0.651 | 0.821 | 0.744 |
| Text processing and retrieval | 6 | 0.725 | 0.721 | 0.722 |
| Query type · capability | 6 | 0.683 | 0.808 | 0.801 |
| Query type · constraint | 14 | 0.821 | 0.892 | 0.891 |
| Query type · task | 13 | 0.832 | 0.830 | 0.846 |

### What the rankings got right and wrong

For “Extract links and headings from an HTML document,” semantic and hybrid search both ranked Beautiful Soup first. BM25 ranked PyMuPDF first, which Haw graded irrelevant, and Beautiful Soup second. Hybrid reached 0.853 nDCG@10 on this query, compared with 0.740 for semantic and 0.527 for BM25.

For “Reduce words to their base forms for text analysis,” BM25 ranked spaCy first. Hybrid put pdfplumber first and spaCy second, scoring 0.387 against BM25’s 0.613. Fusion helped with the HTML task but also promoted an irrelevant PDF library on a text-normalization task. These examples describe the returned rankings. Isolating the cause would require inspecting the passages and component scores.

The four unsupported-request diagnostics are outside these 33 ranking queries and are excluded from the aggregates.

[Held-out queries](heldout_queries.json) · [Judging protocol](README.md#judging-protocol) · [Benchmark implementation](../scripts/benchmark.py)
