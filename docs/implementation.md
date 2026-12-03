# LibraryLens Implementation

LibraryLens helps developers discover Python libraries by describing a task. It searches a prepared collection of library documentation and returns ranked libraries with supporting passages.

## Data preparation and search

```mermaid
flowchart TD
    subgraph preparation["1. Prepare the data"]
        A["Library documentation"] --> B["Capture and save source pages"]
        B --> C["Extract and structure content"]
        C --> D["Create heading-aware passages"]
        D --> E["Save corpus snapshots"]
        E --> F["Build BM25 index when loaded"]
        E --> G["Generate and save passage embeddings"]
        G --> H["Load semantic search index"]
    end

    subgraph search["2. Search"]
        I["User enters a query"] --> J["Web interface and API"]
        J --> K{"Retrieval mode"}
        K --> L["BM25 search"]
        K --> M["Semantic search"]
        K --> N["Hybrid search"]
        F --> L
        H --> M
        L --> O["BM25 library ranking"]
        M --> P["Semantic library ranking"]
        O --> N
        P --> N
        O --> Q["Ranked libraries and evidence"]
        P --> Q
        N --> Q
        Q --> R["Display results in the web interface"]
    end

```

### Prepare the data

**Capture and extract.** The collection pipeline captures selected documentation pages and saves source artifacts. It uses Beautiful Soup to identify the document's main content and extract structured blocks such as headings, paragraphs, lists, tables, and code. It preserves information needed to trace the content back to its source.

**Create passages.** The passage builder groups blocks by heading and size, with a default target of 350 words. It keeps blocks together, so an individual passage can exceed that target. Each passage retains its document and heading information for evidence display.

**Save snapshots.** Each bundle contains library metadata, structured documents, passages, a manifest, and saved source artifacts. Snapshot IDs and selection files identify the exact data used in a run. The public grader package contains 30 selected library snapshots, local evidence pages, precomputed passage embeddings, and the BGE model files. It is a curated corpus: see its [documentation](../evaluation/grader-2026-12-01/README.md) for sources and coverage.

Relevant code: [capture](../src/liblens/crawl.py), [extraction](../src/liblens/extract.py), [passage generation](../src/liblens/passages.py), and [corpus selection](../src/liblens/corpus_selection.py).

### Search and rank libraries

The application loads the selected snapshots and builds a BM25 index from their passages. It loads the saved embeddings for semantic search; the BGE model encodes each incoming query. The three retrieval modes use the same selected corpus:

- **BM25** ranks passages using lexical matches between the query and documentation.
- **Semantic** compares the query embedding with passage embeddings using cosine similarity.
- **Hybrid** combines the BM25 and semantic *library rankings* using reciprocal rank fusion (RRF).

For each individual retriever, passages are grouped by library, and the library's best-scoring passage determines its rank. Hybrid fusion combines those library rankings, so a library does not receive multiple fusion contributions simply because it has more passages. Supporting passages remain available for display. Searches can also be restricted to a selected category.

Relevant code: [BM25](../src/liblens/lexical.py), [embeddings](../src/liblens/embeddings.py), [semantic retrieval](../src/liblens/semantic.py), [hybrid fusion](../src/liblens/hybrid.py), and [retrieval service](../src/liblens/service.py).

### API and interface

The web interface sends the user's query, retrieval mode, category, and result limits to the FastAPI backend. The backend runs the selected search and returns ranked libraries, scores, and supporting evidence. The interface displays library descriptions, documentation passages, source links, and code examples where available.

Relevant code: [API](../src/liblens/api.py) and [web interface](../src/liblens/web/).

## Evaluation

```mermaid
flowchart LR
    A["Prepare queries"] --> B["Collect rankings and timings<br/>for each retrieval mode"]
    B --> C["Pool candidate libraries"]
    C --> D["Judge relevance and resolve disagreements"]
    D --> E["Calculate nDCG@10"]
    B --> F["Summarize search latency"]
```

The benchmark runner searches a set of queries with each retrieval mode and records rankings and timings. For each query, it pools the top results into a candidate sheet for relevance judgments. The scoring step combines the rankings with those judgments to calculate nDCG@10 and summarize search latency.

The published [held-out evaluation report](../evaluation/held-out-results.md) describes its corpus, results, and limitations. It uses the original 30-library snapshots, which differ from the public grader package. Its judgments include one human judge and an AI-drafted second set; they are not two independent human assessments.

Relevant code and instructions: [benchmark runner](../scripts/benchmark.py), [evaluation metrics](../src/liblens/evaluation.py), and [evaluation guide](../evaluation/README.md).

For installation and usage instructions, see the project [README](../README.md).
