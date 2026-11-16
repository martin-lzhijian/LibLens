"""Collect blinded library judgments and reproduce a fixed retrieval comparison."""
from __future__ import annotations

import argparse
import csv
import hashlib
import json
import platform
import random
import statistics
import sys
import time
from collections import defaultdict
from pathlib import Path

from liblens.corpus_selection import load_bundle_corpora
from liblens.embedding_cache import load_semantic_index
from liblens.embeddings import BGEEncoder
from liblens.evaluation import EvaluationQuery, evaluate_rankings
from liblens.hybrid import HybridIndex
from liblens.lexical import LexicalIndex
from liblens.search import BM25Config, RRFConfig, SearchQuery


def read_json(path):
    return json.loads(path.read_text(encoding="utf-8"))


def write_json(path, value):
    path.write_text(json.dumps(value, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")


def digest(value):
    return hashlib.sha256(json.dumps(value, sort_keys=True, ensure_ascii=False,
                                     separators=(",", ":")).encode()).hexdigest()


def queries_for(path, split):
    items = read_json(path)
    if not isinstance(items, list) or not items:
        raise ValueError("Query file must be a nonempty JSON list")
    ids = [q["id"] for q in items]
    if len(ids) != len(set(ids)) or any(not isinstance(i, str) or not i.strip() for i in ids):
        raise ValueError("Query IDs must be nonempty and unique across splits")
    if any(q.get("split") not in ("development", "held-out") or not q.get("type")
           or not q.get("category") or not q.get("text", "").strip() for q in items):
        raise ValueError("Each query needs split, type, category and text")
    if len({q["text"] for q in items}) != len(items):
        raise ValueError("Query texts must be unique")
    selected = [q for q in items if q["split"] == split]
    if not selected:
        raise ValueError(f"No queries in split {split}")
    for q in selected:
        EvaluationQuery(text=q["text"], category=q["category"])
    return selected


def load_context(args):
    selection = read_json(args.selection)
    if not isinstance(selection, dict) or not selection:
        raise ValueError("Selection must map library slugs to exact snapshot IDs")
    corpora = load_bundle_corpora(args.bundle_dir, snapshot_ids=tuple(selection.values()))
    actual = {c.manifest.capture.spec.library.slug: c.snapshot_id for c in corpora}
    if actual != selection:
        raise ValueError("Snapshot selection does not match loaded libraries")
    lexical = LexicalIndex(corpora)
    indices = {"bm25": lexical}
    encoder = None
    if any(mode != "bm25" for mode in args.modes):
        encoder = BGEEncoder(model_cache_dir=args.model_cache)
        semantic = load_semantic_index(corpora, cache_dir=args.embedding_cache, encoder=encoder)
        indices.update(semantic=semantic, hybrid=HybridIndex(lexical, semantic))
    return selection, indices, encoder


def search(index, mode, query, scoring, rrf):
    if mode == "bm25":
        return index.search(query, scoring=scoring)
    if mode == "hybrid":
        return index.search(query, scoring=scoring, rrf=rrf)
    return index.search(query)


def collect(args):
    queries = queries_for(args.queries, args.split)
    selection, indices, encoder = load_context(args)
    scoring, rrf = BM25Config(k1=args.k1, b=args.b), RRFConfig(k=args.rrf_k)
    rankings, timings, candidates = {}, {}, {}
    for q in queries:
        request = SearchQuery(text=q["text"], top_k=10, evidence_k=1)
        rankings[q["id"]], timings[q["id"]] = {}, {}
        for mode in args.modes:
            index = indices[mode]
            for _ in range(args.warmup):
                search(index, mode, request, scoring, rrf)
            samples = []
            for _ in range(args.repeats):
                start = time.perf_counter_ns()
                response = search(index, mode, request, scoring, rrf)
                samples.append((time.perf_counter_ns() - start) / 1_000_000)
            rankings[q["id"]][mode] = list(response.ranking())
            timings[q["id"]][mode] = samples
            for hit in response.hits:
                key = (q["id"], hit.library.slug)
                if key not in candidates:
                    candidates[key] = {"query_id": q["id"], "query": q["text"],
                                       "library": hit.library.name, "slug": hit.library.slug,
                                       "description": hit.library.description}
    # Candidate columns are shuffled independently of retrieval rank.
    rng = random.Random(args.seed)
    groups = {}
    for query in queries:
        group = [row for (query_id, _), row in candidates.items() if query_id == query["id"]]
        rng.shuffle(group)
        groups[query["id"]] = group
    max_candidates = max((len(group) for group in groups.values()), default=0)
    args.out.mkdir(parents=True, exist_ok=True)
    with (args.out / "judgment_sheet.csv").open("w", newline="", encoding="utf-8") as f:
        fields = ["query", "judge"]
        for i in range(1, max_candidates + 1):
            fields.extend([f"library_{i}", f"description_{i}", f"grade_{i}", f"comment_{i}"])
        writer = csv.DictWriter(f, fieldnames=fields)
        writer.writeheader()
        for query in queries:
            row = {"query": query["text"]}
            for i, candidate in enumerate(groups[query["id"]], 1):
                row[f"library_{i}"] = candidate["slug"]
                row[f"description_{i}"] = candidate["description"]
            writer.writerow(row)
    private = [{"query_id": query_id, "slug": slug} for query_id, slug in candidates]
    payload = {"version": 1, "split": args.split, "queries": queries, "selection": selection,
               "query_digest": digest(queries), "selection_digest": digest(selection),
               "modes": args.modes, "settings": {"k": 10, "evidence_k": 1, "bm25": scoring.model_dump(),
               "rrf": rrf.model_dump(), "embedding": encoder.config.model_dump(mode="json") if encoder else None},
               "timing": {"warmup": args.warmup, "repeats": args.repeats, "unit": "ms",
                          "scope": "index.search, including query encoding; excludes index/model loading"},
               "runtime": {"python": sys.version, "platform": platform.platform()},
               "rankings": rankings, "latency_ms": timings, "candidates": private}
    write_json(args.out / "run.json", payload)
    print(f"Created {len(candidates)} candidates in {args.out}; give each judge a copy of judgment_sheet.csv.")


def score(args):
    run = read_json(args.run)
    judgments = defaultdict(dict)
    query_by_text = {q["text"]: q["id"] for q in run["queries"]}
    if len(query_by_text) != len(run["queries"]):
        raise ValueError("Query texts must be unique")
    candidates = {(c["query_id"], c["slug"]) for c in run["candidates"]}
    for path in args.judgments:
        with path.open(newline="", encoding="utf-8-sig") as f:
            reader = csv.DictReader(f)
            library_fields = [field for field in reader.fieldnames or [] if field.startswith("library_")]
            for row in reader:
                query_id = query_by_text.get(row["query"])
                judge = row["judge"].strip()
                if query_id is None or not judge:
                    raise ValueError(f"Invalid query or judge in {path}")
                for field in library_fields:
                    slug = row[field].strip()
                    suffix = field.removeprefix("library_")
                    grade = row.get(f"grade_{suffix}", "").strip()
                    if not slug and not grade:
                        continue
                    key = (query_id, slug)
                    if key not in candidates or grade not in ("0", "1", "2"):
                        raise ValueError(f"Invalid judgment in {path}: {query_id}, {slug}")
                    if judge in judgments[key]:
                        raise ValueError(f"Duplicate judge {judge} for {query_id}, {slug}")
                    judgments[key][judge] = int(grade)
    adjudicated = read_json(args.adjudication) if args.adjudication else {}
    if not isinstance(adjudicated, dict):
        raise ValueError("Adjudication must map query IDs to library grades")
    decisions = {}
    for query_id, grades in adjudicated.items():
        if not isinstance(grades, dict):
            raise ValueError("Adjudication must map query IDs to library grades")
        for slug, grade in grades.items():
            if (query_id, slug) not in candidates or type(grade) is not int or grade not in (0, 1, 2):
                raise ValueError("Invalid adjudication")
            decisions[(query_id, slug)] = grade
    qrels = {q["id"]: {} for q in run["queries"]}
    disagreements = []
    for query_id, slug in sorted(candidates):
        key = (query_id, slug)
        grades = list(judgments[key].values())
        if len(grades) != 2:
            raise ValueError(f"{query_id}, {slug} needs exactly two independent judges, got {len(grades)}")
        if grades[0] != grades[1]:
            disagreements.append({"query_id": query_id, "library": slug})
            if key not in decisions:
                raise ValueError(f"Disagreement for {query_id}, {slug}; provide adjudication JSON")
        qrels[query_id][slug] = decisions.get(key, grades[0])
    report = {"split": run["split"], "query_digest": run["query_digest"],
              "selection_digest": run["selection_digest"], "qrels_digest": digest(qrels),
              "disagreements": disagreements, "qrels": qrels, "modes": {}}
    for mode in run["modes"]:
        rankings = {q["id"]: run["rankings"][q["id"]][mode] for q in run["queries"]}
        metrics = evaluate_rankings(rankings, qrels, k=10)
        per_query = {m.query_id: m.value for m in metrics.ndcg.per_query}
        groups = {}
        for field in ("category", "type"):
            groups[field] = {}
            for label in sorted({q[field] for q in run["queries"]}):
                ids = [q["id"] for q in run["queries"] if q[field] == label]
                values = [per_query[i] for i in ids if i in per_query]
                times = [statistics.median(run["latency_ms"][i][mode]) for i in ids]
                groups[field][label] = {"query_count": len(ids), "ndcg_count": len(values),
                                         "ndcg_mean": statistics.mean(values) if values else None,
                                         "median_query_latency_ms": statistics.median(times)}
        times = [statistics.median(run["latency_ms"][q["id"]][mode]) for q in run["queries"]]
        report["modes"][mode] = {"metrics": metrics.model_dump(mode="json"),
                                  "median_query_latency_ms": statistics.median(times), "groups": groups}
    write_json(args.out, report)
    print(f"Wrote {args.out}; {len(disagreements)} disagreements adjudicated.")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest="command", required=True)
    run = sub.add_parser("collect")
    run.add_argument("--selection", type=Path, required=True)
    run.add_argument("--queries", type=Path, default=Path("evaluation/queries.json"))
    run.add_argument("--split", choices=("development", "held-out"), required=True)
    run.add_argument("--bundle-dir", type=Path, default=Path("data/bundles"))
    run.add_argument("--model-cache", type=Path, default=Path("data/models"))
    run.add_argument("--embedding-cache", type=Path, default=Path("data/embeddings"))
    run.add_argument("--modes", nargs="+", choices=("bm25", "semantic", "hybrid"), default=["bm25", "semantic", "hybrid"])
    run.add_argument("--k1", type=float, default=1.2)
    run.add_argument("--b", type=float, default=0.75)
    run.add_argument("--rrf-k", type=int, default=60)
    run.add_argument("--warmup", type=int, default=1)
    run.add_argument("--repeats", type=int, default=3)
    run.add_argument("--seed", type=int, default=410)
    run.add_argument("--out", type=Path, required=True)
    run.set_defaults(func=collect)
    result = sub.add_parser("score")
    result.add_argument("--run", type=Path, required=True)
    result.add_argument("--judgments", type=Path, nargs="+", required=True)
    result.add_argument("--adjudication", type=Path)
    result.add_argument("--out", type=Path, required=True)
    result.set_defaults(func=score)
    args = parser.parse_args()
    if args.command == "collect" and (args.warmup < 0 or args.repeats < 1 or len(args.modes) != len(set(args.modes))):
        parser.error("warmup must be nonnegative, repeats positive, and modes unique")
    args.func(args)


if __name__ == "__main__":
    main()
