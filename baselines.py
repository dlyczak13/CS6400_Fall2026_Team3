"""BM25-only and dense-only (MiniLM) retrieval baselines.

Runs every test question through each retriever, saves the ranked results
(run files), and reports retrieval quality and retrieval latency.

Usage: python3 baselines.py <qasper | scifact> [--split test] [--methods bm25 dense]
Example: python3 baselines.py qasper

Inputs (from ingestion and build_indexes.py):
    qasper:  data/qasper_<split>_qas.jsonl, data/indexes/qasper_<split>/
    scifact: data/beir_scifact_<split>_{queries,qrels}.jsonl, data/indexes/beir_scifact_<split>/

Outputs in data/runs/:
    <dataset>_<split>_<method>.jsonl     one line per question: ranked results + latency
    <dataset>_<split>_baselines.json     metrics for each method

Metrics:
    qasper:  scored within the question's paper. Each question is scored against
             each annotator's evidence and the best value per metric is kept
             (QASPER convention). Questions with no body-text evidence
             (unanswerable, or captions only) are skipped.
             - evidence Recall/Precision/F1@k: paragraph level. The predicted
               evidence is every paragraph in the top-k chunks, compared with the
               annotator's gold paragraphs (as in QASPER's evidence F1).
             - MRR@10, nDCG@10: chunk level; a chunk is relevant if it contains a
               gold paragraph. nDCG's ideal ranking puts all of the paper's
               relevant chunks first.
    scifact: Recall@5/10/100, Precision@5/10, MRR@10 and nDCG@10 over documents.
             Chunks are mapped to their document, which takes the rank of its
             best chunk.
    both:    retrieval latency per question (mean, median, P95), in ms.
"""
from __future__ import annotations

import argparse
import json
import math
import time
from collections import defaultdict
from pathlib import Path
from typing import Any

import numpy as np

from retrievers import BM25Retriever, DenseRetriever


QASPER_KS = (1, 3, 5, 10)
QASPER_SEARCH_K = 20
SCIFACT_DOC_K = 100
# Long abstracts are split into several chunks, so fetch extra chunks to fill 100 documents.
SCIFACT_SEARCH_K = 300

RETRIEVERS = {"bm25": BM25Retriever, "dense": DenseRetriever}


def read_jsonl(path: str | Path) -> list[dict[str, Any]]:
    with Path(path).open("r", encoding="utf-8") as jsonl_file:
        return [json.loads(line) for line in jsonl_file if line.strip()]


def load_queries(dataset: str, split: str, data_dir: Path) -> list[dict[str, Any]]:
    """Return queries as {query_id, text, doc_ids, gold} for either dataset."""
    if dataset == "qasper":
        queries = []
        for qa in read_jsonl(data_dir / f"qasper_{split}_qas.jsonl"):
            gold = [a["evidence_paragraph_ids"] for a in qa["answers"] if a["evidence_paragraph_ids"]]
            queries.append({
                "query_id": qa["question_id"],
                "text": qa["question"],
                "doc_ids": [qa["doc_id"]],
                "gold": gold,
            })
        return queries

    qrels: dict[str, dict[str, int]] = defaultdict(dict)
    for qrel in read_jsonl(data_dir / f"beir_{dataset}_{split}_qrels.jsonl"):
        qrels[qrel["query_id"]][qrel["doc_id"]] = qrel["score"]
    return [
        {
            "query_id": query["query_id"],
            "text": query["text"],
            "doc_ids": None,
            "gold": qrels.get(query["query_id"], {}),
        }
        for query in read_jsonl(data_dir / f"beir_{dataset}_{split}_queries.jsonl")
    ]


def reciprocal_rank(relevant: list[bool], k: int) -> float:
    return next((1 / (rank + 1) for rank, is_relevant in enumerate(relevant[:k]) if is_relevant), 0.0)


def binary_ndcg_at_k(relevant: list[bool], num_relevant: int, k: int) -> float:
    dcg = sum(1 / math.log2(rank + 2) for rank, is_relevant in enumerate(relevant[:k]) if is_relevant)
    idcg = sum(1 / math.log2(rank + 2) for rank in range(min(k, num_relevant)))
    return dcg / idcg if idcg else 0.0


def qasper_scores(
    ranked_paragraph_ids: list[list[str]], gold: list[list[str]], paper_paragraph_ids: list[list[str]]
) -> dict[str, float]:
    """Score one question against each annotator's evidence; keep the best value per metric."""
    best: dict[str, float] = defaultdict(float)
    for evidence in map(set, gold):
        relevant = [bool(evidence & set(paragraph_ids)) for paragraph_ids in ranked_paragraph_ids]
        num_relevant = sum(bool(evidence & set(paragraph_ids)) for paragraph_ids in paper_paragraph_ids)
        scores: dict[str, float] = {}
        for k in QASPER_KS:
            found = {pid for paragraph_ids in ranked_paragraph_ids[:k] for pid in paragraph_ids}
            recall = len(evidence & found) / len(evidence)
            precision = len(evidence & found) / len(found) if found else 0.0
            scores[f"evidence_recall@{k}"] = recall
            scores[f"evidence_precision@{k}"] = precision
            scores[f"evidence_f1@{k}"] = f1_score(recall, precision)
        scores["mrr@10"] = reciprocal_rank(relevant, 10)
        scores["ndcg@10"] = binary_ndcg_at_k(relevant, num_relevant, 10)
        for name, value in scores.items():
            best[name] = max(best[name], value)
    return best


def ndcg_at_k(ranked_doc_ids: list[str], relevance: dict[str, int], k: int) -> float:
    dcg = sum(relevance.get(doc_id, 0) / math.log2(rank + 2) for rank, doc_id in enumerate(ranked_doc_ids[:k]))
    ideal = sorted(relevance.values(), reverse=True)[:k]
    idcg = sum(score / math.log2(rank + 2) for rank, score in enumerate(ideal))
    return dcg / idcg if idcg else 0.0


def recall_at_k(ranked_doc_ids: list[str], relevance: dict[str, int], k: int) -> float:
    relevant = {doc_id for doc_id, score in relevance.items() if score > 0}
    return len(relevant & set(ranked_doc_ids[:k])) / len(relevant) if relevant else 0.0

def precision_at_k(ranked_doc_ids: list[str], relevance: dict[str, int], k: int) -> float:
    relevant = {doc_id for doc_id, score in relevance.items() if score > 0}
    return len(relevant & set(ranked_doc_ids[:k])) / k if relevant else 0.0

def f1_score(recall: float, precision: float) -> float:
    return ((2 * recall * precision) / (recall + precision)) if recall + precision > 0 else 0.0


def latency_stats(latencies_ms: list[float]) -> dict[str, float]:
    values = np.array(latencies_ms)
    return {
        "mean_ms": round(float(values.mean()), 2),
        "median_ms": round(float(np.median(values)), 2),
        "p95_ms": round(float(np.percentile(values, 95)), 2),
    }


def run_method(dataset: str, retriever, queries: list[dict[str, Any]], run_path: Path) -> dict[str, Any]:
    search_k = QASPER_SEARCH_K if dataset == "qasper" else SCIFACT_SEARCH_K
    scores: dict[str, list[float]] = defaultdict(list)
    latencies_ms: list[float] = []
    skipped = 0

    # One warm-up search so model loading and first-call setup are not timed.
    retriever.search(queries[0]["text"], k=1, doc_ids=queries[0]["doc_ids"])

    with run_path.open("w", encoding="utf-8") as run_file:
        for query in queries:
            start = time.perf_counter()
            results = retriever.search(query["text"], k=search_k, doc_ids=query["doc_ids"])
            latencies_ms.append((time.perf_counter() - start) * 1000)

            run_file.write(json.dumps({
                "query_id": query["query_id"],
                "query": query["text"],
                "latency_ms": round(latencies_ms[-1], 3),
                "results": [
                    {
                        "rank": result.rank,
                        "chunk_id": result.chunk_id,
                        "doc_id": result.doc_id,
                        "score": round(result.score, 6),
                        "paragraph_ids": result.chunk["paragraph_ids"],
                    }
                    for result in results
                ],
            }) + "\n")

            if dataset == "qasper":
                if not query["gold"]:
                    skipped += 1
                    continue
                ranked = [result.chunk["paragraph_ids"] for result in results]
                paper = [retriever.chunks[row]["paragraph_ids"] for row in retriever.candidate_rows(query["doc_ids"])]
                for name, value in qasper_scores(ranked, query["gold"], paper).items():
                    scores[name].append(value)
            else:
                ranked_docs = list(dict.fromkeys(result.doc_id for result in results))[:SCIFACT_DOC_K]
                relevant = [query["gold"].get(doc_id, 0) > 0 for doc_id in ranked_docs]
                for k in (5, 10, 100):
                    scores[f"recall@{k}"].append(recall_at_k(ranked_docs, query["gold"], k))
                for k in (5, 10):
                    scores[f"precision@{k}"].append(precision_at_k(ranked_docs, query["gold"], k))
                scores["mrr@10"].append(reciprocal_rank(relevant, 10))
                scores["ndcg@10"].append(ndcg_at_k(ranked_docs, query["gold"], 10))

    summary: dict[str, Any] = {name: round(float(np.mean(values)), 4) for name, values in scores.items()}
    summary["num_queries"] = len(queries)
    summary["num_scored"] = len(queries) - skipped
    summary["retrieval_latency"] = latency_stats(latencies_ms)
    summary["run_file"] = str(run_path)
    return summary


def run_baselines(
    dataset: str,
    split: str = "test",
    methods: tuple[str, ...] = ("bm25", "dense"),
    data_dir: str | Path = "data",
    index_dir: str | Path | None = None,
) -> dict[str, Any]:
    data_dir = Path(data_dir)
    name = f"qasper_{split}" if dataset == "qasper" else f"beir_{dataset}_{split}"
    index_dir = Path(index_dir) if index_dir else data_dir / "indexes" / name
    runs_dir = data_dir / "runs"
    runs_dir.mkdir(parents=True, exist_ok=True)

    queries = load_queries(dataset, split, data_dir)
    print(f"Loaded {len(queries)} {dataset} {split} queries; index: {index_dir}")

    report: dict[str, Any] = {"dataset": dataset, "split": split, "index_dir": str(index_dir), "methods": {}}
    for method in methods:
        retriever = RETRIEVERS[method](index_dir)
        summary = run_method(dataset, retriever, queries, runs_dir / f"{name}_{method}.jsonl")
        report["methods"][method] = summary
        print(f"{method}: " + json.dumps({k: v for k, v in summary.items() if k != "run_file"}))

    summary_path = runs_dir / f"{name}_baselines.json"
    summary_path.write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(f"Baseline summary saved to {summary_path}")
    return report


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("dataset", choices=["qasper", "scifact"])
    parser.add_argument("--split", default="test")
    parser.add_argument("--methods", nargs="+", choices=sorted(RETRIEVERS), default=["bm25", "dense"])
    parser.add_argument("--data-dir", default="data")
    parser.add_argument("--index-dir", help="Default: data/indexes/<qasper_<split> | beir_scifact_<split>>")
    args = parser.parse_args()
    run_baselines(args.dataset, args.split, tuple(args.methods), args.data_dir, args.index_dir)


if __name__ == "__main__":
    main()
