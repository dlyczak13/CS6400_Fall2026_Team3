"""Hybrid retrieval pipeline and its ablations.

    question -> query rewriting -> BM25 + dense for every rewrite -> RRF -> cross-encoder reranking

Each configuration turns stages on or off, so their contributions can be compared
with the BM25 and dense baselines:

    hybrid                BM25 + dense, fused with RRF
    hybrid_rules          + rule-based query rewriting
    hybrid_llm            + LLM query rewriting
    hybrid_rerank         + cross-encoder reranking
    hybrid_rules_rerank   + rule-based rewriting and reranking
    full                  + LLM rewriting and reranking (the proposed system)

Usage: python3 pipeline.py <qasper | scifact> [--split test] [--configs ...] [--limit N]
Example: python3 pipeline.py qasper --configs hybrid hybrid_rerank full

Inputs and metrics are the same as baselines.py, and so is the run file format,
so answer_generation.py reads the pipeline's run files directly.

Outputs in data/runs/:
    <dataset>_<split>_<config>.jsonl   one line per question: ranked results + latency
    <dataset>_<split>_pipeline.json    metrics and per-stage latency for each configuration

Fusion: for the original question and each rewrite, the top ``candidates`` chunks
from BM25 and from dense retrieval (at least the number requested) are ranked
lists for RRF (k = 60). The cross-encoder then rescores the top ``rerank_depth``
fused chunks against the original question; any further chunks keep their RRF order.
"""
from __future__ import annotations

import argparse
import json
import time
from pathlib import Path
from typing import Any, Callable, Iterable

from baselines import latency_stats, load_queries, run_method
from cross_encoder import Reranker
from hybrid_retrieval import reciprocal_rank_fusion
from query_rewriting import LLMQueryRewriter, rewrite_query
from retrievers import BM25Retriever, DenseRetriever, SearchResult


CANDIDATES_PER_LIST = 25
RERANK_DEPTH = 100
RRF_K = 60

# config -> (query rewriting, cross-encoder reranking)
CONFIGS: dict[str, tuple[str | None, bool]] = {
    "hybrid": (None, False),
    "hybrid_rules": ("rules", False),
    "hybrid_llm": ("llm", False),
    "hybrid_rerank": (None, True),
    "hybrid_rules_rerank": ("rules", True),
    "full": ("llm", True),
}


class HybridPipeline:
    """Same search interface as the retrievers, so baselines.run_method can score it."""

    def __init__(
        self,
        bm25: BM25Retriever,
        dense: DenseRetriever,
        rewriter: Callable[[str], list[str]] | None = None,
        reranker: Reranker | None = None,
        candidates: int = CANDIDATES_PER_LIST,
        rerank_depth: int = RERANK_DEPTH,
        rank_constant: int = RRF_K,
    ) -> None:
        self.bm25, self.dense = bm25, dense
        self.rewriter, self.reranker = rewriter, reranker
        self.candidates, self.rerank_depth, self.rank_constant = candidates, rerank_depth, rank_constant
        # Both retrievers load the same chunks.jsonl, so either can serve chunk lookups.
        self.chunks = bm25.chunks
        self.candidate_rows = bm25.candidate_rows
        self.timings: list[dict[str, float]] = []

    def search(self, query: str, k: int = 10, doc_ids: Iterable[str] | None = None) -> list[SearchResult]:
        start = time.perf_counter()
        queries = self.rewriter(query) if self.rewriter else [query]
        rewritten = time.perf_counter()

        depth = max(k, self.candidates)
        rankings: dict[str, list[str]] = {}
        by_chunk: dict[str, SearchResult] = {}
        for index, text in enumerate(queries):
            for name, retriever in (("bm25", self.bm25), ("dense", self.dense)):
                results = retriever.search(text, k=depth, doc_ids=doc_ids)
                rankings[f"{name}:{index}"] = [result.chunk_id for result in results]
                for result in results:
                    by_chunk.setdefault(result.chunk_id, result)
        fused = [
            (by_chunk[str(candidate.chunk_id)], candidate.score)
            for candidate in reciprocal_rank_fusion(rankings, rank_constant=self.rank_constant)
        ]
        retrieved = time.perf_counter()

        if self.reranker:
            head = [result for result, _ in fused[:self.rerank_depth]]
            fused = self.reranker.rerank(query, head) + fused[self.rerank_depth:]
        reranked = time.perf_counter()

        self.timings.append({
            "rewrite": (rewritten - start) * 1000,
            "retrieval_and_fusion": (retrieved - rewritten) * 1000,
            "rerank": (reranked - retrieved) * 1000,
        })
        return [
            SearchResult(chunk_id=result.chunk_id, doc_id=result.doc_id, score=float(score), rank=rank,
                         chunk=result.chunk)
            for rank, (result, score) in enumerate(fused[:k], start=1)
        ]


def build_pipeline(config: str, bm25: BM25Retriever, dense: DenseRetriever,
                   llm_rewriter: LLMQueryRewriter | None = None,
                   reranker: Reranker | None = None) -> HybridPipeline:
    rewriting, rerank = CONFIGS[config]
    rewriter = {"rules": rewrite_query, "llm": llm_rewriter, None: None}[rewriting]
    return HybridPipeline(bm25, dense, rewriter=rewriter, reranker=reranker if rerank else None)


def run_pipeline(
    dataset: str,
    split: str = "test",
    configs: Iterable[str] = tuple(CONFIGS),
    data_dir: str | Path = "data",
    index_dir: str | Path | None = None,
    limit: int | None = None,
    chat_model=None,
) -> dict[str, Any]:
    """Run and score each configuration. ``chat_model`` (llm.ChatModel) is shared with answer generation."""
    configs = list(configs)
    data_dir = Path(data_dir)
    name = f"qasper_{split}" if dataset == "qasper" else f"beir_{dataset}_{split}"
    index_dir = Path(index_dir) if index_dir else data_dir / "indexes" / name
    runs_dir = data_dir / "runs"
    runs_dir.mkdir(parents=True, exist_ok=True)

    queries = load_queries(dataset, split, data_dir)[:limit]
    print(f"Loaded {len(queries)} {dataset} {split} queries; index: {index_dir}")

    bm25, dense = BM25Retriever(index_dir), DenseRetriever(index_dir)
    llm_rewriter = (
        LLMQueryRewriter(chat_model=chat_model) if any(CONFIGS[c][0] == "llm" for c in configs) else None
    )
    reranker = Reranker() if any(CONFIGS[c][1] for c in configs) else None

    report: dict[str, Any] = {"dataset": dataset, "split": split, "index_dir": str(index_dir), "configs": {}}
    for config in configs:
        pipeline = build_pipeline(config, bm25, dense, llm_rewriter, reranker)
        summary = run_method(dataset, pipeline, queries, runs_dir / f"{name}_{config}.jsonl")
        timings = pipeline.timings[1:]  # the first search is run_method's untimed warm-up
        summary["stage_latency"] = {stage: latency_stats([t[stage] for t in timings]) for stage in timings[0]}
        report["configs"][config] = summary
        print(f"{config}: " + json.dumps({k: v for k, v in summary.items() if k != "run_file"}))

    summary_path = runs_dir / f"{name}_pipeline.json"
    if limit is None and summary_path.is_file():
        # Keep results of configurations that were not rerun.
        previous = json.loads(summary_path.read_text(encoding="utf-8"))
        report["configs"] = {**previous.get("configs", {}), **report["configs"]}
    summary_path.write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(f"Pipeline summary saved to {summary_path}")
    return report


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("dataset", choices=["qasper", "scifact"])
    parser.add_argument("--split", default="test")
    parser.add_argument("--configs", nargs="+", choices=list(CONFIGS), default=list(CONFIGS))
    parser.add_argument("--limit", type=int, help="Only the first N questions (default: all)")
    parser.add_argument("--data-dir", default="data")
    parser.add_argument("--index-dir", help="Default: data/indexes/<qasper_<split> | beir_scifact_<split>>")
    args = parser.parse_args()
    run_pipeline(args.dataset, args.split, args.configs, args.data_dir, args.index_dir, args.limit)


if __name__ == "__main__":
    main()
