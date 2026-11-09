"""
rrf_fusion.py: Hybrid retrieval fusion ranking using Reciprocal Rank Fusion (RRF).
Combines BM25 sparse retrieval and Dense embedding indexing results into a 
single consolidated ranked list using RRF scores.

The RRF score is computed as:
    RRF(d) = sum(1 / (smoothing_factor + rank_i))
where rank_i represents the 1-based rank of a chunk from system i (BM25 or Dense).

Usage:
    python3 rrf_fusion.py bm25_results.jsonl dense_results.jsonl --output data/runs/<dataset>_rrf_results.jsonl --top-k 20 --smoothing 60
"""

from __future__ import annotations

import json
from collections import defaultdict
from typing import List, Dict
import argparse
from pathlib import Path

SMOOTHING_FACTOR = 60
TOP_K = 20

def compute_rrf(
        bm25_chunks: List[str], 
        dense_chunks: List[str], 
        top_k: int,
        smoothing_factor: int
) -> List[str]:
    """Computes Reciprocal Rank Fusion for a single query's retrieved chunks."""
    rrf_scores = defaultdict(float)
    
    for rank, chunk_id in enumerate(bm25_chunks, start = 1):
        rrf_scores[chunk_id] += 1.0 / (smoothing_factor + rank)
        
    for rank, chunk_id in enumerate(dense_chunks, start = 1):
        rrf_scores[chunk_id] += 1.0 / (smoothing_factor + rank)
        
    sorted_chunks = sorted(rrf_scores.items(), key = lambda x: x[1], reverse = True)
    return [chunk_id for chunk_id, score in sorted_chunks[:top_k]]

def load_results(jsonl_file: str) -> Dict[str, List[str]]:
    """Loads retrieval results JSONL file mapping query_id -> ordered list of chunk_ids."""
    query_map = {}
    query_results = {}
    with open(jsonl_file, 'r', encoding = 'utf-8') as f:
        for line in f:
            if line.strip():
                record = json.loads(line)
                sorted_results = sorted(record["results"], key = lambda x: x["rank"])
                query_map[record['query_id']] = [r["chunk_id"] for r in sorted_results]
                query_results[record['query_id']] = record['query']
    return query_map, query_results

def run_rrf(
        bm25_path: Path, 
        dense_path: Path, 
        output: Path | None = None,
        top_k: int = TOP_K, 
        smoothing_factor: int = SMOOTHING_FACTOR
) -> None:
    """
    Takes the BM25 and Dense Indexing of a dataset and generates its RRF fusion ranking,
    returning a .jsonl file with the query and its ranked top_k chunk_ids.
    """

    bm25_dataset = bm25_path.stem.removesuffix("_bm25")
    dense_dataset = dense_path.stem.removesuffix("_dense")
        
    if bm25_dataset != dense_dataset:
        print(f"Error: Mismatched datasets/splits provided!")
        print(f"  BM25 stem:  {bm25_dataset}")
        print(f"  Dense stem: {dense_dataset}")
        print("Please provide the BM25 and Dense results for the same dataset and split.")
        return
    
    output_path = (
        output
        if output
        else Path("data/runs") / f"{bm25_dataset}_rrf_results.jsonl"
    )
    
    bm25_data, bm25_queries = load_results(bm25_path)
    dense_data, dense_queries = load_results(dense_path)
    
    all_queries = set(bm25_data.keys()) | set(dense_data.keys())
    query_dict = bm25_queries | dense_queries
    
    output_path.parent.mkdir(parents = True, exist_ok = True)
    
    print(f"Running RRF fusion across {len(all_queries)} queries...")
    with open(output_path, 'w', encoding='utf-8') as f:
        for q_id in all_queries:
            bm25_chunks = bm25_data.get(q_id, [])
            dense_chunks = dense_data.get(q_id, [])
            
            fused_chunks = compute_rrf(bm25_chunks, dense_chunks, top_k, smoothing_factor)
            
            output_record = {
                "query_id": q_id,
                "query": query_dict.get(q_id, ""),
                "fused_results": [{"rank": idx + 1, "chunk_id": cid} for idx, cid in enumerate(fused_chunks)]
            }
            f.write(json.dumps(output_record) + "\n")
            
    print(f"Fused results successfully written to {output_path}!")

def main() -> None:
    parser = argparse.ArgumentParser(
        description = "Perform Reciprocal Rank Fusion (RRF) on BM25 and Dense retrieval outputs.",
        formatter_class = argparse.RawDescriptionHelpFormatter
    )
    parser.add_argument("bm25", type = Path, help = "BM25 results JSONL file path")
    parser.add_argument("dense", type = Path, help = "Dense results JSONL file path")
    parser.add_argument(
        "--output", 
        type = Path,
        help = "Output JSONL path (default: data/runs/<dataset-stem>_rrf_results.jsonl)"
    )
    parser.add_argument("--top-k", type = int, default = TOP_K, help = "Number of top candidates to retain per query")
    parser.add_argument("--smoothing", type = int, default = SMOOTHING_FACTOR, help = "RRF smoothing factor k")
    
    args = parser.parse_args()
    
    run_rrf(args.bm25, args.dense, args.output, args.top_k, args.smoothing)

if __name__ == '__main__':
    main()