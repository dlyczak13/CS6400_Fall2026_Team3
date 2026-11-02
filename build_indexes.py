"""Build the BM25 and dense (MiniLM) indexes for a chunk JSONL file.

Usage: python3 build_indexes.py <chunks.jsonl> [--output data/indexes/<name>]
Example: python3 build_indexes.py data/chunks/qasper_test_parsed_corpus_chunks.jsonl

Writes to the output directory:
    chunks.jsonl            copy of the input chunks (row i = embedding row i)
    bm25.pkl                pickled rank_bm25.BM25Okapi over the chunk text
    dense_embeddings.npy    float32 [num_chunks, 384], L2-normalized
    meta.json               model names, parameters, and counts

Load them with ``retrievers.BM25Retriever`` and ``retrievers.DenseRetriever``.
"""
from __future__ import annotations

import argparse
import json
import pickle
import shutil
import time
from pathlib import Path

import numpy as np
from rank_bm25 import BM25Okapi

from retrievers import bm25_tokenize, load_chunks


DENSE_MODEL = "sentence-transformers/all-MiniLM-L6-v2"


def index_text(chunk: dict) -> str:
    """Text that gets indexed: title and section name give the chunk its context."""
    return f"{chunk['title']}\n{chunk['section_name']}\n{chunk['chunk_text']}"


def build_bm25(chunks: list[dict], output_dir: Path, k1: float, b: float) -> None:
    start = time.perf_counter()
    bm25 = BM25Okapi([bm25_tokenize(index_text(chunk)) for chunk in chunks], k1=k1, b=b)
    with (output_dir / "bm25.pkl").open("wb") as bm25_file:
        pickle.dump(bm25, bm25_file)
    print(f"BM25 index built in {time.perf_counter() - start:.1f}s")


def build_dense(chunks: list[dict], output_dir: Path, model_name: str, batch_size: int, device: str | None) -> None:
    from sentence_transformers import SentenceTransformer

    start = time.perf_counter()
    model = SentenceTransformer(model_name, device=device)
    embeddings = model.encode(
        [index_text(chunk) for chunk in chunks],
        batch_size=batch_size,
        normalize_embeddings=True,
        convert_to_numpy=True,
        show_progress_bar=True,
    ).astype(np.float32)
    np.save(output_dir / "dense_embeddings.npy", embeddings)
    print(f"Dense index built in {time.perf_counter() - start:.1f}s on {model.device}: {embeddings.shape}")


def build_indexes(
    chunks_path: str | Path,
    output_dir: str | Path,
    model_name: str = DENSE_MODEL,
    k1: float = 1.5,
    b: float = 0.75,
    batch_size: int = 64,
    device: str | None = None,
) -> Path:
    chunks_path = Path(chunks_path)
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    chunks = load_chunks(chunks_path)
    print(f"Loaded {len(chunks)} chunks from {chunks_path}")
    shutil.copyfile(chunks_path, output_dir / "chunks.jsonl")

    build_bm25(chunks, output_dir, k1, b)
    build_dense(chunks, output_dir, model_name, batch_size, device)

    meta = {
        "source_chunks": str(chunks_path),
        "num_chunks": len(chunks),
        "num_documents": len({chunk["doc_id"] for chunk in chunks}),
        "bm25": {"k1": k1, "b": b, "tokenizer": "lowercase \\w+"},
        "dense_model": model_name,
        "embedding_dim": 384,
        "normalized": True,
    }
    (output_dir / "meta.json").write_text(json.dumps(meta, indent=2), encoding="utf-8")
    print(f"Indexes saved to {output_dir}")
    return output_dir


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("chunks", help="Chunk JSONL from structure_aware_chunking.py")
    parser.add_argument("--output", help="Index directory (default: data/indexes/<chunks-stem>)")
    parser.add_argument("--model", default=DENSE_MODEL)
    parser.add_argument("--k1", type=float, default=1.5)
    parser.add_argument("--b", type=float, default=0.75)
    parser.add_argument("--batch-size", type=int, default=64)
    parser.add_argument("--device", help="cpu, cuda, or mps (default: auto)")
    args = parser.parse_args()

    chunks_path = Path(args.chunks)
    stem = chunks_path.stem.removesuffix("_parsed_corpus_chunks")
    output_dir = Path(args.output) if args.output else Path("data/indexes") / stem
    build_indexes(chunks_path, output_dir, args.model, args.k1, args.b, args.batch_size, args.device)


if __name__ == "__main__":
    main()
