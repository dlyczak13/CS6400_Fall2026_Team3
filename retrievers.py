"""Sparse (BM25) and dense (MiniLM) retrievers over a chunk index built by ``build_indexes.py``.

Both retrievers share one interface so later stages (fusion, reranking,
evaluation) can treat them interchangeably:

    retriever.search(query, k=10, doc_ids=None) -> list[SearchResult]

``doc_ids`` restricts the search to chunks from the given documents. QASPER
questions are asked about a single paper, so its evaluation passes that
paper's ``doc_id``; SciFact searches the whole corpus.
"""
from __future__ import annotations

import json
import pickle
import re
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Iterable

import numpy as np


_BM25_TOKEN_PATTERN = re.compile(r"\w+", re.UNICODE)


def bm25_tokenize(text: str) -> list[str]:
    """Lowercased word tokens; shared by index building and querying."""
    return _BM25_TOKEN_PATTERN.findall(text.lower())


@dataclass
class SearchResult:
    chunk_id: str
    doc_id: str
    score: float
    rank: int
    chunk: dict[str, Any]


def load_chunks(path: str | Path) -> list[dict[str, Any]]:
    with Path(path).open("r", encoding="utf-8") as chunk_file:
        return [json.loads(line) for line in chunk_file if line.strip()]


class _ChunkIndex:
    """Chunk metadata and doc_id -> row lookup shared by both retrievers."""

    def __init__(self, index_dir: str | Path) -> None:
        self.index_dir = Path(index_dir)
        self.meta = json.loads((self.index_dir / "meta.json").read_text(encoding="utf-8"))
        self.chunks = load_chunks(self.index_dir / "chunks.jsonl")
        self._rows_by_doc: dict[str, list[int]] = {}
        for row, chunk in enumerate(self.chunks):
            self._rows_by_doc.setdefault(chunk["doc_id"], []).append(row)

    def candidate_rows(self, doc_ids: Iterable[str] | None) -> np.ndarray | None:
        if doc_ids is None:
            return None
        rows = [row for doc_id in doc_ids for row in self._rows_by_doc.get(str(doc_id), [])]
        return np.array(rows, dtype=np.int64)

    def top_k(self, scores: np.ndarray, rows: np.ndarray | None, k: int) -> list[SearchResult]:
        """``scores[i]`` belongs to ``rows[i]`` (or to chunk ``i`` when ``rows`` is None)."""
        if rows is None:
            rows = np.arange(len(scores))
        if len(rows) == 0:
            return []
        k = min(k, len(rows))
        top = np.argpartition(-scores, k - 1)[:k]
        top = top[np.argsort(-scores[top], kind="stable")]
        return [
            SearchResult(
                chunk_id=self.chunks[rows[i]]["chunk_id"],
                doc_id=self.chunks[rows[i]]["doc_id"],
                score=float(scores[i]),
                rank=rank,
                chunk=self.chunks[rows[i]],
            )
            for rank, i in enumerate(top, start=1)
        ]


class BM25Retriever(_ChunkIndex):
    def __init__(self, index_dir: str | Path) -> None:
        super().__init__(index_dir)
        with (self.index_dir / "bm25.pkl").open("rb") as bm25_file:
            self.bm25 = pickle.load(bm25_file)

    def search(self, query: str, k: int = 10, doc_ids: Iterable[str] | None = None) -> list[SearchResult]:
        tokens = bm25_tokenize(query)
        rows = self.candidate_rows(doc_ids)
        if rows is None:
            scores = np.asarray(self.bm25.get_scores(tokens))
        else:
            scores = np.asarray(self.bm25.get_batch_scores(tokens, rows.tolist()))
        return self.top_k(scores, rows, k)


class DenseRetriever(_ChunkIndex):
    def __init__(self, index_dir: str | Path, device: str | None = None) -> None:
        super().__init__(index_dir)
        from sentence_transformers import SentenceTransformer

        self.embeddings = np.load(self.index_dir / "dense_embeddings.npy")
        self.model = SentenceTransformer(self.meta["dense_model"], device=device)

    def search(self, query: str, k: int = 10, doc_ids: Iterable[str] | None = None) -> list[SearchResult]:
        query_embedding = self.model.encode(query, normalize_embeddings=True)
        rows = self.candidate_rows(doc_ids)
        # Embeddings are L2-normalized, so the dot product is cosine similarity.
        matrix = self.embeddings if rows is None else self.embeddings[rows]
        return self.top_k(matrix @ query_embedding, rows, k)
