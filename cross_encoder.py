"""
Uses the CrossEncoder from sentence_transformers to rerank the given documents based
on its relevance to the given query.

The cross-encoder reads the query and each chunk together, so it scores relevance
more precisely than BM25 or dense retrieval, but it is too slow to run over the
whole corpus. It reranks the top candidates from retrieval (see pipeline.py).

Each chunk is scored on the same text that was indexed (title, section name and
chunk text, see build_indexes.index_text). Chunks are at most ~220 MiniLM word
pieces, so query and chunk fit the model's 512-token input.
"""
from __future__ import annotations

from build_indexes import index_text
from retrievers import SearchResult

DEFAULT_MODEL = "cross-encoder/ms-marco-MiniLM-L-6-v2"


class Reranker:
    """Loads the cross-encoder once and reranks retrieval results."""

    def __init__(self, model_name: str = DEFAULT_MODEL, device: str | None = None,
                 max_length: int = 512, batch_size: int = 32) -> None:
        from sentence_transformers import CrossEncoder

        self.model_name = model_name
        self.batch_size = batch_size
        self.model = CrossEncoder(model_name, max_length=max_length, device=device)

    def rerank(self, query: str, docs: list[SearchResult]) -> list[tuple[SearchResult, float]]:
        """Return (result, cross-encoder score) pairs, most relevant first."""
        if not docs:
            return []
        pairs = [(query, index_text(doc.chunk)) for doc in docs]
        scores = self.model.predict(pairs, batch_size=self.batch_size, show_progress_bar=False)
        return sorted(zip(docs, (float(score) for score in scores)), key=lambda x: x[1], reverse=True)


_default_reranker: Reranker | None = None


def cross_encode(query: str, docs: list[SearchResult]) -> list[tuple[SearchResult, float]]:
    """Rerank ``docs`` for ``query`` with the default cross-encoder (loaded on first use)."""
    global _default_reranker
    if _default_reranker is None:
        _default_reranker = Reranker()
    return _default_reranker.rerank(query, docs)
