"""Fuse ranked retrieval results with Reciprocal Rank Fusion (RRF).

Pass chunk IDs from each retriever, for example:

    fused = reciprocal_rank_fusion(
        {"bm25": bm25_chunk_ids[:50], "dense": dense_chunk_ids[:50]},
        rank_constant=60,
        top_k=50,
    )

Each result contains a chunk ID, its fused score, and the rank from each
retriever that returned it. This module does not run retrieval or evaluation.
"""
from __future__ import annotations

from collections.abc import Hashable, Mapping, Sequence
from dataclasses import dataclass


@dataclass(frozen=True)
class FusedCandidate:
    """A candidate's RRF score and its source ranks."""

    chunk_id: Hashable
    score: float
    ranks: Mapping[str, int]


def reciprocal_rank_fusion(
    rankings: Mapping[str, Sequence[Hashable]],
    rank_constant: int = 60,
    top_k: int | None = None,
) -> list[FusedCandidate]:
    """Combine named, ranked chunk-ID lists using ``1 / (k + rank)``.

    Ranks are 1-based. Duplicate chunk IDs in a ranking only contribute their
    first rank. Ties keep the order in which chunk IDs first appear.
    """
    if rank_constant < 0:
        raise ValueError("rank_constant must be non-negative.")
    if top_k is not None and top_k <= 0:
        raise ValueError("top_k must be positive when provided.")

    scores: dict[Hashable, float] = {}
    source_ranks: dict[Hashable, dict[str, int]] = {}

    for retriever, chunk_ids in rankings.items():
        if not retriever:
            raise ValueError("Retriever names must not be empty.")

        seen: set[Hashable] = set()
        for rank, chunk_id in enumerate(chunk_ids, start=1):
            if chunk_id in seen:
                continue
            seen.add(chunk_id)
            scores[chunk_id] = scores.get(chunk_id, 0.0) + (
                1.0 / (rank_constant + rank)
            )
            source_ranks.setdefault(chunk_id, {})[retriever] = rank

    candidates = [
        FusedCandidate(chunk_id, score, source_ranks[chunk_id])
        for chunk_id, score in scores.items()
    ]
    candidates.sort(key=lambda candidate: candidate.score, reverse=True)

    if top_k is not None:
        return candidates[:top_k]
    return candidates
