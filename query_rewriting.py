"""Rewrite a question into one or more retrieval queries, then optionally search.

Scientific questions are conversational ("What dataset do they use?"). BM25 and
dense search both do better with a short content query, and compound questions
are easier to hit when each clause is searched on its own. This module builds
those queries offline (no extra model or API) and, when a retriever is passed
in, searches each rewrite and fuses the rankings with reciprocal rank fusion.

Statements, such as SciFact claims, are left unchanged.

Usage:
    python3 query_rewriting.py qasper
    python3 query_rewriting.py scifact --split test

Output in data/runs/:
    <name>_rewritten_queries.jsonl    one line per question: original text and rewrites
"""
from __future__ import annotations

import argparse
import json
import re
from pathlib import Path
from typing import Any, Iterable

from hybrid_retrieval import reciprocal_rank_fusion
from retrievers import SearchResult


_WHITESPACE = re.compile(r"\s+")
_LEADING_QUESTION = re.compile(
    r"^(?:please\s+)?(?:"
    r"what|which|who|whom|whose|where|when|why|how|"
    r"is|are|was|were|do|does|did|can|could|should|would"
    r")\b[\s,:-]*",
    re.IGNORECASE,
)
# Function words dropped only from the keyword variant. Content words stay.
_KEYWORD_DROP = frozenset({
    "a", "an", "the", "of", "to", "in", "on", "for", "and", "or", "with",
    "what", "which", "who", "whom", "whose", "where", "when", "why", "how",
    "is", "are", "was", "were", "do", "does", "did", "can", "could", "should",
    "would", "be", "been", "being", "they", "their", "them", "it", "its",
    "this", "that", "these", "those", "there", "we", "our", "you", "your",
})


def _normalize(text: str) -> str:
    return _WHITESPACE.sub(" ", text).strip()


def is_question(text: str) -> bool:
    """True when the text is phrased as a question rather than a claim."""
    stripped = text.strip()
    if stripped.endswith("?"):
        return True
    return bool(_LEADING_QUESTION.match(stripped))


def keyword_query(text: str) -> str:
    """Content words of a question, in their original order."""
    cleaned = text.strip().rstrip("?").strip()
    previous = None
    while previous != cleaned:
        previous = cleaned
        cleaned = _LEADING_QUESTION.sub("", cleaned).strip()
    tokens = [
        token for token in re.findall(r"\w+", cleaned, flags=re.UNICODE)
        if token.lower() not in _KEYWORD_DROP
    ]
    return " ".join(tokens)


def decompose_query(text: str) -> list[str]:
    """Split a compound question on a single 'and' when both clauses are substantial."""
    body = text.strip().rstrip("?").strip()
    parts = re.split(r"\s+and\s+", body, maxsplit=1, flags=re.IGNORECASE)
    if len(parts) != 2:
        return []
    clauses = [_normalize(part) for part in parts]
    if any(len(clause.split()) < 3 for clause in clauses):
        return []
    return clauses


def rewrite_query(text: str) -> list[str]:
    """Return retrieval queries for ``text``, with the original first.

    Questions get a keyword form and, when they contain two clauses, each
    clause. Claims and other statements return only the original text.
    Duplicates that differ only by case or a trailing question mark are dropped.
    """
    original = _normalize(text)
    if not original:
        return []
    if not is_question(original):
        return [original]

    variants = [original]
    keyword = keyword_query(original)
    if keyword:
        variants.append(keyword)
    variants.extend(decompose_query(original))

    seen: set[str] = set()
    unique: list[str] = []
    for variant in variants:
        key = variant.rstrip("?").strip().lower()
        if not key or key in seen:
            continue
        seen.add(key)
        unique.append(variant)
    return unique


def search_rewritten(
    retriever,
    text: str,
    k: int = 10,
    doc_ids: Iterable[str] | None = None,
    rank_constant: int = 60,
) -> list[SearchResult]:
    """Search every rewrite and fuse the chunk rankings with RRF.

    The returned score is the fused score. Rank is the fused rank. The chunk
    payload comes from the rewrite that ranked that chunk highest.
    """
    queries = rewrite_query(text)
    if not queries:
        return []

    per_query = [retriever.search(query, k=k, doc_ids=doc_ids) for query in queries]
    fused = reciprocal_rank_fusion(
        {query: [result.chunk_id for result in results] for query, results in zip(queries, per_query)},
        rank_constant=rank_constant,
        top_k=k,
    )
    best_by_chunk: dict[str, SearchResult] = {}
    for results in per_query:
        for result in results:
            current = best_by_chunk.get(result.chunk_id)
            if current is None or result.rank < current.rank:
                best_by_chunk[result.chunk_id] = result

    return [
        SearchResult(
            chunk_id=str(candidate.chunk_id),
            doc_id=best_by_chunk[str(candidate.chunk_id)].doc_id,
            score=candidate.score,
            rank=rank,
            chunk=best_by_chunk[str(candidate.chunk_id)].chunk,
        )
        for rank, candidate in enumerate(fused, start=1)
        if str(candidate.chunk_id) in best_by_chunk
    ]


def read_jsonl(path: Path) -> list[dict[str, Any]]:
    with path.open("r", encoding="utf-8") as jsonl_file:
        return [json.loads(line) for line in jsonl_file if line.strip()]


def load_questions(dataset: str, split: str, data_dir: Path) -> list[dict[str, str]]:
    """Questions as {query_id, text}, matching baselines.load_queries."""
    if dataset == "qasper":
        return [
            {"query_id": qa["question_id"], "text": qa["question"]}
            for qa in read_jsonl(data_dir / f"qasper_{split}_qas.jsonl")
        ]
    return [
        {"query_id": query["query_id"], "text": query["text"]}
        for query in read_jsonl(data_dir / f"beir_{dataset}_{split}_queries.jsonl")
    ]


def write_rewrites(
    dataset: str,
    split: str = "test",
    data_dir: str | Path = "data",
) -> Path:
    """Rewrite every question and write ``data/runs/<name>_rewritten_queries.jsonl``."""
    data_dir = Path(data_dir)
    name = f"qasper_{split}" if dataset == "qasper" else f"beir_{dataset}_{split}"
    questions = load_questions(dataset, split, data_dir)
    runs_dir = data_dir / "runs"
    runs_dir.mkdir(parents=True, exist_ok=True)
    output_path = runs_dir / f"{name}_rewritten_queries.jsonl"

    with output_path.open("w", encoding="utf-8") as output_file:
        for question in questions:
            rewrites = rewrite_query(question["text"])
            output_file.write(json.dumps({
                "query_id": question["query_id"],
                "query": question["text"],
                "rewrites": rewrites,
            }) + "\n")

    print(f"Wrote {len(questions)} rewritten queries to {output_path}")
    return output_path


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("dataset", choices=["qasper", "scifact"])
    parser.add_argument("--split", default="test")
    parser.add_argument("--data-dir", default="data")
    args = parser.parse_args()
    write_rewrites(args.dataset, args.split, args.data_dir)


if __name__ == "__main__":
    main()
