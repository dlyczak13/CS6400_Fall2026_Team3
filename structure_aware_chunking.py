"""Create structure-aware chunks from the project's normalized JSONL corpus.

The input schema is the one emitted by ``ingestion_qasper.py`` and
``ingestion_beir.py``. Chunks stay within document sections, prefer paragraph
boundaries, target 300 tokens (within the milestone's 250–400 range), and
overlap adjacent chunks by about 50 tokens.

By default, token counts use a lightweight word/punctuation approximation so
the module works without extra dependencies. Pass ``--tokenizer-model`` to use
a Hugging Face fast tokenizer (for example, the same tokenizer as the embedding
model) for model-specific token counts and offsets.
"""
from __future__ import annotations

import argparse
import json
import re
from pathlib import Path
from typing import Any, Protocol


_TOKEN_PATTERN = re.compile(r"\w+(?:['’\-]\w+)*|[^\w\s]", re.UNICODE)


class OffsetTokenizer(Protocol):
    def offsets(self, text: str) -> list[tuple[int, int]]:
        """Return (start, end) character offsets for each token."""


class RegexTokenizer:
    def offsets(self, text: str) -> list[tuple[int, int]]:
        return [match.span() for match in _TOKEN_PATTERN.finditer(text)]


class HuggingFaceTokenizer:
    def __init__(self, model_name: str) -> None:
        try:
            from transformers import AutoTokenizer
        except ImportError as exc:
            raise RuntimeError(
                "Using --tokenizer-model requires the 'transformers' package."
            ) from exc

        self._tokenizer = AutoTokenizer.from_pretrained(model_name, use_fast=True)
        if not self._tokenizer.is_fast:
            raise ValueError("The selected Hugging Face tokenizer must be a fast tokenizer.")

    def offsets(self, text: str) -> list[tuple[int, int]]:
        encoded = self._tokenizer(
            text,
            add_special_tokens=False,
            return_offsets_mapping=True,
            truncation=False,
        )
        return [
            (int(start), int(end))
            for start, end in encoded["offset_mapping"]
            if end > start
        ]


def _section_records(document: dict[str, Any]) -> list[tuple[str, list[str]]]:
    records: list[tuple[str, list[str]]] = []

    abstract = document.get("abstract", "")
    if isinstance(abstract, str) and abstract.strip():
        records.append(("Abstract", [abstract.strip()]))

    sections = document.get("sections", [])
    if not isinstance(sections, list):
        return records

    for section in sections:
        if not isinstance(section, dict):
            continue
        name = section.get("section_name") or "Uncategorized"
        name = str(name).strip() or "Uncategorized"
        raw_paragraphs = section.get("paragraphs", [])
        if isinstance(raw_paragraphs, str):
            raw_paragraphs = [raw_paragraphs]
        if not isinstance(raw_paragraphs, list):
            continue
        paragraphs = [
            paragraph.strip()
            for paragraph in raw_paragraphs
            if isinstance(paragraph, str) and paragraph.strip()
        ]
        if paragraphs:
            records.append((name, paragraphs))

    return records


def paragraph_id(doc_id: str, section_index: int, paragraph_index: int) -> str:
    """Stable ID for a paragraph; both indices are 1-based, as in chunk records."""
    return f"{doc_id}::s{section_index:03d}::p{paragraph_index:03d}"


def iter_paragraphs(document: dict[str, Any]):
    """Yield (paragraph_id, section_name, paragraph_text) using the chunker's numbering."""
    doc_id = str(document.get("doc_id", ""))
    for section_index, (section_name, paragraphs) in enumerate(_section_records(document), start=1):
        for paragraph_index, paragraph in enumerate(paragraphs, start=1):
            yield paragraph_id(doc_id, section_index, paragraph_index), section_name, paragraph


def _paragraph_boundaries(
    paragraphs: list[str], text: str, offsets: list[tuple[int, int]]
) -> tuple[list[int], list[tuple[int, int]]]:
    paragraph_char_ranges: list[tuple[int, int]] = []
    cursor = 0
    for index, paragraph in enumerate(paragraphs):
        start = cursor
        end = start + len(paragraph)
        paragraph_char_ranges.append((start, end))
        cursor = end + (2 if index < len(paragraphs) - 1 else 0)

    boundaries: list[int] = []
    token_ranges: list[tuple[int, int]] = []
    for index, (char_start, char_end) in enumerate(paragraph_char_ranges):
        token_start = next(
            (i for i, (_, token_end) in enumerate(offsets) if token_end > char_start),
            len(offsets),
        )
        token_end = sum(1 for _, token_end in offsets if token_end <= char_end)
        if token_end > token_start:
            token_ranges.append((token_start, token_end))
        else:
            token_ranges.append((token_start, token_start))
        if index < len(paragraph_char_ranges) - 1:
            boundaries.append(token_end)

    return boundaries, token_ranges


def _choose_chunk_end(
    start: int,
    token_count: int,
    boundaries: list[int],
    min_tokens: int,
    target_tokens: int,
    max_tokens: int,
) -> int:
    remaining = token_count - start
    if remaining <= max_tokens:
        return token_count

    lower = start + min_tokens
    upper = min(start + max_tokens, token_count)
    ideal = min(start + target_tokens, upper)
    candidates = [boundary for boundary in boundaries if lower <= boundary <= upper]
    if candidates:
        return min(candidates, key=lambda boundary: (abs(boundary - ideal), boundary))
    return ideal


def _chunk_section(
    paragraphs: list[str],
    tokenizer: OffsetTokenizer,
    min_tokens: int,
    target_tokens: int,
    max_tokens: int,
    overlap_tokens: int,
) -> list[dict[str, Any]]:
    text = "\n\n".join(paragraphs)
    offsets = tokenizer.offsets(text)
    if not offsets:
        return []

    boundaries, paragraph_ranges = _paragraph_boundaries(paragraphs, text, offsets)
    chunks: list[dict[str, Any]] = []
    start = 0
    while start < len(offsets):
        end = _choose_chunk_end(
            start,
            len(offsets),
            boundaries,
            min_tokens,
            target_tokens,
            max_tokens,
        )
        if end <= start:
            end = min(start + max_tokens, len(offsets))

        char_start = offsets[start][0]
        char_end = offsets[end - 1][1]
        paragraph_indices = [
            index
            for index, (paragraph_start, paragraph_end) in enumerate(paragraph_ranges)
            if paragraph_start < end and paragraph_end > start
        ]
        chunks.append(
            {
                "chunk_text": text[char_start:char_end].strip(),
                "token_count": end - start,
                "paragraph_start": (paragraph_indices[0] + 1) if paragraph_indices else None,
                "paragraph_end": (paragraph_indices[-1] + 1) if paragraph_indices else None,
            }
        )

        if end == len(offsets):
            break
        next_start = end - overlap_tokens
        # Ensure progress even for unusual configurations or very short tails.
        start = max(start + 1, next_start)

    return chunks


def chunk_document(
    document: dict[str, Any],
    tokenizer: OffsetTokenizer | None = None,
    min_tokens: int = 250,
    target_tokens: int = 300,
    max_tokens: int = 400,
    overlap_tokens: int = 50,
    source_file: str | None = None,
) -> list[dict[str, Any]]:
    if not (0 < min_tokens <= target_tokens <= max_tokens):
        raise ValueError("Expected 0 < min_tokens <= target_tokens <= max_tokens.")
    if not (0 <= overlap_tokens < min_tokens):
        raise ValueError("overlap_tokens must be non-negative and smaller than min_tokens.")

    tokenizer = tokenizer or RegexTokenizer()
    doc_id = str(document.get("doc_id", ""))
    title = str(document.get("title", ""))
    output: list[dict[str, Any]] = []

    for section_index, (section_name, paragraphs) in enumerate(_section_records(document), start=1):
        section_chunks = _chunk_section(
            paragraphs,
            tokenizer,
            min_tokens,
            target_tokens,
            max_tokens,
            overlap_tokens,
        )
        for chunk_index, chunk in enumerate(section_chunks, start=1):
            record: dict[str, Any] = {
                "doc_id": doc_id,
                "title": title,
                "section_name": section_name,
                "chunk_id": f"{doc_id}::s{section_index:03d}::c{chunk_index:04d}",
                "chunk_text": chunk["chunk_text"],
                "token_count": chunk["token_count"],
                "paragraph_start": chunk["paragraph_start"],
                "paragraph_end": chunk["paragraph_end"],
                "paragraph_ids": (
                    [
                        paragraph_id(doc_id, section_index, paragraph_index)
                        for paragraph_index in range(
                            chunk["paragraph_start"], chunk["paragraph_end"] + 1
                        )
                    ]
                    if chunk["paragraph_start"] is not None
                    else []
                ),
            }
            if source_file is not None:
                record["source_file"] = source_file
            output.append(record)

    return output


def chunk_jsonl(
    input_path: str | Path,
    output_path: str | Path,
    min_tokens: int = 250,
    target_tokens: int = 300,
    max_tokens: int = 400,
    overlap_tokens: int = 50,
    tokenizer_model: str | None = None,
) -> int:
    """Read normalized JSONL, chunk all documents, and write chunk JSONL."""
    source = Path(input_path)
    destination = Path(output_path)
    tokenizer: OffsetTokenizer = (
        HuggingFaceTokenizer(tokenizer_model) if tokenizer_model else RegexTokenizer()
    )
    destination.parent.mkdir(parents=True, exist_ok=True)

    document_count = 0
    chunk_count = 0
    with source.open("r", encoding="utf-8") as input_file, destination.open(
        "w", encoding="utf-8"
    ) as output_file:
        for line_number, line in enumerate(input_file, start=1):
            if not line.strip():
                continue
            try:
                document = json.loads(line)
            except json.JSONDecodeError as exc:
                raise ValueError(f"Invalid JSON in {source} at line {line_number}.") from exc
            if not isinstance(document, dict):
                raise ValueError(f"Expected a JSON object in {source} at line {line_number}.")

            chunks = chunk_document(
                document,
                tokenizer=tokenizer,
                min_tokens=min_tokens,
                target_tokens=target_tokens,
                max_tokens=max_tokens,
                overlap_tokens=overlap_tokens,
                source_file=source.name,
            )
            for chunk in chunks:
                output_file.write(json.dumps(chunk, ensure_ascii=False) + "\n")
            document_count += 1
            chunk_count += len(chunks)

    print(f"Chunked {document_count} documents into {chunk_count} chunks: {destination}")
    return chunk_count


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("input", help="Path to normalized input JSONL")
    parser.add_argument(
        "--output",
        help="Output JSONL path (default: data/chunks/<input-stem>_chunks.jsonl)",
    )
    parser.add_argument("--min-tokens", type=int, default=250)
    parser.add_argument("--target-tokens", type=int, default=300)
    parser.add_argument("--max-tokens", type=int, default=400)
    parser.add_argument("--overlap-tokens", type=int, default=50)
    parser.add_argument(
        "--tokenizer-model",
        help="Optional Hugging Face fast-tokenizer checkpoint for model-specific token counts",
    )
    args = parser.parse_args()

    input_path = Path(args.input)
    output_path = (
        Path(args.output)
        if args.output
        else Path("data/chunks") / f"{input_path.stem}_chunks.jsonl"
    )
    chunk_jsonl(
        input_path,
        output_path,
        min_tokens=args.min_tokens,
        target_tokens=args.target_tokens,
        max_tokens=args.max_tokens,
        overlap_tokens=args.overlap_tokens,
        tokenizer_model=args.tokenizer_model,
    )


if __name__ == "__main__":
    main()