"""Answer generation with provenance from retrieved chunks.

An instruction-tuned LLM reads the top-k retrieved chunks as numbered passages
and answers the question using only those passages, citing them as [1], [2].
Each citation is mapped back to its chunk, document, section and paragraph IDs,
so every answer carries its provenance.

Usage: python3 answer_generation.py <run file> [--top-k 5] [--model ...] [--limit N]
Example: python3 answer_generation.py data/runs/qasper_test_dense.jsonl --limit 50

Input: a run file with ranked chunks per question, such as the output of
baselines.py (``results``) or rrf_fusion.py (``fused_results``). Chunk text is
read from the matching index, data/indexes/<qasper_<split> | beir_<name>_<split>>/.

Outputs in data/runs/:
    <run>_answers.jsonl         one line per question: answer, citations, provenance, latency
    <run>_answers_metrics.json  QASPER metrics (QASPER run files only)

QASPER metrics (each question is scored against every annotator; the best value is kept):
    - answer F1: token-level F1 (evaluation.py) against the annotator's answer:
      extractive spans joined by ", ", the free-form answer, "Yes"/"No", or
      "Unanswerable". Also reported by the answer type of the best-matching annotator.
    - cited evidence Precision/Recall/F1: paragraphs in the cited chunks compared
      with the gold evidence paragraphs. Only questions with body-text evidence.
    - citation rate: share of non-"Unanswerable" answers with at least one valid citation.
    - latency: generation alone, and end to end (retrieval from the run file + generation).
"""
from __future__ import annotations

import argparse
import json
import re
import time
from collections import defaultdict
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import numpy as np

from baselines import f1_score, latency_stats, read_jsonl
from evaluation import calculate_answer_f1
from retrievers import load_chunks


# Open weights (no Hugging Face login needed) and small enough for a Colab T4 or a laptop.
# Any chat model works through --model, e.g. meta-llama/Llama-3.1-8B-Instruct (gated, ~16 GB in fp16).
DEFAULT_MODEL = "Qwen/Qwen2.5-3B-Instruct"
DEFAULT_TOP_K = 5
MAX_NEW_TOKENS = 128
UNANSWERABLE = "Unanswerable"

SYSTEM_PROMPT = (
    "You answer questions about a scientific paper using only the numbered passages provided. "
    "Keep the answer short: a phrase or one or two sentences, using wording from the passages where possible. "
    "If the question can be answered with yes or no, answer Yes or No. "
    f"Answer {UNANSWERABLE} only if no passage contains information that answers the question.\n"
    "After the answer, list the numbers of the passages that support it. Reply in two lines, for example:\n"
    "Answer: a BiLSTM-CRF tagger trained on CoNLL-2003\n"
    "Citations: [2], [4]"
)

_CITATION = re.compile(r"\[(\d+(?:\s*,\s*\d+)*)\]")
_CITATIONS_LINE = re.compile(r"^\s*citations?\s*:(.*)$", re.IGNORECASE | re.MULTILINE)
_ANSWER_PREFIX = re.compile(r"^\s*answer\s*:\s*", re.IGNORECASE)


@dataclass
class GeneratedAnswer:
    answer: str
    raw_output: str
    citations: list[int]
    provenance: list[dict[str, Any]]
    latency_ms: float
    passages: list[str] = field(default_factory=list)


def format_passages(chunks: list[dict[str, Any]]) -> str:
    return "\n\n".join(
        f"[{number}] Section: {chunk.get('section_name') or 'n/a'}\n{chunk['chunk_text']}"
        for number, chunk in enumerate(chunks, start=1)
    )


def build_messages(question: str, chunks: list[dict[str, Any]]) -> list[dict[str, str]]:
    title = chunks[0].get("title") if chunks else None
    header = f"Paper: {title}\n\n" if title else ""
    user = f"{header}Passages:\n{format_passages(chunks)}\n\nQuestion: {question}"
    return [{"role": "system", "content": SYSTEM_PROMPT}, {"role": "user", "content": user}]


def parse_citations(text: str, num_passages: int) -> tuple[str, list[int]]:
    """Split model output into the answer and the cited passage numbers.

    Reads the "Answer:" / "Citations:" format, and also accepts [n] markers inside
    the answer. The citations line may list bare numbers ("1, 3") or "[1], [3]".
    """
    citations_line = _CITATIONS_LINE.search(text)
    answer = text[:citations_line.start()] if citations_line else text
    answer = _ANSWER_PREFIX.sub("", answer.strip())

    citations: list[int] = []
    sources = [match.group(1) for match in _CITATION.finditer(answer)]
    if citations_line:
        sources.append(citations_line.group(1))
    for source in sources:
        for number in map(int, re.findall(r"\d+", source)):
            if 1 <= number <= num_passages and number not in citations:
                citations.append(number)
    answer = _CITATION.sub("", answer)
    answer = re.sub(r"\s+([.,;:])", r"\1", re.sub(r"\s+", " ", answer)).strip()
    return answer, citations


def provenance_for(citations: list[int], chunks: list[dict[str, Any]]) -> list[dict[str, Any]]:
    return [
        {
            "passage": number,
            "chunk_id": chunks[number - 1]["chunk_id"],
            "doc_id": chunks[number - 1]["doc_id"],
            "section_name": chunks[number - 1].get("section_name"),
            "paragraph_ids": chunks[number - 1].get("paragraph_ids", []),
        }
        for number in citations
    ]


def default_device() -> str:
    import torch

    if torch.cuda.is_available():
        return "cuda"
    if torch.backends.mps.is_available():
        return "mps"
    return "cpu"


class AnswerGenerator:
    """Wraps a Hugging Face chat model. Decoding is greedy so runs are reproducible."""

    def __init__(self, model_name: str = DEFAULT_MODEL, device: str | None = None,
                 max_new_tokens: int = MAX_NEW_TOKENS) -> None:
        import torch
        from transformers import AutoModelForCausalLM, AutoTokenizer

        self.model_name = model_name
        self.device = device or default_device()
        self.max_new_tokens = max_new_tokens
        dtype = torch.float32 if self.device == "cpu" else torch.float16
        self.tokenizer = AutoTokenizer.from_pretrained(model_name)
        self.model = AutoModelForCausalLM.from_pretrained(model_name, dtype=dtype).to(self.device)
        self.model.eval()

    def generate(self, question: str, chunks: list[dict[str, Any]]) -> GeneratedAnswer:
        """Answer ``question`` from ``chunks`` (chunk records, best first)."""
        import torch

        start = time.perf_counter()
        inputs = self.tokenizer.apply_chat_template(
            build_messages(question, chunks),
            add_generation_prompt=True,
            return_tensors="pt",
            return_dict=True,
        ).to(self.device)
        with torch.no_grad():
            output = self.model.generate(
                **inputs,
                max_new_tokens=self.max_new_tokens,
                do_sample=False,
                pad_token_id=self.tokenizer.pad_token_id or self.tokenizer.eos_token_id,
            )
        raw = self.tokenizer.decode(output[0, inputs["input_ids"].shape[1]:], skip_special_tokens=True).strip()
        latency_ms = (time.perf_counter() - start) * 1000

        answer, citations = parse_citations(raw, len(chunks))
        if answer.rstrip(".").lower() == UNANSWERABLE.lower():
            answer, citations = UNANSWERABLE, []
        return GeneratedAnswer(
            answer=answer,
            raw_output=raw,
            citations=citations,
            provenance=provenance_for(citations, chunks),
            latency_ms=latency_ms,
            passages=[chunk["chunk_id"] for chunk in chunks],
        )


def reference_answer(answer: dict[str, Any]) -> str:
    """One annotator's answer as text, following the official QASPER evaluator."""
    if answer["answer_type"] == "none":
        return UNANSWERABLE
    if answer["answer_type"] == "boolean":
        return "Yes" if answer["yes_no"] else "No"
    if answer["answer_type"] == "extractive":
        return ", ".join(span.strip() for span in answer["extractive_spans"])
    return answer["free_form_answer"]


def qasper_answer_scores(generated: GeneratedAnswer, annotations: list[dict[str, Any]]) -> dict[str, Any]:
    """Answer F1 and cited-evidence scores for one question, best over annotators."""
    best_f1, best_type = -1.0, None
    for annotation in annotations:
        f1 = calculate_answer_f1(generated.answer, reference_answer(annotation))["f1"]
        if f1 > best_f1:
            best_f1, best_type = f1, annotation["answer_type"]
    scores: dict[str, Any] = {"answer_f1": best_f1, "answer_type": best_type}

    gold = [set(a["evidence_paragraph_ids"]) for a in annotations if a["evidence_paragraph_ids"]]
    if gold:
        cited = {pid for source in generated.provenance for pid in source["paragraph_ids"]}
        evidence: dict[str, float] = defaultdict(float)
        for paragraphs in gold:
            recall = len(paragraphs & cited) / len(paragraphs)
            precision = len(paragraphs & cited) / len(cited) if cited else 0.0
            for name, value in (("precision", precision), ("recall", recall), ("f1", f1_score(recall, precision))):
                evidence[name] = max(evidence[name], value)
        scores.update({f"cited_evidence_{name}": value for name, value in evidence.items()})
    return scores


def run_records(run_path: Path) -> list[dict[str, Any]]:
    """Run file lines as {query_id, query, chunk_ids, retrieval_latency_ms}, ranked best first."""
    records = []
    for line in read_jsonl(run_path):
        ranked = sorted(line.get("results") or line.get("fused_results") or [], key=lambda r: r["rank"])
        records.append({
            "query_id": line["query_id"],
            "query": line["query"],
            "chunk_ids": [result["chunk_id"] for result in ranked],
            "retrieval_latency_ms": line.get("latency_ms"),
        })
    return records


def collection_name(run_path: Path) -> str:
    """qasper_test_dense -> qasper_test; beir_scifact_test_rrf_results -> beir_scifact_test."""
    parts = run_path.stem.split("_")
    return "_".join(parts[:3] if parts[0] == "beir" else parts[:2])


def summarize(scores: list[dict[str, Any]], generation_ms: list[float], end_to_end_ms: list[float],
              answered_with_citation: int, answered: int) -> dict[str, Any]:
    summary: dict[str, Any] = {"num_questions": len(scores)}
    summary["answer_f1"] = round(float(np.mean([s["answer_f1"] for s in scores])), 4)
    by_type: dict[str, list[float]] = defaultdict(list)
    for s in scores:
        by_type[s["answer_type"]].append(s["answer_f1"])
    summary["answer_f1_by_type"] = {
        answer_type: {"f1": round(float(np.mean(values)), 4), "count": len(values)}
        for answer_type, values in sorted(by_type.items())
    }
    with_evidence = [s for s in scores if "cited_evidence_f1" in s]
    summary["num_with_evidence"] = len(with_evidence)
    for name in ("precision", "recall", "f1"):
        values = [s[f"cited_evidence_{name}"] for s in with_evidence]
        summary[f"cited_evidence_{name}"] = round(float(np.mean(values)), 4) if values else None
    summary["citation_rate"] = round(answered_with_citation / answered, 4) if answered else None
    summary["generation_latency"] = latency_stats(generation_ms)
    if end_to_end_ms:
        summary["end_to_end_latency"] = latency_stats(end_to_end_ms)
    return summary


def run_generation(
    run_path: str | Path,
    top_k: int = DEFAULT_TOP_K,
    model_name: str = DEFAULT_MODEL,
    limit: int | None = None,
    data_dir: str | Path = "data",
    index_dir: str | Path | None = None,
    device: str | None = None,
    generator: AnswerGenerator | None = None,
) -> dict[str, Any]:
    """Answer every question in a run file from its top-k chunks; score QASPER runs."""
    run_path, data_dir = Path(run_path), Path(data_dir)
    name = collection_name(run_path)
    index_dir = Path(index_dir) if index_dir else data_dir / "indexes" / name
    chunks_by_id = {chunk["chunk_id"]: chunk for chunk in load_chunks(index_dir / "chunks.jsonl")}

    records = run_records(run_path)[:limit]
    qas_path = data_dir / f"{name}_qas.jsonl"
    annotations = (
        {qa["question_id"]: qa["answers"] for qa in read_jsonl(qas_path)}
        if name.startswith("qasper") else {}
    )

    generator = generator or AnswerGenerator(model_name, device=device)
    print(f"Generating answers for {len(records)} questions from {run_path} "
          f"(top {top_k} chunks, {generator.model_name} on {generator.device})")

    answers_path = run_path.with_name(f"{run_path.stem}_answers.jsonl")
    scores: list[dict[str, Any]] = []
    generation_ms: list[float] = []
    end_to_end_ms: list[float] = []
    answered = answered_with_citation = 0

    with answers_path.open("w", encoding="utf-8") as answers_file:
        for index, record in enumerate(records, start=1):
            chunks = [chunks_by_id[chunk_id] for chunk_id in record["chunk_ids"][:top_k]]
            generated = generator.generate(record["query"], chunks)
            generation_ms.append(generated.latency_ms)
            if record["retrieval_latency_ms"] is not None:
                end_to_end_ms.append(record["retrieval_latency_ms"] + generated.latency_ms)
            if generated.answer != UNANSWERABLE:
                answered += 1
                answered_with_citation += bool(generated.citations)

            line: dict[str, Any] = {
                "query_id": record["query_id"],
                "query": record["query"],
                "answer": generated.answer,
                "citations": generated.citations,
                "provenance": generated.provenance,
                "passages": generated.passages,
                "raw_output": generated.raw_output,
                "generation_latency_ms": round(generated.latency_ms, 1),
            }
            if record["query_id"] in annotations:
                question_scores = qasper_answer_scores(generated, annotations[record["query_id"]])
                scores.append(question_scores)
                line["scores"] = question_scores
            answers_file.write(json.dumps(line) + "\n")
            if index % 25 == 0:
                print(f"  {index}/{len(records)} answered")

    report: dict[str, Any] = {
        "run_file": str(run_path),
        "answers_file": str(answers_path),
        "model": generator.model_name,
        "top_k": top_k,
    }
    if scores:
        report.update(summarize(scores, generation_ms, end_to_end_ms, answered_with_citation, answered))
        metrics_path = run_path.with_name(f"{run_path.stem}_answers_metrics.json")
        metrics_path.write_text(json.dumps(report, indent=2), encoding="utf-8")
        print(f"Metrics saved to {metrics_path}")
    else:
        report["num_questions"] = len(records)
        report["generation_latency"] = latency_stats(generation_ms)
    print(f"Answers saved to {answers_path}")
    return report


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("run_file", type=Path, help="Run file, e.g. data/runs/qasper_test_dense.jsonl")
    parser.add_argument("--top-k", type=int, default=DEFAULT_TOP_K, help="Chunks passed to the model per question")
    parser.add_argument("--model", default=DEFAULT_MODEL, help="Hugging Face chat model")
    parser.add_argument("--limit", type=int, help="Only the first N questions (default: all)")
    parser.add_argument("--data-dir", default="data")
    parser.add_argument("--index-dir", help="Default: data/indexes/<name from the run file>")
    parser.add_argument("--device", choices=["cuda", "mps", "cpu"], help="Default: cuda, then mps, then cpu")
    args = parser.parse_args()
    report = run_generation(args.run_file, args.top_k, args.model, args.limit, args.data_dir, args.index_dir, args.device)
    print(json.dumps({k: v for k, v in report.items() if k not in ("run_file", "answers_file")}, indent=2))


if __name__ == "__main__":
    main()
