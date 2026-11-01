# CS6400_Fall2026_Team3
Semester Project for CS 6400, fall 2026

Agentic hybrid RAG over scientific papers (QASPER, BEIR SciFact). See `main.ipynb` for the end-to-end driver.

## Chunking

[`structure_aware_chunking.py`](./structure_aware_chunking.py) splits normalized QASPER or BEIR data into section-based text chunks. It prefers paragraph breaks and overlaps neighboring chunks.

Defaults: 250–400 tokens per chunk, targeting 300, with 50 tokens of overlap. Token counts use a simple word-and-punctuation tokenizer. To use a Hugging Face fast tokenizer, set `--tokenizer-model` (requires `transformers`).

Chunks are saved to `data/chunks/<input-name>_chunks.json`. Each JSONL row includes the document and section IDs, chunk text and token count, paragraph range and IDs, and source filename.

## `main.ipynb`

[`main.ipynb`](./main.ipynb) runs the full workflow in Google Colab:

1. Mount Google Drive and install requirements.
2. Choose QASPER or BEIR. Defaults are QASPER `test` and BEIR `scifact` `test`.
3. Download and normalize the dataset, and save its gold labels.
4. Create chunks in `data/chunks/` (sized for MiniLM, see the chunk size note below) and preview up to five.
5. Build the BM25 and dense indexes in `data/indexes/` and run a sample search with each.

In Colab, place the project in `MyDrive/CS6400_Fall2026_Team3`.

## Setup

```bash
python3 -m venv .venv && source .venv/bin/activate   # Python 3.10–3.12
pip install -r requirements.txt
```

## Pipeline (Phase 1: data prep and indexing)

```bash
# 1. Ingest: parsed corpus + gold labels into data/
python3 ingestion_qasper.py test          # qasper_test_parsed_corpus.jsonl, qasper_test_qas.jsonl
python3 ingestion_beir.py scifact test    # beir_scifact_test_{parsed_corpus,queries,qrels}.jsonl

# 2. Chunk (sizes are MiniLM word pieces; see note below)
python3 structure_aware_chunking.py data/qasper_test_parsed_corpus.jsonl \
    --tokenizer-model sentence-transformers/all-MiniLM-L6-v2 \
    --min-tokens 128 --target-tokens 180 --max-tokens 220 --overlap-tokens 32

# 3. Build BM25 + dense indexes into data/indexes/qasper_test/
python3 build_indexes.py data/chunks/qasper_test_parsed_corpus_chunks.jsonl
```

Search from Python:

```python
from retrievers import BM25Retriever, DenseRetriever
dense = DenseRetriever("data/indexes/qasper_test")
results = dense.search("What dataset do they use?", k=5, doc_ids=["1911.10742"])
```

## Data formats

| File | One line per | Key fields |
|---|---|---|
| `*_parsed_corpus.jsonl` | document | `doc_id`, `title`, `abstract`, `sections[{section_name, paragraphs}]` |
| `qasper_*_qas.jsonl` | question | `question_id`, `doc_id`, `question`, `answers[{answer_type, extractive_spans, free_form_answer, yes_no, evidence_paragraph_ids, float_evidence, unmatched_evidence}]` |
| `beir_*_queries.jsonl` / `beir_*_qrels.jsonl` | query / judgement | `query_id`, `text` / `query_id`, `doc_id`, `score` |
| `data/chunks/*_chunks.jsonl` | chunk | `chunk_id`, `doc_id`, `section_name`, `chunk_text`, `token_count`, `paragraph_ids` |

Paragraph IDs (`<doc_id>::s<section>::p<paragraph>`, 1-based, abstract = `s001`) link QASPER gold evidence to chunks.

**Chunk size note:** `all-MiniLM-L6-v2` reads at most 256 word pieces. The proposal's 250–400 (word) token chunks are mostly longer than that, so the dense index would silently drop the end of ~56% of chunks. Chunks are therefore sized in MiniLM word pieces (≤220, leaving room for the title and section name that are indexed with each chunk).
