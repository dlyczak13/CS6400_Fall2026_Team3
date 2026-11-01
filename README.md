# CS6400_Fall2026_Team3
Semester Project for CS 6400, fall 2026

Agentic hybrid RAG over scientific papers (QASPER, BEIR SciFact). See `main.ipynb` for the end-to-end driver.

## Progress

| # | Component | Status | Code |
|---|---|---|---|
| 1 | Dataset loading (corpus + gold labels) | Complete | `ingestion_qasper.py`, `ingestion_beir.py` |
| – | Structure-aware chunking | Complete | `structure_aware_chunking.py` |
| 2 | BM25 baseline | Complete | `build_indexes.py`, `retrievers.py`, `baselines.py` |
| 3 | Dense retrieval (MiniLM) baseline | Complete | `build_indexes.py`, `retrievers.py`, `baselines.py` |
| 4 | Evaluation framework | Partial: retrieval metrics and retrieval latency for the baselines are in `baselines.py`; answer F1 and end-to-end latency are not in the repo yet | `baselines.py` |
| 5 | Hybrid fusion (RRF) | Not in repo yet | |
| 6 | Query rewriting | Not in repo yet | |
| 7 | Cross-encoder reranking | Not in repo yet | |
| 8 | Answer generation with provenance | Not in repo yet | |

### Baseline results (test splits)

| Method | QASPER evidence Recall@1 | @5 | @10 | SciFact nDCG@10 | SciFact Recall@100 | Retrieval latency, median / P95 |
|---|---|---|---|---|---|---|
| BM25 | 0.211 | 0.583 | 0.774 | 0.641 | 0.867 | 0.3 / 0.3 ms (QASPER), 12 / 24 ms (SciFact) |
| Dense (MiniLM) | 0.319 | 0.681 | 0.835 | 0.663 | 0.947 | 2.9 / 3.4 ms (QASPER), 3.7 / 5.2 ms (SciFact) |

- QASPER: 1,451 test questions, 1,309 scored (the rest have no body-text evidence: unanswerable, or evidence only in figure/table captions). Search is limited to the question's paper. Evidence Recall@k is the share of gold evidence paragraphs found in the top-k chunks, using the annotator whose evidence is best covered.
- SciFact: all 300 test queries over the 5,183-document corpus. Chunks are mapped to their document, which takes the rank of its best chunk. Published reference points: BM25 0.665 and MiniLM about 0.645 nDCG@10.
- Latency was measured on an Apple M5 Pro (dense queries encoded on MPS) and covers retrieval only, not query rewriting or generation.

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
6. Run the BM25 and dense baselines over every test question and print their metrics.

In Colab, place the project in `MyDrive/CS6400_Fall2026_Team3`.

## Setup

```bash
python3 -m venv .venv && source .venv/bin/activate   # Python 3.10–3.12
pip install -r requirements.txt
```

## Pipeline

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

# 4. Run the BM25 and dense baselines (run files + metrics in data/runs/)
python3 baselines.py qasper               # or: python3 baselines.py scifact
```

Each baseline writes `data/runs/<name>_<method>.jsonl`: one line per question with its ranked chunks (`rank`, `chunk_id`, `doc_id`, `score`, `paragraph_ids`) and retrieval latency. Fusion, reranking and evaluation can read these files directly. Metrics for all methods go to `data/runs/<name>_baselines.json`.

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
