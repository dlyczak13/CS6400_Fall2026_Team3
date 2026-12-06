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
| 4 | Evaluation framework | Partial: retrieval metrics (Recall/Precision/F1@k, MRR, nDCG) and retrieval latency in `baselines.py`; token-level answer F1 in `evaluation.py`; answer F1, cited-evidence F1 and end-to-end latency in `answer_generation.py`; BERTScore is not in the repo yet | `baselines.py`, `evaluation.py`, `answer_generation.py` |
| 5 | Hybrid fusion (RRF) | Complete | `rrf_fusion.py` |
| 6 | Query rewriting | Complete | `query_rewriting.py` |
| 7 | Cross-encoder reranking | Not in repo yet | |
| 8 | Answer generation with provenance | Complete | `answer_generation.py` |

### Baseline results (test splits)

QASPER (1,309 scored questions, search limited to the question's paper):

| Method | Evidence Recall@1 | Recall@5 | Recall@10 | Precision@5 | F1@5 | MRR@10 | nDCG@10 | Latency, median / P95 |
|---|---|---|---|---|---|---|---|---|
| BM25 | 0.211 | 0.583 | 0.774 | 0.114 | 0.178 | 0.409 | 0.434 | 0.25 / 0.30 ms |
| Dense (MiniLM) | 0.319 | 0.681 | 0.835 | 0.137 | 0.212 | 0.515 | 0.530 | 2.92 / 3.33 ms |

SciFact (all 300 test queries, 5,183 documents):

| Method | Recall@5 | Recall@10 | Recall@100 | Precision@5 | MRR@10 | nDCG@10 | Latency, median / P95 |
|---|---|---|---|---|---|---|---|
| BM25 | 0.717 | 0.757 | 0.867 | 0.155 | 0.611 | 0.641 | 11.4 / 22.5 ms |
| Dense (MiniLM) | 0.736 | 0.823 | 0.947 | 0.161 | 0.615 | 0.663 | 3.6 / 4.6 ms |

- QASPER: 1,451 test questions, 1,309 scored (the rest have no body-text evidence: unanswerable, or evidence only in figure/table captions, headings or equations). Each question is scored against each annotator's evidence and the best value is kept. Evidence Recall/Precision/F1 compare the paragraphs in the top-k chunks with the gold paragraphs. MRR and nDCG treat a chunk as relevant if it contains a gold paragraph. Full definitions are in the `baselines.py` docstring.
- SciFact: chunks are mapped to their document, which takes the rank of its best chunk. Published reference points: BM25 0.665 and MiniLM about 0.645 nDCG@10.
- Latency was measured on an Apple M5 Pro (dense queries encoded on MPS) and covers retrieval only, not query rewriting or generation.

## Chunking

[`structure_aware_chunking.py`](./structure_aware_chunking.py) splits normalized QASPER or BEIR data into section-based text chunks. It prefers paragraph breaks and overlaps neighboring chunks.

Defaults: 250–400 tokens per chunk, targeting 300, with 50 tokens of overlap. Token counts use a simple word-and-punctuation tokenizer. To use a Hugging Face fast tokenizer, set `--tokenizer-model` (requires `transformers`).

Chunks are saved to `data/chunks/<input-name>_chunks.json`. Each JSONL row includes the document and section IDs, chunk text and token count, paragraph range and IDs, and source filename.

## Setup

The notebook runs in either of two places. Its first cell detects which one and sets the project folder accordingly, so no code changes are needed for either option.

### Option A: Google Colab

No local install needed. Requirements are installed into the Colab runtime by the notebook.

1. Put the whole project folder (all `.py` files, `requirements.txt` and `main.ipynb`) in your Google Drive at `MyDrive/CS6400_Fall2026_Team3`. For example, in a Colab cell:
   ```
   from google.colab import drive; drive.mount('/content/drive')
   !git clone https://github.com/dlyczak13/CS6400_Fall2026_Team3.git /content/drive/MyDrive/CS6400_Fall2026_Team3
   ```
   If the repo is private, cloning needs a GitHub personal access token. Alternatively, upload the folder to Drive by hand.
2. Open `main.ipynb` from that folder in Colab and run all cells.
   - Cell 1 mounts Drive and approves access (a Google sign-in pop-up appears).
   - Cell 2 installs `requirements.txt`. This happens on every new Colab session, since the runtime is reset.
3. Downloaded datasets, chunks, indexes and baseline results are saved in `datasets/` and `data/` inside the Drive folder, so they survive between sessions.

Optional: choose **Runtime → Change runtime type → GPU** to make building the dense index faster. It also works on CPU.

### Option B: Local (VS Code or Jupyter)

Install once into a virtual environment in the repo folder. Use Python 3.10–3.12; the project was tested with 3.12, and newer versions may not have PyTorch builds yet.

1. From the repo folder, create the environment and install the requirements:
   ```bash
   python3.12 -m venv .venv          # or: uv venv --python 3.12 .venv
   source .venv/bin/activate
   pip install -r requirements.txt   # or: uv pip install -r requirements.txt
   ```
2. Open `main.ipynb` in VS Code. In **Select Kernel** (top right), choose **Python Environments → `.venv`**. If you use Jupyter instead, start it from the repo folder with the environment activated.
3. Run all cells.
   - Cell 1 detects local mode and uses the repo folder as the project directory. It stops with an error if the notebook isn't started from the repo folder.
   - Cell 2 skips installing, since everything is already in `.venv`.
4. Outputs go to `datasets/` and `data/` in the repo folder. Both are git-ignored, as is `.venv/`.

The scripts also run from the command line in `.venv` without the notebook; see [Pipeline](#pipeline).

## `main.ipynb`

[`main.ipynb`](./main.ipynb) runs the full workflow:

1. Set up for Colab or local mode, and install requirements (Colab only).
2. Choose QASPER or BEIR. Defaults are QASPER `test` and BEIR `scifact` `test`.
3. Download and normalize the dataset, and save its gold labels.
4. Create chunks in `data/chunks/` (sized for MiniLM, see the chunk size note below) and preview up to five.
5. Build the BM25 and dense indexes in `data/indexes/` and run a sample search with each.
6. Run the BM25 and dense baselines over every test question and print their metrics.
7. Rewrite the sample question and search the fused rewrites with BM25.
8. Answer the sample question from its reranked chunks, then generate and score answers for the dense run (first 50 questions by default; set `ANSWER_LIMIT = None` for all).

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

# 5. Rewrite questions into retrieval queries (data/runs/<name>_rewritten_queries.jsonl)
python3 query_rewriting.py qasper         # or: python3 query_rewriting.py scifact

# 6. Generate answers with provenance from any run file (answers + metrics in data/runs/)
python3 answer_generation.py data/runs/qasper_test_dense.jsonl --limit 50
```

Each baseline writes `data/runs/<name>_<method>.jsonl`: one line per question with its ranked chunks (`rank`, `chunk_id`, `doc_id`, `score`, `paragraph_ids`) and retrieval latency. Fusion, reranking and evaluation can read these files directly. Metrics for all methods go to `data/runs/<name>_baselines.json`.

Search from Python:

```python
from retrievers import BM25Retriever, DenseRetriever
dense = DenseRetriever("data/indexes/qasper_test")
results = dense.search("What dataset do they use?", k=5, doc_ids=["1911.10742"])
```

## Query rewriting

[`query_rewriting.py`](./query_rewriting.py) turns a question into the queries that BM25 and dense search should run. The original question is kept. A question also gets a keyword form (leading question words and function words removed) and, when it joins two clauses with "and", each clause as its own query. Claims such as SciFact statements are not questions, so they stay as a single query.

`search_rewritten` runs every rewrite through one retriever and fuses the chunk lists with reciprocal rank fusion (`hybrid_retrieval.py`). The fused score is the RRF score.

```python
from query_rewriting import rewrite_query, search_rewritten
from retrievers import BM25Retriever

rewrite_query("What dataset do they use and how is it split?")
# ['What dataset do they use and how is it split?',
#  'dataset use split',
#  'What dataset do they use',
#  'how is it split']

bm25 = BM25Retriever("data/indexes/qasper_test")
results = search_rewritten(bm25, "What dataset do they use?", k=5, doc_ids=["1911.10742"])
```

## Answer generation

[`answer_generation.py`](./answer_generation.py) answers each question from its top-k retrieved chunks (default 5) and records where the answer came from.

- **Prompt:** the paper title and the chunks as numbered passages `[1]`…`[k]`, each with its section name. The model must answer only from the passages, keep the answer short, answer Yes or No for yes/no questions, answer `Unanswerable` when no passage answers the question, and list the passages it used on a `Citations:` line.
- **Provenance:** each cited passage is mapped back to its `chunk_id`, `doc_id`, `section_name` and `paragraph_ids`.
- **Model:** `Qwen/Qwen2.5-3B-Instruct` by default. It is open (no Hugging Face login) and fits a Colab T4 GPU or a laptop. Any Hugging Face chat model works with `--model`, for example `meta-llama/Llama-3.1-8B-Instruct`, which requires accepting its license on Hugging Face and about 16 GB of GPU memory. Decoding is greedy, so runs are reproducible. Runs on CUDA, then Apple MPS, then CPU, whichever is available.
- **Input:** any run file with ranked chunks per question: the baselines' `results` or `rrf_fusion.py`'s `fused_results`. Chunk text is read from the matching index in `data/indexes/`.

Outputs for a run file `data/runs/<run>.jsonl`:

- `<run>_answers.jsonl`: one line per question with `answer`, `citations` (passage numbers), `provenance`, `passages` (the chunk IDs given to the model), `raw_output` and `generation_latency_ms`, plus `scores` for QASPER.
- `<run>_answers_metrics.json` (QASPER only). Each question is scored against every annotator and the best value is kept:
  - **Answer F1:** token F1 from `evaluation.py` against the annotator's answer (extractive spans joined by ", ", the free-form answer, "Yes"/"No", or "Unanswerable"), overall and by answer type.
  - **Cited evidence Precision/Recall/F1:** the paragraphs in the cited chunks compared with the gold evidence paragraphs.
  - **Citation rate:** share of answers other than "Unanswerable" that cite at least one passage.
  - **Latency:** generation, and end to end (the run file's retrieval latency plus generation), as mean, median and P95.

SciFact run files also work, but SciFact has no reference answers, so only the answers and latency are saved.

### Answer generation results (QASPER test)

All 1,451 test questions, answered from the dense baseline's top 5 chunks with `Qwen/Qwen2.5-3B-Instruct`:

| Answer F1 | Extractive | Abstractive | Yes/No | Unanswerable | Cited evidence P / R / F1 | Citation rate | Generation latency, median / P95 | End to end, median / P95 |
|---|---|---|---|---|---|---|---|---|
| 0.433 | 0.400 (752) | 0.191 (331) | 0.735 (219) | 0.691 (149) | 0.311 / 0.468 / 0.344 | 99.1% | 0.65 / 1.20 s | 0.65 / 1.20 s |

- Answer types are those of the best-matching annotator; the question counts are in parentheses. Cited evidence is scored on the 1,309 questions with body-text evidence.
- Published reference points: the QASPER paper's LED-base baseline reaches 33.6 answer F1 when it reads the full paper, and human agreement is 60.9.
- Abstractive answers score lowest. Token F1 penalizes paraphrases that a human would accept, which is why the semantic metric (BERTScore) is planned.
- End-to-end latency covers retrieval and generation only, without query rewriting or reranking. It was measured on an Apple M5 Pro (MPS).

From Python, with the chunks from any retriever or the reranker:

```python
from answer_generation import AnswerGenerator
generator = AnswerGenerator()                      # or AnswerGenerator("meta-llama/Llama-3.1-8B-Instruct")
results = dense.search("What dataset do they use?", k=5, doc_ids=["1911.10742"])
generated = generator.generate("What dataset do they use?", [result.chunk for result in results])
generated.answer, generated.provenance
```

## Data formats

| File | One line per | Key fields |
|---|---|---|
| `*_parsed_corpus.jsonl` | document | `doc_id`, `title`, `abstract`, `sections[{section_name, paragraphs}]` |
| `qasper_*_qas.jsonl` | question | `question_id`, `doc_id`, `question`, `answers[{answer_type, extractive_spans, free_form_answer, yes_no, evidence_paragraph_ids, float_evidence, unmatched_evidence}]` |
| `beir_*_queries.jsonl` / `beir_*_qrels.jsonl` | query / judgement | `query_id`, `text` / `query_id`, `doc_id`, `score` |
| `data/chunks/*_chunks.jsonl` | chunk | `chunk_id`, `doc_id`, `section_name`, `chunk_text`, `token_count`, `paragraph_ids` |
| `data/runs/*_rewritten_queries.jsonl` | question | `query_id`, `query`, `rewrites` (original first) |
| `data/runs/*_answers.jsonl` | question | `query_id`, `query`, `answer`, `citations`, `provenance[{passage, chunk_id, doc_id, section_name, paragraph_ids}]`, `passages`, `scores` |

Paragraph IDs (`<doc_id>::s<section>::p<paragraph>`, 1-based, abstract = `s001`) link QASPER gold evidence to chunks.

**Chunk size note:** `all-MiniLM-L6-v2` reads at most 256 word pieces. The proposal's 250–400 (word) token chunks are mostly longer than that, so the dense index would silently drop the end of ~56% of chunks. Chunks are therefore sized in MiniLM word pieces (≤220, leaving room for the title and section name that are indexed with each chunk).
