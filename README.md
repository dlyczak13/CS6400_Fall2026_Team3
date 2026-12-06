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
| 4 | Evaluation framework | Complete: retrieval metrics (Recall/Precision/F1@k, MRR, nDCG) and per-stage latency in `baselines.py` and `pipeline.py`; token-level answer F1 and BERTScore in `evaluation.py`; answer scoring, cited-evidence F1 and end-to-end latency in `answer_generation.py` | `baselines.py`, `pipeline.py`, `evaluation.py`, `answer_generation.py` |
| 5 | Hybrid fusion (RRF) | Complete | `hybrid_retrieval.py`, `rrf_fusion.py`, `pipeline.py` |
| 6 | Query rewriting (rule-based and LLM) | Complete | `query_rewriting.py`, `llm.py` |
| 7 | Cross-encoder reranking | Complete | `cross_encoder.py` |
| 8 | Answer generation with provenance | Complete | `answer_generation.py`, `llm.py` |
| 9 | Full pipeline and ablations | Complete | `pipeline.py` |

### Baseline results (test splits)

QASPER (1,309 scored questions, search limited to the question's paper):

| Method | Evidence Recall@1 | Recall@5 | Recall@10 | Precision@5 | F1@5 | MRR@10 | nDCG@10 | Latency, median / P95 |
|---|---|---|---|---|---|---|---|---|
| BM25 | 0.211 | 0.583 | 0.774 | 0.114 | 0.178 | 0.409 | 0.434 | 0.27 / 0.32 ms |
| Dense (MiniLM) | 0.319 | 0.681 | 0.835 | 0.137 | 0.212 | 0.515 | 0.530 | 2.99 / 3.53 ms |

SciFact (all 300 test queries, 5,183 documents):

| Method | Recall@5 | Recall@10 | Recall@100 | Precision@5 | MRR@10 | nDCG@10 | Latency, median / P95 |
|---|---|---|---|---|---|---|---|
| BM25 | 0.717 | 0.757 | 0.867 | 0.155 | 0.611 | 0.641 | 12.5 / 25.0 ms |
| Dense (MiniLM) | 0.736 | 0.823 | 0.947 | 0.161 | 0.615 | 0.663 | 3.6 / 4.8 ms |

- QASPER: 1,451 test questions, 1,309 scored (the rest have no body-text evidence: unanswerable, or evidence only in figure/table captions, headings or equations). Each question is scored against each annotator's evidence and the best value is kept. Evidence Recall/Precision/F1 compare the paragraphs in the top-k chunks with the gold paragraphs. MRR and nDCG treat a chunk as relevant if it contains a gold paragraph. Full definitions are in the `baselines.py` docstring.
- SciFact: chunks are mapped to their document, which takes the rank of its best chunk. Published reference points: BM25 0.665 and MiniLM about 0.645 nDCG@10.
- Latency was measured on an Apple M5 Pro (dense queries encoded on MPS) and covers retrieval only, not query rewriting or generation.
- Results for the full pipeline and its ablations are in [Hybrid pipeline and ablations](#hybrid-pipeline-and-ablations). Answer generation results are in [Answer generation](#answer-generation).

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

Recommended: choose **Runtime → Change runtime type → GPU**. Building the dense index works on CPU, but LLM query rewriting and answer generation (steps 7 and 8 of the notebook) are slow without a GPU.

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
7. Rewrite the sample question with the rules and search the fused rewrites with BM25, then rerank them with the cross-encoder. An example then compares token F1 and BERTScore on a paraphrase.
8. Load the chat LLM, run the sample question through the full pipeline, then run and score every pipeline configuration (`PIPELINE_CONFIGS`, all six by default) over the test questions.
9. Answer the sample question from the full pipeline's chunks, then generate and score answers for the dense baseline and the full pipeline (`ANSWER_RUNS`). QASPER only.

`PIPELINE_LIMIT` and `ANSWER_LIMIT` (default `None`, every question) limit steps 8 and 9 to the first N questions for a quick run. With all questions, steps 8 and 9 take about 1.5 hours for QASPER on an Apple M5 Pro; most of it is the LLM.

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

# 5. Run the full pipeline and its ablations (run files + metrics in data/runs/)
python3 pipeline.py qasper                # or: python3 pipeline.py scifact
python3 pipeline.py qasper --configs hybrid_rerank full --limit 50   # a subset, first 50 questions

# 6. Generate answers with provenance from any run file (answers + metrics in data/runs/)
python3 answer_generation.py data/runs/qasper_test_full.jsonl
python3 answer_generation.py data/runs/qasper_test_dense.jsonl
python3 answer_generation.py data/runs/qasper_test_full.jsonl --score-only   # rescore saved answers, no generation

# Optional: inspect the query rewrites (data/runs/<name>_[llm_]rewritten_queries.jsonl)
python3 query_rewriting.py qasper                 # rules
python3 query_rewriting.py qasper --method llm    # LLM
```

Each baseline writes `data/runs/<name>_<method>.jsonl`: one line per question with its ranked chunks (`rank`, `chunk_id`, `doc_id`, `score`, `paragraph_ids`) and retrieval latency. Fusion, reranking and evaluation can read these files directly. Metrics for all methods go to `data/runs/<name>_baselines.json`. The pipeline writes `data/runs/<name>_<config>.jsonl` in the same format, and its metrics go to `data/runs/<name>_pipeline.json`.

Search from Python:

```python
from retrievers import BM25Retriever, DenseRetriever
dense = DenseRetriever("data/indexes/qasper_test")
results = dense.search("What dataset do they use?", k=5, doc_ids=["1911.10742"])
```

## Query rewriting

[`query_rewriting.py`](./query_rewriting.py) turns a question into the queries that BM25 and dense search should run. The original question is always kept, first. There are two rewriters:

- **Rules** (`rewrite_query`), with no model: a keyword form of the question (leading question words and function words removed) and, when it joins two clauses with "and", each clause as its own query. Claims such as SciFact statements are not questions, so they stay as a single query.
- **LLM** (`LLMQueryRewriter`): the chat LLM from [`llm.py`](./llm.py) writes m = 3 alternative search queries, using terms likely to appear in the paper (or, for SciFact claims, in the abstracts). It uses the same model as answer generation, and both can share one loaded copy.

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

from query_rewriting import LLMQueryRewriter
LLMQueryRewriter()("How big is the ANTISCAM dataset?")   # original + 3 LLM-written queries
```

## Cross-encoder reranking

[`cross_encoder.py`](./cross_encoder.py) reranks retrieved chunks with `cross-encoder/ms-marco-MiniLM-L-6-v2`. The cross-encoder reads the question and a chunk together, so it judges relevance more precisely than BM25 or dense search, but it is too slow to run over a whole corpus. It therefore reranks only the top retrieved candidates.

- Each chunk is scored on its indexed text: title, section name and chunk text. Chunks are at most about 220 word pieces, so the question and chunk fit the model's 512-token input without cutting the chunk.
- `Reranker` loads the model once and scores candidates in batches. `cross_encode(query, results)` uses a shared default `Reranker` and returns `(result, score)` pairs, best first.

## Hybrid pipeline and ablations

[`pipeline.py`](./pipeline.py) chains the retrieval stages:

```
question → query rewriting → BM25 + dense for every rewrite → RRF (k = 60) → cross-encoder reranking
```

For the original question and each rewrite, the top 25 chunks from BM25 and the top 25 from dense search (or more, if more results are requested) are ranked lists for RRF ([`hybrid_retrieval.py`](./hybrid_retrieval.py)). The cross-encoder then rescores the top 100 fused chunks against the original question. `HybridPipeline` has the same `search()` interface as the retrievers, so `baselines.py` scores it with the same metrics, and `answer_generation.py` reads its run files.

Each configuration turns stages on or off:

| Config | Rewriting | Reranking |
|---|---|---|
| `hybrid` | none | no |
| `hybrid_rules` | rules | no |
| `hybrid_llm` | LLM | no |
| `hybrid_rerank` | none | yes |
| `hybrid_rules_rerank` | rules | yes |
| `full` | LLM | yes |

```python
from pipeline import build_pipeline
from cross_encoder import Reranker
from query_rewriting import LLMQueryRewriter

full = build_pipeline("full", bm25, dense, LLMQueryRewriter(), Reranker())
results = full.search("What dataset do they use?", k=5, doc_ids=["1911.10742"])
```

### Pipeline results (test splits)

Same questions and metrics as the [baselines](#baseline-results-test-splits). Latency covers rewriting, retrieval, fusion and reranking (not answer generation), measured on an Apple M5 Pro (MPS). The best value in each column is in bold.

QASPER (1,309 scored questions, search limited to the question's paper):

| System | Evidence Recall@1 | Recall@5 | Recall@10 | Precision@5 | F1@5 | MRR@10 | nDCG@10 | Latency, median / P95 |
|---|---|---|---|---|---|---|---|---|
| BM25 (baseline) | 0.211 | 0.583 | 0.774 | 0.114 | 0.178 | 0.409 | 0.434 | 0.27 / 0.32 ms |
| Dense (baseline) | 0.319 | 0.681 | 0.835 | 0.137 | 0.212 | 0.515 | 0.530 | 3.0 / 3.5 ms |
| `hybrid` | 0.294 | 0.674 | 0.841 | 0.132 | 0.206 | 0.500 | 0.513 | 3.3 / 3.9 ms |
| `hybrid_rules` | 0.318 | 0.691 | 0.842 | 0.136 | 0.212 | 0.523 | 0.529 | 6.8 / 9.0 ms |
| `hybrid_llm` | 0.249 | 0.602 | 0.784 | 0.119 | 0.185 | 0.449 | 0.468 | 711 / 1,330 ms |
| `hybrid_rerank` | 0.360 | 0.772 | 0.901 | 0.159 | 0.246 | 0.584 | 0.596 | 42 / 53 ms |
| `hybrid_rules_rerank` | **0.361** | **0.773** | 0.903 | **0.160** | **0.247** | 0.585 | 0.597 | 47 / 65 ms |
| `full` | **0.361** | **0.773** | **0.904** | **0.160** | **0.247** | **0.585** | **0.598** | 766 / 1,404 ms |

SciFact (all 300 test queries, 5,183 documents):

| System | Recall@5 | Recall@10 | Recall@100 | Precision@5 | MRR@10 | nDCG@10 | Latency, median / P95 |
|---|---|---|---|---|---|---|---|
| BM25 (baseline) | 0.717 | 0.757 | 0.867 | 0.155 | 0.611 | 0.641 | 12.5 / 25.0 ms |
| Dense (baseline) | 0.736 | 0.823 | 0.947 | 0.161 | 0.615 | 0.663 | 3.6 / 4.8 ms |
| `hybrid` | 0.762 | 0.821 | 0.958 | 0.167 | 0.663 | 0.697 | 21 / 34 ms |
| `hybrid_rules` | 0.762 | 0.821 | 0.958 | 0.167 | 0.663 | 0.697 | 21 / 34 ms |
| `hybrid_llm` | 0.780 | **0.853** | **0.975** | 0.173 | 0.672 | 0.712 | 1,350 / 1,850 ms |
| `hybrid_rerank` | 0.788 | 0.842 | 0.958 | 0.174 | 0.702 | 0.730 | 154 / 179 ms |
| `hybrid_rules_rerank` | 0.788 | 0.842 | 0.958 | 0.174 | 0.702 | 0.730 | 154 / 178 ms |
| `full` | **0.789** | 0.843 | **0.975** | **0.175** | **0.706** | **0.733** | 1,506 / 2,005 ms |

Findings:

- **The full pipeline beats both baselines on both datasets.** On SciFact, nDCG@10 rises from 0.663 (dense) to 0.733. That is above the published BM25 + cross-encoder result (about 0.688); fusion, LLM rewriting and reranking each add to it. On QASPER, evidence Recall@5 rises from 0.681 to 0.773 and MRR@10 from 0.515 to 0.585.
- **Cross-encoder reranking is the largest single gain.** On QASPER, nDCG@10 rises by 0.08 over `hybrid`; on SciFact, by 0.03. It costs about 40 ms per question on QASPER and 130 ms on SciFact.
- **RRF fusion helps on SciFact (+0.034 nDCG@10 over dense) but not on QASPER (−0.017).** BM25 is much weaker than dense search within a QASPER paper, so fusing it in lowers the ranking slightly. Reranking more than recovers the loss.
- **LLM query rewriting helps on SciFact and hurts on QASPER.** On SciFact, it raises Recall@100 from 0.958 to 0.975. On QASPER without reranking, nDCG@10 falls from 0.513 to 0.468: the LLM's rewrites move away from the paper's own wording, and the extra fused lists outweigh the original question. With reranking, QASPER rewriting changes almost nothing. A paper has 36 chunks on average, so the candidate pool already covers nearly the whole paper, and the cross-encoder reranks against the original question.
- **Rule-based rewriting is neutral to slightly positive on QASPER and has no effect on SciFact.** SciFact claims are not questions, so the rules leave them unchanged.
- **LLM rewriting dominates latency.** It takes about 0.7 s per question on QASPER and 1.3 s on SciFact, out of 0.77 s and 1.5 s total. `hybrid_rerank` gives almost the same quality on QASPER at about 1/18 of the latency.

## Answer generation

[`answer_generation.py`](./answer_generation.py) answers each question from its top-k retrieved chunks (default 5) and records where the answer came from.

- **Prompt:** the paper title and the chunks as numbered passages `[1]`…`[k]`, each with its section name. The model must answer only from the passages, keep the answer short, answer Yes or No for yes/no questions, answer `Unanswerable` when no passage answers the question, and list the passages it used on a `Citations:` line.
- **Provenance:** each cited passage is mapped back to its `chunk_id`, `doc_id`, `section_name` and `paragraph_ids`.
- **Model:** `Qwen/Qwen2.5-3B-Instruct` by default ([`llm.py`](./llm.py)), the same model as LLM query rewriting. It is open (no Hugging Face login) and fits a Colab T4 GPU or a laptop. Any Hugging Face chat model works with `--model`, for example `meta-llama/Llama-3.1-8B-Instruct`, which requires accepting its license on Hugging Face and about 16 GB of GPU memory. Decoding is greedy, so runs are reproducible. Runs on CUDA, then Apple MPS, then CPU, whichever is available.
- **Input:** any run file with ranked chunks per question: the baselines' and the pipeline's `results`, or `rrf_fusion.py`'s `fused_results`. Chunk text is read from the matching index in `data/indexes/`.

Outputs for a run file `data/runs/<run>.jsonl`:

Scoring runs after generation. `--score-only` (or `score_answers()` in Python) rescores saved answers without generating them again.

- `<run>_answers.jsonl`: one line per question with `answer`, `citations` (passage numbers), `provenance`, `passages` (the chunk IDs given to the model), `raw_output` and `generation_latency_ms`, plus `scores` for QASPER.
- `<run>_answers_metrics.json` (QASPER only). Each question is scored against every annotator and the best value is kept:
  - **Answer F1:** token F1 from `evaluation.py` against the annotator's answer (extractive spans joined by ", ", the free-form answer, "Yes"/"No", or "Unanswerable"), overall and by answer type.
  - **Answer BERTScore:** semantic F1 from `evaluation.py`, overall and by answer type. Token F1 credits only exact word matches, so a correct paraphrase scores low. BERTScore matches words by their contextual embeddings (`roberta-large`, rescaled so that unrelated text scores about 0 and identical text 1). It is used against extractive and abstractive answers only. Embeddings place "Yes" close to "No" (BERTScore 0.70), so yes/no and "Unanswerable" answers keep their token F1, which is an exact match.
  - **Cited evidence Precision/Recall/F1:** the paragraphs in the cited chunks compared with the gold evidence paragraphs.
  - **Citation rate:** share of answers other than "Unanswerable" that cite at least one passage.
  - **Latency:** generation, and end to end (the run file's latency, which covers rewriting, retrieval and reranking, plus generation), as mean, median and P95.

SciFact run files also work, but SciFact has no reference answers, so only the answers and latency are saved.

### Answer generation results (QASPER test)

All 1,451 test questions, answered from each run's top 5 chunks with `Qwen/Qwen2.5-3B-Instruct`:

| Retrieval | Answer F1 | BERTScore | Cited evidence P / R / F1 | Citation rate | Generation, median / P95 | End to end, median / P95 |
|---|---|---|---|---|---|---|
| Dense (baseline) | 0.433 | 0.422 | 0.311 / 0.468 / 0.344 | 99.1% | 0.65 / 1.20 s | **0.65 / 1.20 s** |
| `hybrid_rerank` | **0.452** | **0.441** | **0.339 / 0.527 / 0.378** | **99.6%** | 0.67 / 1.25 s | 0.72 / 1.29 s |
| `full` | **0.452** | **0.441** | 0.338 / 0.526 / 0.378 | **99.6%** | 0.68 / 1.26 s | 1.46 / 2.34 s |

By answer type (answer F1 / BERTScore):

| Retrieval | Extractive | Abstractive | Yes/No | Unanswerable |
|---|---|---|---|---|
| Dense (baseline) | 0.400 / 0.369 | 0.191 / 0.210 | 0.735 / 0.739 | **0.691 / 0.695** |
| `hybrid_rerank` | 0.445 / **0.414** | 0.208 / 0.229 | **0.751 / 0.753** | 0.632 / 0.638 |
| `full` | **0.446** / **0.414** | **0.210 / 0.230** | 0.750 / 0.752 | 0.627 / 0.633 |

- Answer types are those of the best-matching annotator. For the dense run there are 752 extractive, 331 abstractive, 219 yes/no and 149 unanswerable; the pipeline runs have 748, 349, 220–221 and 133–134. Cited evidence is scored on the 1,309 questions with body-text evidence.
- **Better retrieval gives better answers.** Answer F1 rises from 0.433 to 0.452 and BERTScore from 0.422 to 0.441, extractive F1 from 0.400 to 0.446, and cited-evidence F1 from 0.344 to 0.378: the passages the model cites match the gold evidence more often. Unanswerable questions score lower (0.691 → 0.63), because more relevant-looking passages lead the model to answer questions the annotators marked as unanswerable.
- `full` and `hybrid_rerank` give the same answer quality on QASPER, as their retrieval is nearly identical (see above), but `full` takes twice as long end to end.
- All configurations meet the latency targets (mean and median under 4 s, P95 under 8 s). The full pipeline has a median of 1.46 s and a P95 of 2.34 s, measured on an Apple M5 Pro (MPS).
- Published reference points: the QASPER paper's LED-base baseline reaches 33.6 answer F1 when it reads the full paper, and human agreement is 60.9.
- **Abstractive answers score lowest under both metrics.** BERTScore raises them only from 0.19 to 0.21 over token F1, so their low score comes mostly from incomplete or wrong answers, not from paraphrasing. On extractive answers, BERTScore is slightly below token F1, because the rescaled BERTScore gives partial word overlap less credit.
- BERTScore and token F1 are on different scales, so compare each across systems rather than with each other.

From Python, with the chunks from any retriever or the reranker:

```python
from answer_generation import AnswerGenerator
generator = AnswerGenerator()                      # or AnswerGenerator("meta-llama/Llama-3.1-8B-Instruct"); AnswerGenerator(chat_model=...) shares a loaded model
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
| `data/runs/*_rewritten_queries.jsonl` | question | `query_id`, `query`, `rewrites` (original first); the `*_llm_rewritten_queries.jsonl` version adds `latency_ms` |
| `data/runs/<name>_<method or config>.jsonl` | question | `query_id`, `query`, `latency_ms`, `results[{rank, chunk_id, doc_id, score, paragraph_ids}]` |
| `data/runs/*_answers.jsonl` | question | `query_id`, `query`, `answer`, `citations`, `provenance[{passage, chunk_id, doc_id, section_name, paragraph_ids}]`, `passages`, `scores` |

Paragraph IDs (`<doc_id>::s<section>::p<paragraph>`, 1-based, abstract = `s001`) link QASPER gold evidence to chunks.

**Chunk size note:** `all-MiniLM-L6-v2` reads at most 256 word pieces. The proposal's 250–400 (word) token chunks are mostly longer than that, so the dense index would silently drop the end of ~56% of chunks. Chunks are therefore sized in MiniLM word pieces (≤220, leaving room for the title and section name that are indexed with each chunk).
