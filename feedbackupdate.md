# Proposal Updates in Response to Feedback

CS6400-A, Group 3: Ruchika Tulsyan, Ndubuisi Onyemenam, Daniel Lyczak, Roderic Parson II

This document lists each point of feedback on our initial proposal, our assessment, and the change we are making to the plan.

## Summary

| # | Feedback | Valid? | Change |
|---|----------|--------|--------|
| 1 | 1,000 questions per dataset, but SciFact has only 300 test queries | Yes | Use all 300 SciFact test queries and a stratified 1,000 of the QASPER test questions |
| 2 | Fusion method not stated | Yes | Union with duplicates removed before reranking; Reciprocal Rank Fusion (RRF) when there is no reranker |
| 3 | Cross-encoder and generation LLM not named | Yes | Name specific models; one LLM handles both rewriting and generation |
| 4 | 0.95 nDCG / F1 targets unrealistic | Yes | Replace absolute targets with improvements over our own baselines, using published numbers as reference points |

## 1. Evaluation sample sizes

**Feedback:** The plan samples 1,000 test questions per dataset, but SciFact has only 300 test queries.

**Assessment:** Correct. The SciFact test split has 300 queries (NFCorpus has 323). Section 3.1 of our proposal already says "300 to 323" queries, so the 1,000 figure in Section 4.5 contradicts it. The QASPER test split has roughly 1,450 questions over 416 papers, so a 1,000-question sample is feasible there.

**Update:**
- **SciFact:** evaluate on all 300 test queries. No sampling.
- **QASPER:** evaluate on a sample of 1,000 test questions, stratified by answer type: extractive, abstractive, yes/no, and unanswerable. If compute allows, evaluate on the full test split instead.
- We use the dev splits (QASPER dev; SciFact train) for tuning parameters such as K and the number of candidates, so that we do not tune on test data.

## 2. Fusion method

**Feedback:** The plan does not say how the BM25 and dense result pools are combined.

**Assessment:** Correct. The proposal says only "combined into a single candidate set" and "union of top results."

**Update:**
- **Candidate generation:** for the original question and each of the *m* rewritten queries (default *m* = 3), we take the top *n* results from BM25 and the top *n* from dense retrieval (default *n* = 25).
- **With reranking (full pipeline):** the candidate pool is the union of all of these results, with duplicates removed by `chunk_id`. The cross-encoder rescores every candidate, so the order before reranking does not affect the final ranking.
- **Without reranking (hybrid-only ablation):** the ranked lists are merged with Reciprocal Rank Fusion:

  `RRF(d) = Σ_lists 1 / (k + rank_list(d))`, with *k* = 60

  RRF needs only ranks, so we do not have to normalize BM25 scores and cosine similarities onto the same scale. The same method merges results across rewritten queries.
- Weighted score fusion (min-max normalized BM25 + cosine) will be tested as an additional ablation if time permits.

## 3. Model choices

**Feedback:** The proposal does not name the cross-encoder or the LLM used for answer generation.

**Assessment:** Correct. The query-rewriting LLM was not named either.

**Update:**

| Component | Model |
|-----------|-------|
| Dense retriever | `sentence-transformers/all-MiniLM-L6-v2` (unchanged) |
| Sparse retriever | BM25 via `rank_bm25` (unchanged) |
| Cross-encoder reranker | `cross-encoder/ms-marco-MiniLM-L-6-v2` (primary); `BAAI/bge-reranker-base` as a stronger comparison |
| Query rewriting and answer generation | A single instruction-tuned LLM for both steps (to be finalized; e.g., an 8B open-weight model run locally on PACE, or an API model). Decoding uses temperature 0 so runs are reproducible. |

We keep one LLM for both rewriting and generation so that differences between ablations come from the retrieval components, not from swapping models.

## 4. Target scores

**Feedback:** 0.95 for nDCG and F1 is not realistic. The best published systems reach about 0.78 nDCG@10 on SciFact, and human annotators agree at about 0.72 evidence F1 on QASPER.

**Assessment:** Correct. Reference points:
- **SciFact nDCG@10:** BM25 scores about 0.67 and BM25 plus a cross-encoder about 0.69 (BEIR benchmark); MiniLM-L6 alone scores about 0.64–0.65. The strongest current embedding models reach the high 0.7s.
- **QASPER:** human evidence F1 is about 0.72 and human answer F1 about 0.61. The original baseline models score around 0.3 evidence F1.

There is a second issue we found: evidence F1 depends on the number of retrieved passages K. Most QASPER questions have only one or two gold evidence paragraphs, so returning the top 5 caps precision at roughly 0.2–0.4 regardless of how good the ranking is.

**Update:**
- **Targets are now stated relative to our own baselines:**
  - SciFact: the full pipeline improves nDCG@10 over the BM25-only and dense-only baselines. We expect a final score of roughly 0.65–0.72.
  - QASPER: the full pipeline improves evidence Recall@K and evidence F1 over both baselines.
  - Ablations show how much each component contributes: query rewriting, combining sparse and dense retrieval, and reranking.
- **Metric definitions are made precise:**
  - Report **nDCG@10** and **Recall@100** on SciFact (standard BEIR metrics).
  - Report evidence **Recall@K** and **F1@K** on QASPER for K ∈ {1, 3, 5, 10}, rather than a single F1 value.
  - **Matching chunks to gold evidence:** each parsed paragraph gets a stable ID (`doc_id:section_idx:para_idx`), and each chunk records which paragraph IDs it contains. A retrieved chunk counts as a hit for any gold paragraph it contains. Gold evidence that is not part of the body text, such as figure and table captions (`FLOAT SELECTED`), is reported separately.
  - Answer F1 follows the official QASPER evaluator: the maximum score over annotators.

## 5. Other changes from our own review

- **Latency targets:** answering one question takes an LLM rewriting call, a cross-encoder pass over the candidate pool (up to about 200 chunks), and an LLM generation call. We keep the targets (mean and median under 4 s, P95 under 8 s), but we will report latency for each stage. If the targets are missed, we will reduce the candidate pool size or the number of rewritten queries and report the effect on accuracy.
- **Changes to the data-loading code needed for evaluation:**
  - `ingestion_qasper.py` must also save each question, its gold answers, and its gold evidence. It must also assign stable paragraph IDs.
  - `ingestion_beir.py` must also save `queries` and `qrels`, and use the `test` split by default.
