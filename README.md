# CS6400_Fall2026_Team3
Semester Project for CS 6400, fall 2026

## Chunking

[`structure_aware_chunking.py`](./structure_aware_chunking.py) splits normalized QASPER or BEIR data into section-based text chunks. It prefers paragraph breaks and overlaps neighboring chunks.

Defaults: 250–400 tokens per chunk, targeting 300, with 50 tokens of overlap. Token counts use a simple word-and-punctuation tokenizer. To use a Hugging Face fast tokenizer, set `--tokenizer-model` (requires `transformers`).

Chunks are saved to `data/chunks/<input-name>_chunks.json`. Each JSONL row includes the document and section IDs, chunk text and token count, paragraph range, and source filename.

## `main.ipynb`

[`main.ipynb`](./main.ipynb) runs the full workflow in Google Colab:

1. Mount Google Drive and install requirements.
2. Choose QASPER or BEIR. Defaults are QASPER `train` and BEIR `scifact` `train`.
3. Download and normalize the dataset.
4. Create chunks in `data/chunks/` and preview up to five.

In Colab, place the project in `MyDrive/CS6400_Fall2026_Team3`.
