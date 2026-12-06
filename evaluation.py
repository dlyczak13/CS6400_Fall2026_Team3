import re
from collections import Counter

# BERTScore model, loaded on first use (see calculate_answer_bertscore)
_bert_scorer = None

def calculate_answer_f1(generated_answer: str, reference_answer: str) -> dict[str, float]:
    """
    Calculates the token-level precision, recall, and F1
    between a generated answer and a reference answer.
    """

    # Normalize the generated answer and reference answer
    norm_generated_answer = normalize_text(generated_answer)
    norm_reference_answer = normalize_text(reference_answer)

    # If either the normalized generated answer or reference answer are empty, return all 0.0s
    if not norm_generated_answer or not norm_reference_answer:
        return {
            "precision": 0.0,
            "recall": 0.0,
            "f1": 0.0
        }

    # Tokenize the normalized generated answer and reference answer
    generated_tokens = Counter(norm_generated_answer)
    reference_tokens = Counter(norm_reference_answer)

    # Get the number of overlapping duplicates
    common_tokens = generated_tokens & reference_tokens
    matching_tokens = sum(common_tokens.values())

    # Calculate precision and recall over all tokens (len() of a Counter counts only distinct tokens)
    precision = matching_tokens / len(norm_generated_answer)
    recall = matching_tokens / len(norm_reference_answer)

    # Calculate f1
    f1 = (2 * precision * recall / (precision + recall)) if precision + recall > 0 else 0.0

    # Return precision, recall, and f1 rounded to 3 decimal places
    return {
        "precision": round(precision, 3),
        "recall": round(recall, 3),
        "f1": round(f1, 3)
    }
    

def calculate_answer_bertscore(generated_answers: list[str], reference_answers: list[str]) -> list[dict[str, float]]:
    """
    Calculates the semantic precision, recall, and F1 (BERTScore) between each
    generated answer and its reference answer. Token-level F1 only credits exact
    word matches, so a correct paraphrase scores low; BERTScore matches words by
    their contextual embeddings, so "cooked a tasty dish" still matches
    "made a delicious dish".

    Uses roberta-large (the bert-score default for English), with scores rescaled
    against a baseline so that unrelated text scores around 0 and identical text 1.
    Rescaled scores can be slightly negative.
    """
    global _bert_scorer

    # Load the scorer once, on a GPU (CUDA or Apple MPS) when available
    if _bert_scorer is None:
        import torch
        from bert_score import BERTScorer

        device = "cuda" if torch.cuda.is_available() else "mps" if torch.backends.mps.is_available() else "cpu"
        _bert_scorer = BERTScorer(lang="en", rescale_with_baseline=True, device=device)

    # If either the generated answer or reference answer is empty, its scores are 0.0 (as in calculate_answer_f1)
    results = [{"precision": 0.0, "recall": 0.0, "f1": 0.0} for _ in generated_answers]
    pairs = [
        (index, generated.strip(), reference.strip())
        for index, (generated, reference) in enumerate(zip(generated_answers, reference_answers))
        if generated.strip() and reference.strip()
    ]
    if not pairs:
        return results

    # Score all pairs in batches
    indices, generated, references = zip(*pairs)
    precision, recall, f1 = _bert_scorer.score(list(generated), list(references), batch_size=64)

    # Return precision, recall, and f1 rounded to 3 decimal places
    for position, index in enumerate(indices):
        results[index] = {
            "precision": round(float(precision[position]), 3),
            "recall": round(float(recall[position]), 3),
            "f1": round(float(f1[position]), 3)
        }
    return results


def normalize_text(text: str) -> list[str]:
    """
    Normalize the given text into tokens: make it lowercase, remove punctuation,
    and drop the articles a/an/the, as in the official QASPER evaluator.
    """
    return [token for token in re.findall(r'\b\w+\b', text.lower()) if token not in ("a", "an", "the")]
