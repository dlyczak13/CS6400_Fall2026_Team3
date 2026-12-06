# TODO: Implement a semantic-based evaluation such as BERTScore

import re
from collections import Counter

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
    

def normalize_text(text: str) -> list[str]:
    """
    Normalize the given text into tokens: make it lowercase, remove punctuation,
    and drop the articles a/an/the, as in the official QASPER evaluator.
    """
    return [token for token in re.findall(r'\b\w+\b', text.lower()) if token not in ("a", "an", "the")]
