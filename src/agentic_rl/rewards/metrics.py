"""Answer evaluation metrics: EM, Token-F1, and Pass@k."""

from __future__ import annotations

from collections import Counter
import math
import re
import string


def normalize_answer(text: str) -> str:
    """Lowercase, strip articles, punctuation, and extra whitespace."""
    text = text.lower().strip()
    text = re.sub(r"\b(a|an|the)\b", " ", text)
    text = text.translate(str.maketrans("", "", string.punctuation))
    text = re.sub(r"\s+", " ", text).strip()
    return text


def _tokenize_for_f1(text: str) -> list[str]:
    norm = normalize_answer(text)
    return re.findall(r"[a-z0-9]+|[\u4e00-\u9fff]", norm)


def exact_match(prediction: str, ground_truth: str) -> float:
    if not prediction and not ground_truth:
        return 1.0
    if not prediction or not ground_truth:
        return 0.0
    return 1.0 if normalize_answer(prediction) == normalize_answer(ground_truth) else 0.0


def token_f1(prediction: str, ground_truth: str) -> float:
    pred_tokens = _tokenize_for_f1(prediction)
    gold_tokens = _tokenize_for_f1(ground_truth)
    if not pred_tokens or not gold_tokens:
        return 1.0 if pred_tokens == gold_tokens else 0.0

    common = Counter(pred_tokens) & Counter(gold_tokens)
    num_same = sum(common.values())
    if num_same == 0:
        return 0.0
    precision = num_same / len(pred_tokens)
    recall = num_same / len(gold_tokens)
    return (2.0 * precision * recall) / (precision + recall)


def pass_at_k(n: int, c: int, k: int) -> float:
    """Unbiased Pass@k estimator: 1 - C(n - c, k) / C(n, k)."""
    if n <= 0 or k <= 0:
        return 0.0
    if n - c < k:
        return 1.0
    return 1.0 - math.comb(n - c, k) / math.comb(n, k)
