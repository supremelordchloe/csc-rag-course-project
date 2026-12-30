"""Evaluation metrics for retrieval and answer faithfulness."""
from __future__ import annotations

import re
from typing import Iterable, Sequence

_CJK_RE = re.compile(r"[\u4e00-\u9fff]")
_TOKEN_RE = re.compile(r"[a-zA-Z0-9]+|[\u4e00-\u9fff]")


def normalize_answer(text: str) -> str:
    text = (text or "").lower()
    return re.sub(r"\s+", " ", text).strip()


def _tokens(text: str):
    return _TOKEN_RE.findall(normalize_answer(text))


def exact_match(prediction: str, reference: str) -> float:
    return 1.0 if normalize_answer(prediction) == normalize_answer(reference) else 0.0


def token_f1(prediction: str, reference: str) -> float:
    pred_tokens = _tokens(prediction)
    ref_tokens = _tokens(reference)
    if not pred_tokens or not ref_tokens:
        return 1.0 if normalize_answer(prediction) == normalize_answer(reference) else 0.0
    from collections import Counter
    common = Counter(pred_tokens) & Counter(ref_tokens)
    overlap = sum(common.values())
    if overlap == 0:
        return 0.0
    precision = overlap / len(pred_tokens)
    recall = overlap / len(ref_tokens)
    return 2 * precision * recall / (precision + recall)


def recall_at_k(retrieved_ids: Sequence[str], gold_ids: Iterable[str], k: int = 5) -> float:
    gold = set(gold_ids)
    if not gold:
        return 0.0
    return 1.0 if any(str(x) in gold for x in list(retrieved_ids)[:k]) else 0.0


def mrr_at_k(retrieved_ids: Sequence[str], gold_ids: Iterable[str], k: int = 10) -> float:
    gold = set(gold_ids)
    for rank, item in enumerate(list(retrieved_ids)[:k], start=1):
        if str(item) in gold:
            return 1.0 / rank
    return 0.0


def hallucination_rate(flags: Iterable[bool]) -> float:
    values = [bool(x) for x in flags]
    return sum(values) / len(values) if values else 0.0
