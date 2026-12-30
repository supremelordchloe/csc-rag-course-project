"""Datasets and collators for the CSC-RAG training scripts."""
from __future__ import annotations

import json
from pathlib import Path
from typing import Any, Dict, List, Sequence

import torch
from torch.utils.data import Dataset
from transformers import AutoTokenizer

from .retrieval import Passage


def read_jsonl(path: str | Path) -> List[Dict[str, Any]]:
    rows: List[Dict[str, Any]] = []
    with open(path, "r", encoding="utf-8") as f:
        for line_no, line in enumerate(f, 1):
            line = line.strip()
            if not line:
                continue
            try:
                rows.append(json.loads(line))
            except json.JSONDecodeError as exc:
                raise ValueError(f"Invalid JSON on line {line_no} of {path}: {exc}") from exc
    return rows


def load_knowledge_base(path: str | Path) -> List[Passage]:
    passages: List[Passage] = []
    for row in read_jsonl(path):
        if "id" not in row or "text" not in row:
            raise ValueError("Each KB line must contain 'id' and 'text'")
        passages.append(Passage(id=str(row["id"]), text=str(row["text"]), lang=str(row.get("lang", "zh"))))
    return passages


class ContrastiveDataset(Dataset):
    """JSONL records: query, positive, negatives[]; optional translation."""

    def __init__(self, path: str | Path):
        self.rows = read_jsonl(path)
        for row in self.rows:
            if not row.get("query") or not row.get("positive"):
                raise ValueError("Contrastive records need non-empty query/positive")
            if not row.get("negatives"):
                raise ValueError("Contrastive records need a non-empty negatives list")

    def __len__(self) -> int:
        return len(self.rows)

    def __getitem__(self, index: int) -> Dict[str, Any]:
        return self.rows[index]


def _batch_encode(texts: Sequence[str], tokenizer: AutoTokenizer, max_length: int):
    return tokenizer(
        list(texts),
        padding=True,
        truncation=True,
        max_length=max_length,
        return_tensors="pt",
    )


def collate_contrastive(batch: Sequence[Dict[str, Any]], tokenizer: AutoTokenizer,
                        max_length: int = 256, num_negatives: int = 4):
    queries = [str(row["query"]) for row in batch]
    positives = [str(row["positive"]) for row in batch]
    flat_negatives: List[str] = []
    for row in batch:
        negatives = [str(x) for x in row["negatives"]][:num_negatives]
        while len(negatives) < num_negatives:
            negatives.append(negatives[-1])
        flat_negatives.extend(negatives)
    query_enc = _batch_encode(queries, tokenizer, max_length)
    positive_enc = _batch_encode(positives, tokenizer, max_length)
    negative_enc = _batch_encode(flat_negatives, tokenizer, max_length)

    translation_enc = None
    if all(row.get("translation") for row in batch):
        translation_enc = _batch_encode([str(row["translation"]) for row in batch], tokenizer, max_length)
    return {
        "query": query_enc,
        "positive": positive_enc,
        "negative": negative_enc,
        "translation": translation_enc,
        "num_negatives": num_negatives,
    }


def collate_reranker(batch: Sequence[Dict[str, Any]], tokenizer: AutoTokenizer,
                     max_length: int = 384, num_negatives: int = 4):
    """Build paired inputs for a cross-encoder: (q, d+) and (q, d-)."""
    queries = [str(row["query"]) for row in batch]
    positives = [str(row["positive"]) for row in batch]
    flat_negatives: List[str] = []
    neg_queries: List[str] = []
    for row in batch:
        negatives = [str(x) for x in row["negatives"]][:num_negatives]
        while len(negatives) < num_negatives:
            negatives.append(negatives[-1])
        flat_negatives.extend(negatives)
        neg_queries.extend([str(row["query"])] * num_negatives)
    pos_enc = tokenizer(
        queries, positives, padding=True, truncation=True, max_length=max_length, return_tensors="pt"
    )
    neg_enc = tokenizer(
        neg_queries, flat_negatives, padding=True, truncation=True, max_length=max_length, return_tensors="pt"
    )
    return {"positive": pos_enc, "negative": neg_enc, "num_negatives": num_negatives}


class VerifierDataset(Dataset):
    """JSONL records: claim, evidence, label (1 = supported, 0 = not)."""

    def __init__(self, path: str | Path):
        self.rows = read_jsonl(path)
        for row in self.rows:
            if "claim" not in row or "evidence" not in row or "label" not in row:
                raise ValueError("Verifier records need claim, evidence and label")

    def __len__(self) -> int:
        return len(self.rows)

    def __getitem__(self, index: int) -> Dict[str, Any]:
        return self.rows[index]


def collate_verifier(batch: Sequence[Dict[str, Any]], tokenizer: AutoTokenizer,
                     max_length: int = 256):
    claims = [str(row["claim"]) for row in batch]
    evidence = [str(row["evidence"]) for row in batch]
    labels = torch.tensor([int(row["label"]) for row in batch], dtype=torch.long)
    encoded = tokenizer(
        claims,
        evidence,
        padding=True,
        truncation=True,
        max_length=max_length,
        return_tensors="pt",
    )
    return {"inputs": encoded, "labels": labels}
