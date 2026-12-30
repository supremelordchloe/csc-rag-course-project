"""Claim-level factual consistency verification."""
from __future__ import annotations

import re
from typing import List, Optional, Sequence, Tuple

import torch
import torch.nn as nn
from transformers import AutoModelForSequenceClassification, AutoTokenizer


_CLAIM_SPLIT_RE = re.compile(r"[\n\r。！？!?；;]+")


def split_claims(answer: str) -> List[str]:
    """Split an answer into sentence-like atomic claims.

    This lightweight splitter is used for a runnable prototype. In a real
    deployment an LLM-based claim extractor (see Appendix B of the report) can
    replace it without changing the rest of the pipeline.
    """
    parts = [p.strip(" \t\"'“”‘’") for p in _CLAIM_SPLIT_RE.split(answer or "")]
    claims = [p for p in parts if len(p) >= 2]
    if not claims and (answer or "").strip():
        claims = [answer.strip()]
    return claims


class FactConsistencyVerifier(nn.Module):
    """Binary claim-evidence verifier (entailment vs. not supported).

    The backbone is a multilingual cross-encoder; it is trained on
    (claim, evidence) pairs with labels 1 = supported / 0 = unsupported.
    """

    def __init__(self, model_name: str, num_labels: int = 2,
                 entailment_label: int = 1, torch_dtype: Optional[torch.dtype] = None):
        super().__init__()
        kwargs = {"num_labels": num_labels}
        if torch_dtype is not None:
            kwargs["torch_dtype"] = torch_dtype
        self.backbone = AutoModelForSequenceClassification.from_pretrained(model_name, **kwargs)
        self.num_labels = num_labels
        self.entailment_label = entailment_label

    def forward(self, input_ids, attention_mask, token_type_ids=None) -> torch.Tensor:
        kwargs = {"input_ids": input_ids, "attention_mask": attention_mask}
        if token_type_ids is not None:
            kwargs["token_type_ids"] = token_type_ids
        return self.backbone(**kwargs).logits

    def entailment_probabilities(self, logits: torch.Tensor) -> torch.Tensor:
        return torch.softmax(logits, dim=-1)[:, self.entailment_label]

    @torch.no_grad()
    def score_claims(self, claims: Sequence[str], evidence: Sequence[str],
                     tokenizer: AutoTokenizer, device: torch.device,
                     batch_size: int = 64, max_length: int = 256) -> torch.Tensor:
        """Return a [num_claims, num_evidence] support-probability matrix."""
        self.eval()
        claims = list(claims)
        evidence = list(evidence)
        if not claims or not evidence:
            return torch.empty((len(claims), len(evidence)))
        pairs = [(c, e) for c in claims for e in evidence]
        probs: List[torch.Tensor] = []
        for start in range(0, len(pairs), batch_size):
            batch = pairs[start:start + batch_size]
            left = [p[0] for p in batch]
            right = [p[1] for p in batch]
            encoded = tokenizer(
                left,
                right,
                padding=True,
                truncation=True,
                max_length=max_length,
                return_tensors="pt",
            ).to(device)
            logits = self.forward(**encoded)
            probs.append(self.entailment_probabilities(logits).cpu())
        flat = torch.cat(probs, dim=0)
        return flat.reshape(len(claims), len(evidence))


def consistency_from_support(support: torch.Tensor, lambda_min: float = 0.6) -> float:
    """Answer-level consistency score: lambda*min + (1-lambda)*mean."""
    support = support.float().flatten()
    if support.numel() == 0:
        return 0.0
    return float(lambda_min * support.min() + (1.0 - lambda_min) * support.mean())
