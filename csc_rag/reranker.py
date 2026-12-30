"""Contrastive cross-encoder reranker for filtering noisy retrieval results."""
from __future__ import annotations

from typing import List, Optional, Sequence, Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F
from transformers import AutoModel, AutoTokenizer

from .encoders import mean_pooling


class ContrastiveReranker(nn.Module):
    """Cross-encoder scoring a (query, passage) pair with one scalar."""

    def __init__(self, model_name: str, dropout: float = 0.1,
                 torch_dtype: Optional[torch.dtype] = None):
        super().__init__()
        kwargs = {}
        if torch_dtype is not None:
            kwargs["torch_dtype"] = torch_dtype
        self.backbone = AutoModel.from_pretrained(model_name, **kwargs)
        hidden_size = self.backbone.config.hidden_size
        self.scorer = nn.Sequential(nn.Dropout(dropout), nn.Linear(hidden_size, 1))

    def forward(self, input_ids, attention_mask, token_type_ids=None) -> torch.Tensor:
        kwargs = {"input_ids": input_ids, "attention_mask": attention_mask}
        if token_type_ids is not None:
            kwargs["token_type_ids"] = token_type_ids
        outputs = self.backbone(**kwargs)
        pooled = mean_pooling(outputs.last_hidden_state, attention_mask)
        return self.scorer(pooled).squeeze(-1)

    @torch.no_grad()
    def score_pairs(self, queries: Sequence[str], passages: Sequence[str],
                    tokenizer: AutoTokenizer, device: torch.device,
                    batch_size: int = 32, max_length: int = 384) -> torch.Tensor:
        self.eval()
        if len(queries) != len(passages):
            raise ValueError("queries and passages must have equal length")
        all_scores: List[torch.Tensor] = []
        for start in range(0, len(queries), batch_size):
            q_batch = list(queries[start:start + batch_size])
            p_batch = list(passages[start:start + batch_size])
            encoded = tokenizer(
                q_batch,
                p_batch,
                padding=True,
                truncation=True,
                max_length=max_length,
                return_tensors="pt",
            ).to(device)
            all_scores.append(self.forward(**encoded).cpu())
        if not all_scores:
            return torch.empty((0,))
        return torch.cat(all_scores, dim=0).float()


def listwise_contrastive_loss(pos_scores: torch.Tensor, neg_scores: torch.Tensor,
                              temperature: float = 0.05) -> torch.Tensor:
    """Listwise softmax loss over one positive and N negatives per query.

    pos_scores: [B], neg_scores: [B, N].
    """
    logits = torch.cat([pos_scores.unsqueeze(1), neg_scores], dim=1) / temperature
    labels = torch.zeros(pos_scores.size(0), dtype=torch.long, device=pos_scores.device)
    return F.cross_entropy(logits, labels)
