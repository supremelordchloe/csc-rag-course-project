"""Bilingual contrastive semantic encoder and contrastive losses."""
from __future__ import annotations

from typing import Iterable, Optional

import torch
import torch.nn as nn
import torch.nn.functional as F
from transformers import AutoModel, AutoTokenizer


def mean_pooling(last_hidden_state: torch.Tensor, attention_mask: torch.Tensor) -> torch.Tensor:
    mask = attention_mask.unsqueeze(-1).type_as(last_hidden_state)
    pooled = (last_hidden_state * mask).sum(dim=1)
    return pooled / mask.sum(dim=1).clamp(min=1e-9)


class BilingualContrastiveEncoder(nn.Module):
    """Shared multilingual encoder + projection head.

    Both the low-resource query and the bilingual passage are encoded by the
    same weights, then L2-normalized into a shared semantic space.
    """

    def __init__(self, model_name: str, projection_dim: int = 768, dropout: float = 0.1,
                 torch_dtype: Optional[torch.dtype] = None):
        super().__init__()
        kwargs = {}
        if torch_dtype is not None:
            kwargs["torch_dtype"] = torch_dtype
        self.backbone = AutoModel.from_pretrained(model_name, **kwargs)
        hidden_size = self.backbone.config.hidden_size
        self.projector = nn.Sequential(
            nn.Linear(hidden_size, hidden_size),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(hidden_size, projection_dim),
        )

    def forward(self, input_ids, attention_mask, token_type_ids=None) -> torch.Tensor:
        kwargs = {"input_ids": input_ids, "attention_mask": attention_mask}
        if token_type_ids is not None:
            kwargs["token_type_ids"] = token_type_ids
        outputs = self.backbone(**kwargs)
        pooled = mean_pooling(outputs.last_hidden_state, attention_mask)
        return F.normalize(self.projector(pooled), p=2, dim=-1)

    @torch.no_grad()
    def encode_texts(self, texts: Iterable[str], tokenizer: AutoTokenizer,
                     device: torch.device, batch_size: int = 64, max_length: int = 256) -> torch.Tensor:
        self.eval()
        texts = list(texts)
        vectors = []
        for start in range(0, len(texts), batch_size):
            batch_texts = texts[start:start + batch_size]
            encoded = tokenizer(
                batch_texts,
                padding=True,
                truncation=True,
                max_length=max_length,
                return_tensors="pt",
            ).to(device)
            vectors.append(self.forward(**encoded).cpu())
        if not vectors:
            return torch.empty((0, self.projector[-1].out_features))
        return torch.cat(vectors, dim=0)


def info_nce_loss(query_emb: torch.Tensor, positive_emb: torch.Tensor,
                  negative_emb: torch.Tensor, temperature: float = 0.07) -> torch.Tensor:
    """InfoNCE with one positive and N hard negatives per query.

    query_emb/positive_emb: [B, D]; negative_emb: [B, N, D].
    """
    pos_logits = (query_emb * positive_emb).sum(dim=-1, keepdim=True)
    neg_logits = torch.einsum("bd,bnd->bn", query_emb, negative_emb)
    logits = torch.cat([pos_logits, neg_logits], dim=1) / temperature
    labels = torch.zeros(query_emb.size(0), dtype=torch.long, device=query_emb.device)
    return F.cross_entropy(logits, labels)


def symmetric_contrastive_loss(a: torch.Tensor, b: torch.Tensor,
                               temperature: float = 0.07) -> torch.Tensor:
    """Symmetric in-batch contrastive loss, used for parallel sentence alignment."""
    if a.size(0) != b.size(0):
        raise ValueError("Parallel batch sizes must match")
    logits = a @ b.t() / temperature
    labels = torch.arange(a.size(0), device=a.device)
    return 0.5 * (F.cross_entropy(logits, labels) + F.cross_entropy(logits.t(), labels))
