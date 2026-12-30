"""Dense bilingual retrieval over an in-memory passage collection."""
from __future__ import annotations

from dataclasses import dataclass
from typing import Iterable, List, Sequence

import torch
import torch.nn.functional as F
from transformers import AutoTokenizer


@dataclass
class Passage:
    id: str
    text: str
    lang: str = "zh"


@dataclass
class RetrievedPassage:
    passage: Passage
    score: float


class DenseRetriever:
    """Cosine-similarity dense retriever; suitable for small/medium KBs."""

    def __init__(self) -> None:
        self.passages: List[Passage] = []
        self.embeddings: torch.Tensor = torch.empty((0, 0))

    def index(self, encoder, tokenizer: AutoTokenizer, passages: Sequence[Passage],
              device: torch.device, batch_size: int = 64, max_length: int = 256) -> None:
        self.passages = list(passages)
        if not self.passages:
            self.embeddings = torch.empty((0, 0))
            return
        vectors = encoder.encode_texts(
            [p.text for p in self.passages],
            tokenizer,
            device,
            batch_size=batch_size,
            max_length=max_length,
        )
        self.embeddings = F.normalize(vectors.float(), p=2, dim=-1).cpu()
        if self.embeddings.size(0) != len(self.passages):
            raise RuntimeError("Embedding count does not match passage count")

    @torch.no_grad()
    def search(self, query_embedding: torch.Tensor, top_k: int = 50) -> List[RetrievedPassage]:
        if not self.passages or self.embeddings.numel() == 0:
            return []
        q = F.normalize(query_embedding.detach().float().cpu().reshape(1, -1), p=2, dim=-1)[0]
        sims = self.embeddings @ q
        k = min(top_k, len(self.passages))
        values, indices = torch.topk(sims, k=k)
        return [
            RetrievedPassage(passage=self.passages[int(i)], score=float(s))
            for s, i in zip(values.tolist(), indices.tolist())
        ]
