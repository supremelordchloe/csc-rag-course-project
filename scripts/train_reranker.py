#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""Train the contrastive cross-encoder reranker.

Data format (JSONL):
  {"query": "...", "positive": "...", "negatives": ["...", "..."]}

Example:
  python scripts/train_reranker.py \
      --train data/train_reranker.jsonl \
      --output checkpoints/reranker.pt --epochs 3
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import torch
from torch.utils.data import DataLoader
from transformers import AutoTokenizer

from csc_rag.config import load_config
from csc_rag.data import ContrastiveDataset, collate_reranker
from csc_rag.reranker import ContrastiveReranker, listwise_contrastive_loss


def resolve_device(name: str) -> torch.device:
    if name.startswith("cuda") and not torch.cuda.is_available():
        return torch.device("cpu")
    return torch.device(name)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", default=str(ROOT / "configs/default.json"))
    parser.add_argument("--train", required=True)
    parser.add_argument("--output", default=str(ROOT / "checkpoints/reranker.pt"))
    parser.add_argument("--epochs", type=int, default=3)
    parser.add_argument("--batch-size", type=int, default=16)
    parser.add_argument("--num-negatives", type=int, default=4)
    parser.add_argument("--lr", type=float, default=2e-5)
    parser.add_argument("--max-steps", type=int, default=0)
    args = parser.parse_args()

    cfg = load_config(args.config)
    device = resolve_device(cfg.device)
    tokenizer = AutoTokenizer.from_pretrained(cfg.reranker_model)
    model = ContrastiveReranker(cfg.reranker_model).to(device)
    dataset = ContrastiveDataset(args.train)
    loader = DataLoader(
        dataset,
        batch_size=args.batch_size,
        shuffle=True,
        collate_fn=lambda batch: collate_reranker(
            batch,
            tokenizer,
            max_length=cfg.reranker_max_length,
            num_negatives=args.num_negatives,
        ),
    )
    optimizer = torch.optim.AdamW(model.parameters(), lr=args.lr)

    model.train()
    for epoch in range(1, args.epochs + 1):
        total_loss = 0.0
        steps = 0
        for batch in loader:
            pos = batch["positive"].to(device)
            neg = batch["negative"].to(device)
            bsz = pos["input_ids"].size(0)
            optimizer.zero_grad(set_to_none=True)
            pos_scores = model(**pos)
            neg_scores = model(**neg).reshape(bsz, args.num_negatives)
            loss = listwise_contrastive_loss(
                pos_scores, neg_scores, temperature=cfg.reranker_temperature
            )
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            optimizer.step()
            total_loss += float(loss.detach())
            steps += 1
            if args.max_steps and steps >= args.max_steps:
                break
        avg = total_loss / max(steps, 1)
        print(f"[reranker] epoch {epoch}/{args.epochs} loss={avg:.4f} steps={steps}")

    out = Path(args.output)
    out.parent.mkdir(parents=True, exist_ok=True)
    torch.save(model.state_dict(), out)
    print(f"saved {out}")


if __name__ == "__main__":
    main()
