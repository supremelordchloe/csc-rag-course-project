#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""Train the bilingual contrastive encoder with InfoNCE (+ optional align loss).

Data format (JSONL):
  {"query": "...", "positive": "...", "negatives": ["...", "..."],
   "translation": "..." (optional, Chinese translation of query)}

Example:
  python scripts/train_encoder.py \
      --train data/train_encoder.jsonl \
      --output checkpoints/encoder.pt --epochs 3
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
from csc_rag.data import ContrastiveDataset, collate_contrastive
from csc_rag.encoders import (
    BilingualContrastiveEncoder,
    info_nce_loss,
    symmetric_contrastive_loss,
)


def resolve_device(name: str) -> torch.device:
    if name.startswith("cuda") and not torch.cuda.is_available():
        return torch.device("cpu")
    return torch.device(name)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", default=str(ROOT / "configs/default.json"))
    parser.add_argument("--train", required=True)
    parser.add_argument("--output", default=str(ROOT / "checkpoints/encoder.pt"))
    parser.add_argument("--epochs", type=int, default=3)
    parser.add_argument("--batch-size", type=int, default=16)
    parser.add_argument("--num-negatives", type=int, default=4)
    parser.add_argument("--lr", type=float, default=2e-5)
    parser.add_argument("--max-steps", type=int, default=0, help="0 means full epoch")
    args = parser.parse_args()

    cfg = load_config(args.config)
    device = resolve_device(cfg.device)
    tokenizer = AutoTokenizer.from_pretrained(cfg.encoder_model)
    model = BilingualContrastiveEncoder(
        cfg.encoder_model, projection_dim=cfg.projection_dim
    ).to(device)
    dataset = ContrastiveDataset(args.train)
    loader = DataLoader(
        dataset,
        batch_size=args.batch_size,
        shuffle=True,
        collate_fn=lambda batch: collate_contrastive(
            batch,
            tokenizer,
            max_length=cfg.encoder_max_length,
            num_negatives=args.num_negatives,
        ),
    )
    optimizer = torch.optim.AdamW(model.parameters(), lr=args.lr)

    model.train()
    for epoch in range(1, args.epochs + 1):
        total_loss = 0.0
        steps = 0
        for batch in loader:
            q = batch["query"].to(device)
            pos = batch["positive"].to(device)
            neg = batch["negative"].to(device)
            bsz = q["input_ids"].size(0)
            optimizer.zero_grad(set_to_none=True)
            q_emb = model(**q)
            pos_emb = model(**pos)
            neg_emb = model(**neg).reshape(bsz, args.num_negatives, -1)
            loss = info_nce_loss(q_emb, pos_emb, neg_emb, temperature=cfg.encoder_temperature)
            if batch.get("translation") is not None:
                trans = batch["translation"].to(device)
                trans_emb = model(**trans)
                loss = loss + cfg.align_weight * symmetric_contrastive_loss(
                    q_emb, trans_emb, temperature=cfg.encoder_temperature
                )
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            optimizer.step()
            total_loss += float(loss.detach())
            steps += 1
            if args.max_steps and steps >= args.max_steps:
                break
        avg = total_loss / max(steps, 1)
        print(f"[encoder] epoch {epoch}/{args.epochs} loss={avg:.4f} steps={steps}")

    out = Path(args.output)
    out.parent.mkdir(parents=True, exist_ok=True)
    torch.save(model.state_dict(), out)
    print(f"saved {out}")


if __name__ == "__main__":
    main()
