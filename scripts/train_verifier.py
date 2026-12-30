#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""Train the claim-evidence fact consistency verifier.

Data format (JSONL):
  {"claim": "...", "evidence": "...", "label": 1}   # 1 = supported / 0 = unsupported

Example:
  python scripts/train_verifier.py \
      --train data/train_verifier.jsonl \
      --output checkpoints/verifier.pt --epochs 3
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
from csc_rag.data import VerifierDataset, collate_verifier
from csc_rag.verifier import FactConsistencyVerifier


def resolve_device(name: str) -> torch.device:
    if name.startswith("cuda") and not torch.cuda.is_available():
        return torch.device("cpu")
    return torch.device(name)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", default=str(ROOT / "configs/default.json"))
    parser.add_argument("--train", required=True)
    parser.add_argument("--output", default=str(ROOT / "checkpoints/verifier.pt"))
    parser.add_argument("--epochs", type=int, default=3)
    parser.add_argument("--batch-size", type=int, default=16)
    parser.add_argument("--lr", type=float, default=2e-5)
    parser.add_argument("--max-steps", type=int, default=0)
    args = parser.parse_args()

    cfg = load_config(args.config)
    device = resolve_device(cfg.device)
    tokenizer = AutoTokenizer.from_pretrained(cfg.verifier_model)
    model = FactConsistencyVerifier(
        cfg.verifier_model,
        num_labels=cfg.verifier_num_labels,
        entailment_label=cfg.verifier_entailment_label,
    ).to(device)
    dataset = VerifierDataset(args.train)
    loader = DataLoader(
        dataset,
        batch_size=args.batch_size,
        shuffle=True,
        collate_fn=lambda batch: collate_verifier(
            batch, tokenizer, max_length=cfg.verifier_max_length
        ),
    )
    optimizer = torch.optim.AdamW(model.parameters(), lr=args.lr)
    criterion = torch.nn.CrossEntropyLoss()

    model.train()
    for epoch in range(1, args.epochs + 1):
        total_loss = 0.0
        steps = 0
        for batch in loader:
            inputs = batch["inputs"].to(device)
            labels = batch["labels"].to(device)
            optimizer.zero_grad(set_to_none=True)
            logits = model(**inputs)
            loss = criterion(logits, labels)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            optimizer.step()
            total_loss += float(loss.detach())
            steps += 1
            if args.max_steps and steps >= args.max_steps:
                break
        avg = total_loss / max(steps, 1)
        print(f"[verifier] epoch {epoch}/{args.epochs} loss={avg:.4f} steps={steps}")

    out = Path(args.output)
    out.parent.mkdir(parents=True, exist_ok=True)
    torch.save(model.state_dict(), out)
    print(f"saved {out}")


if __name__ == "__main__":
    main()
