#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""Evaluate CSC-RAG on a JSONL test set.

Test JSONL fields:
  question            required
  gold_doc_ids        optional list of supporting passage ids (for Recall/MRR)
  reference_answer    optional reference answer (for EM / token-F1)
  hallucination_label optional 0/1 label (for flag precision/recall)

Example:
  python scripts/evaluate.py --kb data/kb.jsonl --test data/test.jsonl \
      --encoder-checkpoint checkpoints/encoder.pt \
      --reranker-checkpoint checkpoints/reranker.pt \
      --verifier-checkpoint checkpoints/verifier.pt \
      --output outputs/predictions.jsonl
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from csc_rag.config import load_config
from csc_rag.data import load_knowledge_base, read_jsonl
from csc_rag.metrics import (
    exact_match,
    hallucination_rate,
    mrr_at_k,
    recall_at_k,
    token_f1,
)
from csc_rag.pipeline import CSCRAGPipeline


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", default=str(ROOT / "configs/default.json"))
    parser.add_argument("--kb", required=True)
    parser.add_argument("--test", required=True)
    parser.add_argument("--output", default=str(ROOT / "outputs/predictions.jsonl"))
    parser.add_argument("--encoder-checkpoint", default=None)
    parser.add_argument("--reranker-checkpoint", default=None)
    parser.add_argument("--verifier-checkpoint", default=None)
    parser.add_argument("--limit", type=int, default=0, help="0 means all test questions")
    args = parser.parse_args()

    cfg = load_config(args.config)
    pipeline = CSCRAGPipeline(cfg)
    pipeline.load_checkpoints(
        encoder=args.encoder_checkpoint,
        reranker=args.reranker_checkpoint,
        verifier=args.verifier_checkpoint,
    )
    pipeline.index_knowledge_base(load_knowledge_base(args.kb))

    rows = read_jsonl(args.test)
    if args.limit:
        rows = rows[:args.limit]

    out_path = Path(args.output)
    out_path.parent.mkdir(parents=True, exist_ok=True)

    recalls = []
    mrrs = []
    ems = []
    f1s = []
    flags = []
    gold_flags = []
    predictions = []

    for i, row in enumerate(rows, 1):
        question = str(row["question"])
        result = pipeline.answer(question)
        recovered_ids = [x["id"] for x in result.evidence]
        gold_ids = [str(x) for x in row.get("gold_doc_ids", [])] if row.get("gold_doc_ids") else []

        item = {
            "question": question,
            "answer": result.answer,
            "evidence_ids": recovered_ids,
            "consistency": result.consistency,
            "hallucination_detected": result.hallucination_detected,
            "attempts": result.attempts,
            "claims": result.claims,
            "notes": result.notes,
        }
        if gold_ids:
            recalls.append(recall_at_k(recovered_ids, gold_ids, k=cfg.top_m))
            mrrs.append(mrr_at_k(recovered_ids, gold_ids, k=10))
        if row.get("reference_answer"):
            ref = str(row["reference_answer"])
            ems.append(exact_match(result.answer, ref))
            f1s.append(token_f1(result.answer, ref))
            item["reference_answer"] = ref
        flags.append(result.hallucination_detected)
        if row.get("hallucination_label") is not None:
            gold_flags.append(bool(int(row["hallucination_label"])))
        predictions.append(item)
        print(f"[{i}/{len(rows)}] consistency={result.consistency:.3f} flagged={result.hallucination_detected}")

    with open(out_path, "w", encoding="utf-8") as f:
        for item in predictions:
            f.write(json.dumps(item, ensure_ascii=False) + "\n")

    def mean_or_none(values):
        return round(sum(values) / len(values), 4) if values else None

    summary = {
        "n": len(rows),
        "recall_at_5": mean_or_none(recalls),
        "mrr_at_10": mean_or_none(mrrs),
        "exact_match": mean_or_none(ems),
        "token_f1": mean_or_none(f1s),
        "flagged_rate": round(hallucination_rate(flags), 4),
    }
    if gold_flags and len(gold_flags) == len(flags):
        tp = sum(1 for p, g in zip(flags, gold_flags) if p and g)
        fp = sum(1 for p, g in zip(flags, gold_flags) if p and not g)
        fn = sum(1 for p, g in zip(flags, gold_flags) if (not p) and g)
        summary["flag_precision"] = round(tp / (tp + fp), 4) if tp + fp else None
        summary["flag_recall"] = round(tp / (tp + fn), 4) if tp + fn else None
    print(json.dumps(summary, ensure_ascii=False, indent=2))
    print(f"predictions saved to {out_path}")


if __name__ == "__main__":
    main()
