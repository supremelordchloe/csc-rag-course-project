#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""Run the CSC-RAG pipeline on one question.

Example:
  python scripts/run_pipeline.py --kb data/kb.jsonl \
      --question "某地区某种作物的适宜播种期是什么时候？" \
      --encoder-checkpoint checkpoints/encoder.pt \
      --reranker-checkpoint checkpoints/reranker.pt \
      --verifier-checkpoint checkpoints/verifier.pt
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
from csc_rag.data import load_knowledge_base
from csc_rag.pipeline import CSCRAGPipeline


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", default=str(ROOT / "configs/default.json"))
    parser.add_argument("--kb", required=True)
    parser.add_argument("--question", required=True)
    parser.add_argument("--encoder-checkpoint", default=None)
    parser.add_argument("--reranker-checkpoint", default=None)
    parser.add_argument("--verifier-checkpoint", default=None)
    args = parser.parse_args()

    cfg = load_config(args.config)
    pipeline = CSCRAGPipeline(cfg)
    pipeline.load_checkpoints(
        encoder=args.encoder_checkpoint,
        reranker=args.reranker_checkpoint,
        verifier=args.verifier_checkpoint,
    )
    pipeline.index_knowledge_base(load_knowledge_base(args.kb))
    result = pipeline.answer(args.question)
    print(json.dumps(result.to_dict(), ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
