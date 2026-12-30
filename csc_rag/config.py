"""Configuration objects for the CSC-RAG prototype."""
from __future__ import annotations

import json
from dataclasses import dataclass, asdict
from pathlib import Path
from typing import Any


@dataclass
class CSCRAGConfig:
    # Backbones (HuggingFace model ids or local paths)
    encoder_model: str = "xlm-roberta-base"
    reranker_model: str = "xlm-roberta-base"
    verifier_model: str = "xlm-roberta-base"
    generator_model: str = "Qwen/Qwen2.5-7B-Instruct"

    # Encoder / reranker / verifier
    projection_dim: int = 768
    encoder_temperature: float = 0.07
    align_weight: float = 1.0
    reranker_temperature: float = 0.05
    verifier_num_labels: int = 2
    verifier_entailment_label: int = 1

    # Retrieval and filtering
    top_k: int = 50
    top_m: int = 5
    rerank_threshold: float = 0.35

    # Fact-consistency verification
    consistency_threshold: float = 0.65
    lambda_min: float = 0.6
    max_corrections: int = 2

    # Tokenization / generation
    encoder_max_length: int = 256
    reranker_max_length: int = 384
    verifier_max_length: int = 256
    generator_max_input_length: int = 4096
    generator_max_new_tokens: int = 256
    generator_temperature: float = 0.2
    generator_top_p: float = 0.9

    # Runtime
    device: str = "cuda"
    generator_device: str = "cuda"
    bf16: bool = True

    @classmethod
    def from_dict(cls, values: dict[str, Any]) -> "CSCRAGConfig":
        known = {f for f in cls.__dataclass_fields__}
        return cls(**{k: v for k, v in values.items() if k in known})

    @classmethod
    def from_json(cls, path: str | Path) -> "CSCRAGConfig":
        with open(path, "r", encoding="utf-8") as f:
            return cls.from_dict(json.load(f))

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


def load_config(path: str | Path) -> CSCRAGConfig:
    return CSCRAGConfig.from_json(path)
