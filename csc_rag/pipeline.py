"""End-to-end CSC-RAG inference pipeline."""
from __future__ import annotations

from dataclasses import asdict, dataclass
from typing import Dict, List, Optional, Sequence, Tuple, Union

import torch
from transformers import AutoTokenizer

from .config import CSCRAGConfig
from .encoders import BilingualContrastiveEncoder
from .generator import TransformersGenerator
from .reranker import ContrastiveReranker
from .retrieval import DenseRetriever, Passage, RetrievedPassage
from .verifier import FactConsistencyVerifier, consistency_from_support, split_claims


@dataclass
class CSCRAGResult:
    question: str
    answer: str
    evidence: List[Dict]
    candidates: List[Dict]
    claims: List[Dict]
    consistency: float
    hallucination_detected: bool
    attempts: int
    notes: str = ""

    def to_dict(self) -> Dict:
        return asdict(self)


def _resolve_device(name: str) -> torch.device:
    if name.startswith("cuda") and not torch.cuda.is_available():
        return torch.device("cpu")
    return torch.device(name)


class CSCRAGPipeline:
    """Bilingual retrieval + contrastive reranking + claim-level verification."""

    def __init__(self, config: CSCRAGConfig):
        self.config = config
        self.device = _resolve_device(config.device)
        self.generator_device = _resolve_device(config.generator_device or config.device)
        self.dtype = torch.bfloat16 if (config.bf16 and self.device.type == "cuda") else None
        self.generator_dtype = torch.bfloat16 if (config.bf16 and self.generator_device.type == "cuda") else None

        self.encoder_tokenizer = AutoTokenizer.from_pretrained(config.encoder_model)
        self.reranker_tokenizer = AutoTokenizer.from_pretrained(config.reranker_model)
        self.verifier_tokenizer = AutoTokenizer.from_pretrained(config.verifier_model)

        self.encoder = BilingualContrastiveEncoder(
            config.encoder_model,
            projection_dim=config.projection_dim,
            torch_dtype=self.dtype,
        ).to(self.device).eval()
        self.reranker = ContrastiveReranker(
            config.reranker_model,
            torch_dtype=self.dtype,
        ).to(self.device).eval()
        self.verifier = FactConsistencyVerifier(
            config.verifier_model,
            num_labels=config.verifier_num_labels,
            entailment_label=config.verifier_entailment_label,
            torch_dtype=self.dtype,
        ).to(self.device).eval()
        self.generator = TransformersGenerator(
            config.generator_model,
            device=self.generator_device,
            max_input_length=config.generator_max_input_length,
            max_new_tokens=config.generator_max_new_tokens,
            temperature=config.generator_temperature,
            top_p=config.generator_top_p,
            torch_dtype=self.generator_dtype,
        )
        self.retriever = DenseRetriever()

    def load_checkpoints(self, encoder: Optional[str] = None,
                         reranker: Optional[str] = None,
                         verifier: Optional[str] = None) -> None:
        """Load fine-tuned state_dicts saved by scripts/train_*.py."""
        if encoder:
            state = torch.load(encoder, map_location=self.device)
            self.encoder.load_state_dict(state)
            self.encoder.to(self.device).eval()
        if reranker:
            state = torch.load(reranker, map_location=self.device)
            self.reranker.load_state_dict(state)
            self.reranker.to(self.device).eval()
        if verifier:
            state = torch.load(verifier, map_location=self.device)
            self.verifier.load_state_dict(state)
            self.verifier.to(self.device).eval()

    def index_knowledge_base(self, passages: Sequence[Union[Passage, Dict]]) -> None:
        converted: List[Passage] = []
        for p in passages:
            if isinstance(p, Passage):
                converted.append(p)
            else:
                converted.append(Passage(id=str(p["id"]), text=str(p["text"]), lang=str(p.get("lang", "zh"))))
        self.retriever.index(
            self.encoder,
            self.encoder_tokenizer,
            converted,
            self.device,
            max_length=self.config.encoder_max_length,
        )

    def retrieve(self, question: str, top_k: Optional[int] = None) -> List[RetrievedPassage]:
        q_emb = self.encoder.encode_texts(
            [question],
            self.encoder_tokenizer,
            self.device,
            max_length=self.config.encoder_max_length,
        )
        return self.retriever.search(q_emb, top_k=top_k or self.config.top_k)

    def rerank(self, question: str, candidates: Sequence[RetrievedPassage]
               ) -> Tuple[List[RetrievedPassage], List[RetrievedPassage]]:
        if not candidates:
            return [], []
        scores = self.reranker.score_pairs(
            [question] * len(candidates),
            [c.passage.text for c in candidates],
            self.reranker_tokenizer,
            self.device,
            max_length=self.config.reranker_max_length,
        )
        scored = [
            RetrievedPassage(passage=c.passage, score=float(s))
            for c, s in zip(candidates, scores.tolist())
        ]
        scored.sort(key=lambda x: x.score, reverse=True)
        kept = [x for x in scored if x.score >= self.config.rerank_threshold]
        return kept[:self.config.top_m], scored

    def _verify(self, answer: str, evidence: Sequence[RetrievedPassage]
                ) -> Tuple[List[Dict], float]:
        claims = split_claims(answer)
        if not claims or not evidence:
            return [], 0.0
        support_matrix = self.verifier.score_claims(
            claims,
            [e.passage.text for e in evidence],
            self.verifier_tokenizer,
            self.device,
            max_length=self.config.verifier_max_length,
        )
        if support_matrix.numel() == 0:
            return [], 0.0
        support = support_matrix.max(dim=1).values
        best_indices = support_matrix.argmax(dim=1).tolist()
        score = consistency_from_support(support, lambda_min=self.config.lambda_min)
        claim_info = []
        for i, claim in enumerate(claims):
            claim_info.append({
                "text": claim,
                "support": float(support[i]),
                "best_evidence_id": evidence[int(best_indices[i])].passage.id,
            })
        return claim_info, score

    @staticmethod
    def _evidence_dicts(items: Sequence[RetrievedPassage]) -> List[Dict]:
        return [
            {
                "id": x.passage.id,
                "text": x.passage.text,
                "lang": x.passage.lang,
                "score": x.score,
            }
            for x in items
        ]

    def answer(self, question: str) -> CSCRAGResult:
        candidates = self.retrieve(question)
        kept, ranked = self.rerank(question, candidates)
        candidate_dicts = self._evidence_dicts(ranked[:self.config.top_k])

        if not kept:
            return CSCRAGResult(
                question=question,
                answer="证据不足，无法确认。",
                evidence=[],
                candidates=candidate_dicts,
                claims=[],
                consistency=0.0,
                hallucination_detected=True,
                attempts=0,
                notes="没有候选证据达到重排阈值，系统拒答",
            )

        evidence_texts = [x.passage.text for x in kept]
        draft = self.generator.generate(question, evidence_texts)
        attempts = 0
        claim_info: List[Dict] = []
        consistency = 0.0

        for attempt in range(self.config.max_corrections + 1):
            claim_info, consistency = self._verify(draft, kept)
            if consistency >= self.config.consistency_threshold:
                return CSCRAGResult(
                    question=question,
                    answer=draft,
                    evidence=self._evidence_dicts(kept),
                    candidates=candidate_dicts,
                    claims=claim_info,
                    consistency=consistency,
                    hallucination_detected=False,
                    attempts=attempts,
                )
            if attempt == self.config.max_corrections:
                break
            report = {"consistency": consistency, "claims": claim_info}
            draft = self.generator.generate(
                question,
                evidence_texts,
                draft=draft,
                verification_report=report,
            )
            attempts += 1

        return CSCRAGResult(
            question=question,
            answer="证据不足，无法确认。",
            evidence=self._evidence_dicts(kept),
            candidates=candidate_dicts,
            claims=claim_info,
            consistency=consistency,
            hallucination_detected=True,
            attempts=attempts,
            notes="修正后仍低于一致性阈值，返回保守拒答",
        )
