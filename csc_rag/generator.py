"""LLM generation wrapper and prompts for grounded answers / corrections."""
from __future__ import annotations

import json
from typing import Any, List, Optional, Sequence

import torch
from transformers import AutoModelForCausalLM, AutoTokenizer


SYSTEM_PROMPT = (
    "你是一个严谨的低资源语言问答助手。只能依据给定证据回答问题；"
    "如果证据不足，必须明确说“证据不足，无法确认”。"
    "不要引入证据中没有的数字、日期、实体或结论。"
)


def build_user_prompt(question: str, evidence: Sequence[str],
                      draft: Optional[str] = None,
                      verification_report: Optional[dict[str, Any]] = None) -> str:
    ev_text = "\n".join(f"[{i + 1}] {t}" for i, t in enumerate(evidence))
    lines = [
        f"问题：{question}",
        f"证据：\n{ev_text}",
        "请用低资源语言（或题目要求的语言）给出简洁、可核验的回答，并在括号中标注证据编号。",
    ]
    if draft:
        lines.append(f"原草稿答案：{draft}")
        lines.append(
            "上一轮校验发现以下陈述缺乏证据支持：\n"
            + json.dumps(verification_report or {}, ensure_ascii=False)
        )
        lines.append("请只依据证据重写答案，删除或改正所有无证据支持的 claim；证据不足则直接说明。")
    return "\n".join(lines)


class TransformersGenerator:
    """Local HuggingFace causal LM wrapper."""

    def __init__(self, model_name: str, device: torch.device,
                 max_input_length: int = 4096,
                 max_new_tokens: int = 256,
                 temperature: float = 0.2,
                 top_p: float = 0.9,
                 torch_dtype: Optional[torch.dtype] = None) -> None:
        self.device = device
        self.max_input_length = max_input_length
        self.max_new_tokens = max_new_tokens
        self.temperature = temperature
        self.top_p = top_p
        self.tokenizer = AutoTokenizer.from_pretrained(model_name, use_fast=True)
        if self.tokenizer.pad_token is None:
            self.tokenizer.pad_token = self.tokenizer.eos_token
        kwargs = {}
        if torch_dtype is not None:
            kwargs["torch_dtype"] = torch_dtype
        self.model = AutoModelForCausalLM.from_pretrained(model_name, **kwargs)
        self.model.to(device)
        self.model.eval()

    def _format_prompt(self, question: str, evidence: Sequence[str],
                       draft: Optional[str], verification_report: Optional[dict[str, Any]]) -> str:
        user_prompt = build_user_prompt(question, evidence, draft=draft, verification_report=verification_report)
        if getattr(self.tokenizer, "chat_template", None):
            messages = [
                {"role": "system", "content": SYSTEM_PROMPT},
                {"role": "user", "content": user_prompt},
            ]
            return self.tokenizer.apply_chat_template(
                messages, tokenize=False, add_generation_prompt=True
            )
        return f"系统：{SYSTEM_PROMPT}\n\n用户：{user_prompt}\n\n助手："

    @torch.no_grad()
    def generate(self, question: str, evidence: Sequence[str],
                 draft: Optional[str] = None,
                 verification_report: Optional[dict[str, Any]] = None) -> str:
        prompt = self._format_prompt(question, evidence, draft=draft, verification_report=verification_report)
        encoded = self.tokenizer(
            prompt,
            return_tensors="pt",
            truncation=True,
            max_length=self.max_input_length,
        ).to(self.device)
        do_sample = self.temperature is not None and self.temperature > 0
        gen_kwargs: dict[str, Any] = {
            "max_new_tokens": self.max_new_tokens,
            "do_sample": do_sample,
            "pad_token_id": self.tokenizer.pad_token_id,
            "eos_token_id": self.tokenizer.eos_token_id,
        }
        if do_sample:
            gen_kwargs.update({"temperature": self.temperature, "top_p": self.top_p})
        output = self.model.generate(**encoded, **gen_kwargs)
        generated = output[0][encoded["input_ids"].shape[1]:]
        return self.tokenizer.decode(generated, skip_special_tokens=True).strip()
