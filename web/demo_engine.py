#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""轻量演示引擎：无需 GPU / 模型权重即可展示 CSC-RAG 的完整流程。

说明：该引擎使用内置小型知识库与字符 n-gram 检索/重排/校验，仅用于课程演示；
完整的双语对比编码、跨编码器重排与 NLI 校验由 csc_rag/ 下的 PyTorch 模块实现。
"""
from __future__ import annotations

import math
import re
from collections import Counter
from typing import Dict, List

KNOWLEDGE_BASE = [
    {"id": "d1", "lang": "zh", "text": "某地区农技推广资料指出，该地区主要粮食作物的适宜播种期为3月下旬至4月上旬，具体应以当地土壤墒情和气象预报为准。"},
    {"id": "d2", "lang": "zh", "text": "该作物生长期需保持土壤湿润但避免积水，拔节期和抽穗期是需水关键期，宜采用沟灌或喷灌。"},
    {"id": "d3", "lang": "zh", "text": "高原地区青稞适宜种植在海拔2500至4000米区域，应选择抗寒、早熟品种，并注意防治锈病。"},
    {"id": "d4", "lang": "zh", "text": "某地区农机安全提示：旋耕机作业前需检查刀轴与防护罩，田间作业时严禁靠近旋转部件。"},
    {"id": "d5", "lang": "zh", "text": "某地区教育部门通知：中小学营养餐补助按学期发放，学校应公示补助名单和金额。"},
    {"id": "d6", "lang": "zh", "text": "某地区牦牛养殖资料建议：冬季应适当补饲，妊娠母牛需增加精料比例并保证饮水。"},
    {"id": "d7", "lang": "zh", "text": "该地区气象资料表明，6月至8月为雨季，降水集中，山区需防范滑坡和泥石流。"},
]

STOP_CHARS = set("的是了在和有与及或为对从到将把被这那其之也都很更还就而于以可需要请什么怎样如何吗呢？?，。；：、（）() “”")


def _ngrams(text: str):
    text = re.sub(r"\s+", "", text or "")
    chars = [c for c in text if c not in STOP_CHARS]
    grams = []
    for n in (1, 2):
        grams.extend("".join(chars[i:i + n]) for i in range(len(chars) - n + 1))
    return grams


def _sim(a: str, b: str) -> float:
    ca, cb = Counter(_ngrams(a)), Counter(_ngrams(b))
    if not ca or not cb:
        return 0.0
    common = sum((ca & cb).values())
    return common / math.sqrt(sum(ca.values()) * sum(cb.values()))


def _sentences(text: str) -> List[str]:
    parts = [p.strip() for p in re.split(r"[。！？!?；;\n]+", text or "") if len(p.strip()) >= 2]
    return parts


def retrieve(question: str, top_k: int = 5):
    scored = [{"id": d["id"], "text": d["text"], "lang": d["lang"], "score": _sim(question, d["text"])}
              for d in KNOWLEDGE_BASE]
    scored.sort(key=lambda x: x["score"], reverse=True)
    return scored[:top_k]


def pipeline(question: str):
    cand = retrieve(question)
    rerank_threshold = 0.12
    kept = [c for c in cand if c["score"] >= rerank_threshold][:3]
    if not kept:
        return {
            "question": question,
            "answer": "证据不足，无法确认。",
            "consistency": 0.0,
            "hallucination_detected": True,
            "attempts": 0,
            "evidence": [],
            "claims": [],
            "candidates": cand,
            "notes": "没有候选证据通过重排阈值，系统返回保守拒答",
            "mode": "demo",
        }
    # 从最优证据中抽取与问题最相关的句子
    best = kept[0]
    sentences = _sentences(best["text"])
    answer = max(sentences, key=lambda s: _sim(question, s)) if sentences else best["text"]
    evidence_texts = [k["text"] for k in kept]
    claims = _sentences(answer)
    support = []
    for c in claims:
        scores = [_sim(c, e) for e in evidence_texts]
        best_i = max(range(len(scores)), key=lambda i: scores[i])
        support.append({"text": c, "support": round(scores[best_i], 4), "best_evidence_id": kept[best_i]["id"]})
    if not support:
        return {
            "question": question, "answer": "证据不足，无法确认。", "consistency": 0.0,
            "hallucination_detected": True, "attempts": 0, "evidence": kept,
            "claims": [], "candidates": cand, "notes": "未能拆分 claim", "mode": "demo",
        }
    vals = [s["support"] for s in support]
    consistency = round(0.6 * min(vals) + 0.4 * (sum(vals) / len(vals)), 4)
    flagged = consistency < 0.65
    return {
        "question": question,
        "answer": answer,
        "consistency": consistency,
        "hallucination_detected": flagged,
        "attempts": 0,
        "evidence": kept,
        "claims": support,
        "candidates": cand,
        "notes": "演示模式：基于内置知识库的字符 n-gram 检索与抽取式回答；用于展示流程，不代表真实模型性能。",
        "mode": "demo",
    }
