# CSC-RAG Prototype（PyTorch）

面向低资源语言的大模型幻觉抑制原型：**双语对比语义编码器 + 对比式检索重排 + 事实一致性校验与修正**。

本目录是与《课堂报告5：面向低资源语言的大模型幻觉抑制——基于对比式检索增强的文本生成方案》对应的**可训练原型代码**。报告第 5 章的数值是课程环境下按统一协议构造的**受控合成数据仿真结果**，不是本目录代码在本机跑出来的数值；本机没有安装 PyTorch、没有 GPU 训练环境和真实低资源语料/LLM 权重，因此本代码包交付的是结构完整、可扩展的实现原型，需要在具备 GPU 和模型权限的环境中训练后使用。

## 目录结构

```
csc_rag_prototype/
├── README.md
├── requirements.txt
├── configs/
│   └── default.json              # 模型名、阈值、top-k、最大修正次数等
├── csc_rag/
│   ├── __init__.py
│   ├── config.py                 # 配置 dataclass
│   ├── encoders.py               # 双语对比编码器 + InfoNCE + 句对齐损失
│   ├── reranker.py               # 跨编码器重排器 + listwise 对比损失
│   ├── verifier.py               # claim 拆分 + claim 级事实一致性校验
│   ├── retrieval.py              # 稠密双语检索（内存余弦索引）
│   ├── generator.py              # HuggingFace 因果 LLM 封装与提示词
│   ├── pipeline.py               # 端到端检索—重排—生成—校验—修正
│   ├── data.py                   # JSONL 数据集、collator
│   └── metrics.py                # Recall@k / MRR / EM / token-F1 / flag rate
├── scripts/
│   ├── train_encoder.py          # 训练双语对比编码器
│   ├── train_reranker.py         # 训练对比式重排器
│   ├── train_verifier.py         # 训练事实一致性校验器
│   ├── run_pipeline.py           # 单条问题推理
│   └── evaluate.py               # 测试集评测与结果导出
└── web/
    ├── server.py                 # 纯标准库 HTTP 服务（/api/answer, /api/status）
    ├── demo_engine.py            # 无需 GPU 的轻量演示引擎（7 篇内置知识库）
    └── static/index.html         # 浏览器前端页面
```

## 与报告方法的对应关系

| 报告部分 | 代码位置 |
|---|---|
| 4.1 双语对比语义编码器 | `csc_rag/encoders.py` |
| 4.2 对比式检索重排 | `csc_rag/reranker.py`、`csc_rag/retrieval.py` |
| 4.3 事实一致性校验与修正 | `csc_rag/verifier.py`、`csc_rag/pipeline.py`、`csc_rag/generator.py` |
| 4.4 推理算法 1 | `CSCRAGPipeline.answer()` |
| 5.1 评价指标 | `csc_rag/metrics.py`、`scripts/evaluate.py` |

## 环境安装

```bash
cd csc_rag_prototype
python -m venv .venv
# Windows: .venv\Scripts\activate
source .venv/bin/activate
pip install -r requirements.txt
```

需要 Python 3.10+。默认配置使用：

- 编码器/重排器/校验器：`xlm-roberta-base`（可替换为 LaBSE、multilingual-e5 或本地模型路径）；
- 生成器：`Qwen/Qwen2.5-7B-Instruct`（可按显存改为本地路径或更小的指令模型）。

> 显存提示：同一张卡同时放 7B 生成器和 3 个编码器可能吃紧。可把 `configs/default.json` 的 `generator_device` 改为 `"cuda:1"` 或 `"cpu"`，或把 `generator_model` 换为更小的模型；训练阶段建议只加载被训练的那个模块（训练脚本本身只加载对应模块）。

## 数据格式

所有数据文件为 UTF-8 JSONL（每行一个 JSON）。当前原型使用 `data/` 作为数据目录，可自行放入真实低资源数据。

### 1. 知识库 `data/kb.jsonl`

```json
{"id": "d1", "text": "……一段低资源语言或汉语参考文档……", "lang": "bo"}
{"id": "d2", "text": "……", "lang": "zh"}
```

### 2. 编码器/重排器训练数据（对比学习）

```json
{"query": "低资源语言问题……", "positive": "支撑该问题的文档……", "negatives": ["噪声文档1", "噪声文档2"], "translation": "问题的汉语翻译（可选）"}
```

- `negative` 应包含：随机负样本、BM25/稠密检索得到的难负样本，以及“语义相似但关键事实不同”的干扰文档；
- 若提供 `translation`，编码器训练脚本会自动加入平行句对对齐损失（`symmetric_contrastive_loss`）。

### 3. 校验器训练数据 `data/train_verifier.jsonl`

```json
{"claim": "某作物适宜播种期为3月下旬", "evidence": "农技资料：该作物适宜3月下旬播种……", "label": 1}
{"claim": "某作物适宜播种期为5月上旬", "evidence": "农技资料：该作物适宜3月下旬播种……", "label": 0}
```

`label=1` 表示证据支持该 claim，`0` 表示不支持/矛盾。

### 4. 测试集 `data/test.jsonl`

```json
{"question": "低资源语言问题……", "gold_doc_ids": ["d1"], "reference_answer": "……", "hallucination_label": 0}
```

`gold_doc_ids`（用于 Recall@5/MRR@10）、`reference_answer`（用于 EM/token-F1）、`hallucination_label`（用于 flag 的 precision/recall）均为可选字段。

## 训练

先准备数据，再分别训练三个模块（分阶段训练与报告 4.4 节一致）：

```bash
# 1) 双语对比编码器
python scripts/train_encoder.py \
  --config configs/default.json \
  --train data/train_encoder.jsonl \
  --output checkpoints/encoder.pt \
  --epochs 3 --batch-size 16 --num-negatives 4

# 2) 对比式重排器
python scripts/train_reranker.py \
  --config configs/default.json \
  --train data/train_reranker.jsonl \
  --output checkpoints/reranker.pt \
  --epochs 3 --batch-size 16 --num-negatives 4

# 3) 事实一致性校验器
python scripts/train_verifier.py \
  --config configs/default.json \
  --train data/train_verifier.jsonl \
  --output checkpoints/verifier.pt \
  --epochs 3 --batch-size 16
```

说明：

- 训练脚本默认单卡/CPU，未实现分布式训练、混合精度调度和梯度累积；
- 训练数据需要按上面的 JSONL 格式准备；报告第 5 章仿真数据没有随代码提供；
- 训练全量 7B 生成器不在这些脚本中（生成器作为推理组件）；若需微调生成器，可在本项目结构外接入 LoRA/全参数微调。

## 推理

```bash
python scripts/run_pipeline.py \
  --config configs/default.json \
  --kb data/kb.jsonl \
  --question "低资源语言问题……" \
  --encoder-checkpoint checkpoints/encoder.pt \
  --reranker-checkpoint checkpoints/reranker.pt \
  --verifier-checkpoint checkpoints/verifier.pt
```

输出为 JSON，包含：

- `answer`：最终答案（未通过校验时返回保守拒答）；
- `evidence`：重排后保留的证据（含重排分数）；
- `claims`：拆分后的 claims、支持度、最佳证据 id；
- `consistency`：答案级一致性分数；
- `hallucination_detected`：是否触发幻觉提示/拒答；
- `attempts`：触发修正重生成的次数。

流程严格对应报告算法 1：

1. 编码问题 → 稠密检索 top-K（`config.top_k`，默认 50）；
2. 对比式重排 → 过滤低于 `rerank_threshold`，保留前 `top_m`（默认 5）篇；
3. LLM 根据证据生成草稿；
4. 拆分 claims，计算 `support = max_{evidence} entailment_prob`，并用 `lambda*min + (1-lambda)*mean` 得到一致性分数；
5. 低于 `consistency_threshold` 时把校验报告反馈给生成器，最多修正 `max_corrections`（默认 2）次；
6. 仍不通过则返回“证据不足，无法确认”。

## 网页演示系统（前端 / 后端）

项目同时提供一个可运行的浏览器演示系统，用于展示“检索→重排→生成→校验→修正/拒答”的完整交互流程：

```bash
python web/server.py
# 浏览器打开 http://127.0.0.1:7860
```

- 前端：`web/static/index.html`（原生 HTML/CSS/JS），输入问题或点击样例问题，展示答案、证据、claims 支持度、一致性分数与风险标记；
- 后端：`web/server.py`（Python 标准库 `ThreadingHTTPServer`），提供 `/api/answer`（POST）与 `/api/status`（GET）；
- 演示模式：`web/demo_engine.py` 使用 7 篇内置示例知识库和字符 n-gram 检索/校验，无需 GPU、无需安装依赖即可运行；页面与返回结果中明确标注“演示模式”；
- 完整模式：算法后端为 `csc_rag/` 下的 PyTorch 模块，加载训练后的编码器、重排器、校验器和本地 LLM 权重；两种模式保持同一套 HTTP API 与前端交互。

一分钟演示可按 `web/DEMO_SCRIPT.md` 进行：先展示内置知识库问题（验证通过），再展示知识库外问题（拒答），最后说明完整模式需要训练权重。

> 演示模式用轻量 n-gram 提取式回答代替完整大模型生成，目的是在无 GPU 环境展示系统流程，不能用于报告中的性能数值。

## 评测

```bash
python scripts/evaluate.py \
  --config configs/default.json \
  --kb data/kb.jsonl \
  --test data/test.jsonl \
  --encoder-checkpoint checkpoints/encoder.pt \
  --reranker-checkpoint checkpoints/reranker.pt \
  --verifier-checkpoint checkpoints/verifier.pt \
  --output outputs/predictions.jsonl
```

脚本会输出：

- `recall_at_5`：金标文档出现在最终保留证据（top_m=5）中的题目比例；
- `mrr_at_10`：按最终保留证据顺序计算的 MRR；
- `exact_match`、`token_f1`：与 `reference_answer` 的比较（真实中文/低资源语言建议加入人工或 LLM-as-judge 复核）；
- `flagged_rate`：系统判定“含幻觉/拒答”的题目比例；
- 若测试集给了 `hallucination_label`，还输出 `flag_precision` / `flag_recall`。

注意：`hallucination_detected` 是“校验器判定的风险标记”，不等同于真实幻觉标签；要评估真实幻觉率，需要人工事实核查或高质量 NLI/评测集，报告附录 A 已说明该限制。

## 关键实现细节

1. **共享双语编码**：`BilingualContrastiveEncoder` 用同一个 Transformer backbone 和投影头编码 query 与 passage，L2 归一化后用余弦相似度检索；`info_nce_loss` 内包含正样本与多个难负样本。
2. **平行句对齐**：若训练记录带 `translation`，编码器脚本额外计算 query 与翻译的对称对比损失。
3. **重排器**：跨编码器对 `(query, passage)` 联合编码后输出标量；`listwise_contrastive_loss` 遍历正样本和多个负样本的 softmax 排序损失。
4. **校验器**：二分类跨语言 NLI/蕴含模型；`split_claims()` 是轻量句子拆分器，真实部署可按报告附录 B 替换为 LLM 抽取原子 claim。
5. **拒答策略**：`CSCRAGPipeline.answer()` 在无证据通过阈值或修正后仍不通过时返回“证据不足，无法确认”，避免硬生成。

## 当前限制（请务必阅读）

- 本机未安装 `torch`、`transformers`，也没有 GPU 和真实低资源数据/LLM 权重，**代码只做了语法级检查，尚未实际训练或运行**；
- 报告第 5 章的仿真数值不能由本原型直接复现；它们是报告中的受控仿真结果，真实数字需在真实数据上重新训练与评测；
- `split_claims()` 仅为原型轻量实现，可能拆错 claim；真实系统应接入更强的事实抽取/校验器；
- `configs/default.json` 中的 `rerank_threshold`、`consistency_threshold` 只是起始配置：重排器输出 logits 未经校准，须在验证集上按语言/领域调整；
- 当前训练数据需要自行提供难负样本（JSONL 的 `negatives` 字段），未内置在线难负样本挖掘；可用现有编码器/BM25 召回 top-N 后除正样本外采样；
- 当前检索器为内存矩阵余弦检索，适合小/中知识库；更大规模可替换为 FAISS/Milvus 等；
- 未实现生成器的微调、多卡并行、量化推理和在线服务；这些是后续工程化方向。

## 快速语法检查

在没有安装依赖的环境中，可以先对源码做语法检查：

```bash
python -m py_compile csc_rag/*.py scripts/*.py
```
