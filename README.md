# multihop-agentic-rag

[![CI](https://github.com/pdkddls/multihop-agentic-rag/actions/workflows/ci.yml/badge.svg)](https://github.com/pdkddls/multihop-agentic-rag/actions/workflows/ci.yml)
[![Python 3.11+](https://img.shields.io/badge/python-3.11%2B-blue.svg)](https://www.python.org/downloads/)
[![License: MIT](https://img.shields.io/badge/License-MIT-green.svg)](LICENSE)

基于 **MultiHop-RAG** 的本地混合检索与多智能体问答评测项目。底层检索固定为 SQLite FTS5 BM25 + `bge-small-en-v1.5` RRF + `bge-reranker-base` 精排，在相同检索栈、预算上限与原句偏移校验下对比三种编排方式：`single_agent`、`multi_agent` 和 `multi_agent_verifier`。

## 系统架构

```mermaid
flowchart TD
    Q["User Question"] --> B["single_agent"]
    Q --> P["Planner (1-4 atomic needs)"]

    subgraph KB ["Local Hybrid Retrieval (Shared)"]
        direction LR
        BM25["SQLite FTS5 BM25"] --> RRF["RRF (k=60)"]
        DENSE["bge-small-en-v1.5 Dense"] --> RRF
        RRF --> CE["bge-reranker-base"]
    end

    subgraph SA ["single_agent"]
        B --> B_LOOP["Serial search / read_window loop"]
        B_LOOP --> B_CHK["Verbatim offset check"]
        B_CHK --> B_OUT["Answer / Abstain"]
    end

    subgraph MA ["multi_agent"]
        P --> W1["Worker 1 (isolated context)"]
        P --> W2["Worker 2..k (isolated context)"]
        W1 --> REC["Fallback (refined_query) + CE-scored expand"]
        W2 --> REC
        REC --> GATE{"All-missing gate"}
        GATE -- "0 verified quotes" --> ABS["Abstain"]
        GATE -- ">=1 verified quote" --> PACK["Context packing (<=6 windows / 2400 tok)"]
        PACK --> WR["Writer (EvidenceRef temp-copy commit)"]
        WR --> C_OUT["Draft + EvidenceStore"]
    end

    subgraph MAV ["multi_agent_verifier"]
        C_OUT --> LEDGER["SQLite RunLedger (paired SHA-256)"]
        LEDGER --> VER["Verifier (same visible_windows)"]
        VER --> D_OUT["keep / abstain / replace"]
    end

    B_LOOP -.-> KB
    W1 -.-> KB
    W2 -.-> KB
    REC -.-> KB
```

三种架构共享同一套检索工具、硬预算限制（每次最多 4 次检索、16 个 chunk、1 次窗口扩展、16 条证据、7 次 LLM 调用、90s 超时）以及字符级原句校验（`body[start:end] == quote`）：

- `single_agent`：单循环串行调用 `search` / `read_window`，最后输出带原句引用的短答案或弃权。
- `multi_agent`：Planner 将问题拆成 1–4 个原子需求，并行派发独立上下文的 Worker 检索并提取原句；未命中时由 Worker 直接产出 `refined_query` 做 fallback，必要时按 Cross-Encoder 分数扩展单个窗口。若所有 Worker 均未提取到有效原句则直接弃权；否则在 6 窗口 / 2,400 token 预算内按父窗优先、未覆盖需求 Top-1 救援、剩余高分上下文的顺序打包交给 Writer。Writer 可引用已有 `E_id` 或直接从可见窗口原句晋升新证据（校验失败自动回滚）。
- `multi_agent_verifier`：从 SQLite 账本读回 `multi_agent` 已提交的同一份上游证据与草稿，重水合与 Writer 相同的可见窗口进行独立核验。采用 `keep / abstain / replace` 规则，不满足校验的改判提议自动回退到有效草稿。

检索层代码在 `src/multihop_rag/store.py`（建库采用临时文件原子替换并记录 SHA-256 校验和，`device: auto` 无 GPU 时自动切到 CPU）；编排与契约在 `src/multihop_rag/pipeline.py`、`contracts.py`、`agents.py`、`llm.py`；数据划分、SQLite 断点续跑账本和评测指标在 `src/multihop_eval/`。

## 快速开始

安装依赖：

```bash
pip install -e ".[dev]"
```

配置 DeepSeek API Key：

```bash
cp .env.example .env
# 在 .env 中填入 DEEPSEEK_API_KEY
```

从 Hugging Face (`yixuantt/MultiHopRAG`) 下载 `corpus.json` 和 `MultiHopRAG.json` 放到 `data/raw/`，然后按顺序运行：

```bash
export PYTHONPATH=src   # Windows PowerShell: $env:PYTHONPATH = "$PWD\src"

# 离线单测（不依赖 GPU 和外部 API）
pytest -v tests/test_core.py

# 构建本地混合检索索引
python -m multihop_rag build-kb

# 生成零重叠 dev (60 题) / test (200 题) 划分
python -m multihop_eval split

# 运行消融并出分
python -m multihop_eval run --split test --run-id exp_test --concurrency 3
python -m multihop_eval score --run-id exp_test
```

## 实验结果

使用 `deepseek-flash`（`temperature=0.0`，关闭 thinking）评测。完整指标 JSON 保存在 `results/dev_summary.json` 和 `results/test_summary.json`。

划分时对 `dev`（60 题）与留出 `test`（200 题）检查了 QID、归一化/反义问题组、归一化金标 URL 和归一化文章标题四个维度，确保零重叠（详见 `data/splits/split_manifest.json`）。Primary EM 口径下，`null_query` 仅弃权得分，可答题仅答对归一化精确匹配得分，运行错误一律计 0 分。

### 留出测试集（`n=200`）

运行至第 189 题左右因 API 预付余额用尽出现 `HTTP 402`（共波及 12 题：B 11 条、C 10 条、D 11 条，无其他报错）。下表主指标将 402 均计为 0 分，同时附上 188 题完整无 402 配对子集的结果；0 预算越界、0 配对哈希不一致、存储原句偏移一致率 100%。

| Mode | EM (n=200) | Clean EM (n=188) | Over-Abstain | Final Citation Full-Fact Recall | Prompt Tokens | Idle Cost |
|---|---:|---:|---:|---:|---:|---:|
| `single_agent` | 77.00% | 81.38% | 8.00% | 24.00% | 2.045M | ¥1.649 |
| `multi_agent` | 79.00% | 82.98% | 3.33% | 40.67% | 1.793M | ¥1.799 |
| `multi_agent_verifier` | 78.50% | 82.98% | 3.33% | 40.67% | 2.334M | ¥2.281 |

- 全量 200 题上 `multi_agent` 高出 `single_agent` +2.00pp（18 胜 14 负，配对 Bootstrap 95% CI `[-3.50pp, +7.00pp]`，区间跨 0），但最终引用完整事实召回高出 +16.67pp（61/150 vs 36/150），原句通过率 99.52% vs 95.15%，Prompt Token 减少 12.3%。
- 开发集（`n=60`）上三组 EM 分别为 78.33% / 86.67% / 86.67%（`multi_agent` +8.33pp，闲时花费 ¥0.444 低于 `single_agent` 的 ¥0.497）。
- `null_query`（`n=50`）：全空门控触发 46 次全部命中空问题（0 可答题误拦）；三组在 `q_0112` 上各有 1 例误答。

按题型和跳数拆解（`n=200`）：

| Slice | n | `single_agent` | `multi_agent` | Diff |
|---|---:|---:|---:|---:|
| `inference_query` | 50 | 72.00% | 84.00% | +12.00pp |
| `comparison_query` | 50 | 76.00% | 70.00% | -6.00pp |
| `temporal_query` | 50 | 68.00% | 68.00% | +0.00pp |
| `null_query` (hop=0) | 50 | 92.00% | 94.00% | +2.00pp |
| hop = 2 | 90 | 75.56% | 72.22% | -3.33pp |
| hop = 3 | 41 | 68.29% | 73.17% | +4.88pp |
| hop = 4 | 19 | 63.16% | 84.21% | +21.05pp |

**关于 Verifier 的消融结论**：在同模型（`deepseek-flash`）下，上游经过原句偏移校验和全空门控后显性错误已经很少，常驻 `multi_agent_verifier` 在正常跑批中没有带来额外 EM 提升（0 改判、0 逻辑退化），因此默认部署只开 `multi_agent` 更划算。在 10 对人工注入极性反转/实体替换错误的对照探针中，Verifier 检出 7/10、精确修回 6/10、干净草稿误伤 0/10，更适合异构强模型审弱模型或按需抽检。

## 目录结构

```text
config/default.yaml
data/splits/split_manifest.json
results/
  dev_summary.json
  test_summary.json
src/
  multihop_rag/   # config, contracts, llm, store, agents, pipeline
  multihop_eval/  # split, runs, metrics
tests/test_core.py
```

## License

MIT
