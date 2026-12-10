<div align="center">

# 🎯 Agentic-Search-RL

### *面向 `Search -> Visit -> Evidence -> Final` 多轮工具调用智能体的强化学习后训练框架*

**简体中文** | [English](README_EN.md)

[![Python 3.10+](https://img.shields.io/badge/Python-3.10%2B-3776AB?style=flat-square&logo=python&logoColor=white)](https://www.python.org/)
[![PyTorch 2.2+](https://img.shields.io/badge/PyTorch-2.2%2B-EE4C2C?style=flat-square&logo=pytorch&logoColor=white)](https://pytorch.org/)
[![RL](https://img.shields.io/badge/Algorithm-GRPO%20%7C%20DAPO%20%7C%20LATA-orange?style=flat-square)](src/agentic_rl/algo/)
[![Tests](https://img.shields.io/badge/Tests-8%2F8%20Passed-2ea44f?style=flat-square)](tests/)
[![License: MIT](https://img.shields.io/badge/License-MIT-blue?style=flat-square)](LICENSE)

[快速开始](#-快速开始) · [架构与序列图](#-架构与训练流程) · [核心亮点](#-核心工程亮点) · [轨迹展示](#-多轮轨迹与曲线展示) · [消融成果](#-详细实验成果hotpotqa-子集qwen25-15b-instruct) · [目录结构](#-目录结构)

</div>

---

> **Agentic Search RL = SFT 格式冷启动 + 批量锁步多轮采样 + 5 维可验证奖励（PRM-Lite）+ DAPO / LATA 防塌缩优化**

| ⚡ **~5× 采样提速** | 🧠 **显存压至 3.8–9.3 GiB** | 📉 **零方差组下降 94%** |
| :---: | :---: | :---: |
| 修复 `use_cache` + 锁步左填充 `generate_batch`，单步 `~110s → ~20s` | 融合 `F.cross_entropy` + 128-token 分块熵 + `micro_bs=4`，告别 `>23.5 GiB` OOM | `DAPO + LATA + PRM-Lite` 抑制纯格式投机，`EM +52.6%` / `Pass@4 +38.5%` |

---

## 📖 项目背景与动机

> **“在多轮工具调用场景下，Vanilla GRPO 很容易学会不搜题直接交卷刷格式分。”**

将强化学习用于多跳搜索智能体（`Search -> Visit -> Evidence -> Final`）时，常遇到三大难题：

1. 🎭 **格式投机（Reward Hacking）** —— 跳过耗时检索工具，直接输出空泛 `<answer>` 骗取格式奖励，导致工具调用归零、KL 剧烈漂移。
2. 🧊 **组内零方差塌缩（Zero-Variance Collapse）** —— 同组 $G$ 条轨迹全对或全错时，GRPO 组内归一化优势退化为 0，有效梯度消失。
3. 💥 **长序列多轮显存爆炸** —— 大词表（如 `Qwen2.5` 151,665 词表）全矩阵 `log_softmax` 极易在单张 24GB 显卡上直接 OOM。

`Agentic-Search-RL` 从零实现了轻量化、可单卡复现的 **SFT → 异步批量多轮 Rollout → GRPO / DAPO + LATA** 完整后训练闭环，在单张 24GB 消费级显卡上跑通 HotpotQA 真实消融对比。

---

## 💡 架构与训练流程

### 六大核心模块

| 模块 | 职责 | 核心技术 |
|---|---|---|
| 🛠️ **多轮交互环境** (`env/`) | 驱动搜索与访问工具 | 截断安全结构标签解析（`<think>`/`<search>`/`<visit>`/`<evidence>`/`<answer>`）、纯 Python BM25 离线检索 + Serper 网页检索、`ContextVar + Semaphore` 并发隔离 |
| ⚡ **批量采样引擎** (`rollout/`) | 提升多轮 Rollout 吞吐 | 锁步左填充 `generate_batch` + 训练/推理 `KV-Cache` 自动切换，GPU 利用率 `7–10% → 41–99%` |
| 🏆 **5 维奖励与 PRM-Lite** (`rewards/`) | 抑制只刷格式分作弊 | 解耦 `Answer`（`0.5*EM + 0.5*Token-F1`）、`Format`、`Evidence Grounding`、重复惩罚、工具开销 + 过程递进奖励 `PRM-Lite` + `Overlong Shaping` |
| 🧮 **RL 算法引擎** (`algo/`) | 稳定策略优化 | **Render-Twice-Diff** Assistant-only Loss Mask、DAPO（非对称 **Clip-Higher** `[0.8, 1.28]`、**Dynamic Sampling**、**Token-Level Loss**）、**LATA**（$1/\sqrt{L_{\text{rel}}}$） |
| 💾 **训练与断点恢复** (`train/`) | 单卡与多卡分布式训练 | SFT / RL Trainer、`torchrun` DDP、完整保存并恢复 LoRA / Optimizer / Scheduler / 步数与随机种子 |
| 📊 **可复现评测** (`scripts/evaluate.py`) | 固定验证集量化评测 | 固定 100 题 × 4 次采样，统一统计 `EM`、`Token-F1`、`Format Rate`、`Pass@4` 与 `Avg Tool Calls` |

### 系统架构

```mermaid
flowchart LR
    Q["🎯 多跳问题"] --> R["⚡ 批量多轮采样 (Search / Visit)"]
    R --> E["🛠️ 多轮环境 (BM25 / Web + ContextVar)"]
    E --> R
    R --> T["📜 完整交互轨迹"]
    T --> V["🏆 5 维可验证奖励 + PRM-Lite"]
    V --> A["🧮 组内相对优势 (Dynamic Sampling + LATA)"]
    A --> M["🎭 Render-Twice-Diff Assistant Loss Mask"]
    M --> L["📐 Clip-Higher + Token-Level Loss + KL"]
    L --> U["💾 LoRA 策略更新 & DDP 断点保存"]
```

### 三阶段完整流水线

```mermaid
sequenceDiagram
    participant Data as HotpotQA + BM25 语料
    participant SFT as Stage 1: SFT 冷启动
    participant Rollout as Batched Turn Rollout
    participant Env as MultiTurnSearchEnv
    participant Reward as 5D Verifier + PRM-Lite
    participant RL as Stage 2: GRPO / DAPO + LATA

    Data->>SFT: 150 条多轮轨迹 (3 epochs)
    SFT->>RL: 格式与工具调用初始化
    loop 每个 RL Step (B × G 条轨迹)
        RL->>Rollout: 活跃 Prompt (use_cache=True, 左填充)
        Rollout->>Env: <search> / <visit> (ContextVar + Semaphore)
        Env-->>Rollout: [Search Results] / [Document Content]
        Rollout->>Reward: 完整轨迹 + <evidence>/<answer>
        Reward->>RL: 5D + PRM-Lite 评分 -> Dynamic Sampling + LATA
        RL->>RL: Render-Twice-Diff 掩码 + Clip-Higher + KL 更新
    end
```

---

## ✨ 核心工程亮点

### 1. Render-Twice-Diff 精准 Assistant Loss Mask
> 多轮工具返回文本绝不应污染策略梯度。

- 将整段对话分别按“含历史工具返回”与“仅监督 Assistant 轮次”两次渲染比对，精准屏蔽系统提示与工具 Observation（`loss_mask=0`），只对模型生成的思考、动作与答案 Token（`loss_mask=1`）计算策略梯度。

### 2. 针对 15 万大词表的极限显存优化（`>23.5 GiB OOM → 3.8–9.3 GiB`）
- 摒弃显存爆炸的全词表 `[B, T, 151665]` `log_softmax + probs * log_probs` 计算图，改用融合 `F.cross_entropy` 计算 `log_probs`。
- 引入 `128-token` 分块 `no_grad` 熵计算、`micro_bs = 4` 微批次梯度累积，并通过 PEFT `disable_adapter()` 零额外显存计算 Reference Log-probs。

### 3. Batched Turn Rollout + KV-Cache 自动切换（`~5×` 提速）
- 修复 `gradient_checkpointing_enable()` 在推理采样时遗留 `use_cache=False` 的性能陷阱，并配合锁步左填充批量生成（`generate_batch`），将单步耗时从 `~110s` 压至 **`~20s`**，400 步 GRPO 全程仅需 **76 分钟**。

---

## 🔍 多轮轨迹与曲线展示

### 1. 具体多轮轨迹与梯度掩码样例

<details>
<summary><b>点击展开完整 3 轮工具交互轨迹与 5 维奖励输出 JSON</b></summary>

**输入问题（Prompt）**
```text
Question: Which organization developed Qwen2.5?
```

**多轮交互轨迹（`Search -> Visit -> Evidence -> Final`）**
```text
[Turn 1 - Assistant | loss_mask=1]
<think>I should search for Qwen2.5.</think><search>Qwen2.5</search>

[Turn 1 - Tool Observation | loss_mask=0]
[Search Results]
- doc_id: wiki_qwen25 | title: Qwen2.5 | snippet: Qwen2.5 is a family of large language models developed by Alibaba Cloud...

[Turn 2 - Assistant | loss_mask=1]
<think>Let me visit wiki_qwen25 to verify.</think><visit>wiki_qwen25</visit>

[Turn 2 - Tool Observation | loss_mask=0]
[Document Content]
[wiki_qwen25] Qwen2.5
Qwen2.5 is a family of large language models developed by Alibaba Cloud, released in sizes ranging from 0.5B to 72B parameters.

[Turn 3 - Assistant | loss_mask=1]
<evidence>Qwen2.5 is a family of large language models developed by Alibaba Cloud</evidence><answer>Alibaba Cloud</answer>
```

**奖励计算与梯度掩码输出**
```json
{
  "em": 1.0,
  "token_f1": 1.0,
  "format_valid": true,
  "evidence_supported": true,
  "prm_lite_reward": 1.0,
  "total_reward": 1.75,
  "assistant_tokens_masked_in": 1,
  "tool_tokens_masked_out": 0
}
```

</details>

### 2. 训练动态曲线与评测对比图

![训练动态曲线](assets/training_curves.png)

![验证集评测对比](assets/eval_comparison.png)

---

## 📊 详细实验成果（HotpotQA 子集，`Qwen2.5-1.5B-Instruct`）

在单张 24GB 显存 GPU 上基于 HotpotQA（`400` 训练题 / `100` 固定验证题 / `4,924` 维基段落语料库 / `150` 条 SFT 轨迹）完成全流程实测：

### 1. 工程性能与显存优化实测
- **单元测试**：`pytest -v` 全部 **8/8 通过**（`2.13s`）。
- **显存峰值**：从 OOM（`>23.5 GiB`）降至 **`3.8 – 9.3 GiB`**。
- **采样吞吐**：单步耗时 `~110s → ~20s`（提速 **~5×**），GPU 利用率 `7–10% → 41–99%`。
- **Stage 1 SFT 收敛**：150 条多轮轨迹 × 3 Epoch（225 步，约 1 分钟），Loss 从 `0.8199` 稳定收敛至 `0.3904`（epoch 2 step 220）/ `0.4417`（step 225）。

### 2. 训练期诊断指标对比（最后 20 步均值）

| 训练方法 | 总步数 | `avg_reward` (all) | `avg_reward` (last20) | `avg_em` (last20) | `avg_f1` (last20) | `avg_kl` (last20) | `zero_variance_group_ratio` (last20) |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **Vanilla GRPO** | 400 | 0.2374 | 0.3022 | 0.0375 | 0.0668 | 0.8563 | **0.6500**（严重零方差退化） |
| **DAPO + LATA + PRM-Lite** | 200 | 0.2365 | 0.2924 | **0.0719** | **0.1332** | **0.0391** | **0.0375**（零方差下降 **94%**） |

### 3. 固定验证集评测结果（100 题 × 4 次采样 = 400 条轨迹 / 模型，`Pass@4`）

| 模型 / 方法 | `EM` | `Token-F1` | `Format Rate` | `Pass@4` | `Avg Tool Calls` | 行为与归因分析 |
| :--- | :---: | :---: | :---: | :---: | :---: | :--- |
| **Base (`Qwen2.5-1.5B-Instruct`)** | 0.0475 | 0.1189 | 0.0875 | 0.13 | 1.59 | 会调用检索工具，但结构化格式合规率低 |
| **Vanilla GRPO (`step 400`)** | 0.0450 | 0.1323 | **0.9825** | 0.13 | **0.01** | **格式投机（Reward Hacking）**：跳过工具调用直接输出 `<answer>` 刷格式分，导致 `EM` 未提升且 KL 漂移至 `0.8563` |
| **DAPO + LATA + PRM-Lite (`step 200`)** | **0.0725** | **0.1753** | 0.1550 | **0.18** | **0.94** | 成功保留工具调用行为，相比 Base：`EM` **+52.6%**、`Token-F1` **+47.4%**、`Pass@4` **+38.5%**；相比 GRPO：`EM` **+61.1%** |

---

## 🚀 快速开始

```bash
# 1. 克隆仓库并安装依赖
git clone https://github.com/weiyuansuisuipingan/agentic-search-rl.git
cd agentic-search-rl
pip install -r requirements.txt
pip install -e .

# 2. 离线单元测试与 CPU 干跑（无需 GPU）
pytest -v
python scripts/train_rl.py --config configs/rl_dapo_ablation.yaml --mock
python scripts/evaluate.py --config configs/rl_dapo_ablation.yaml --mock --k 4

# 3. HotpotQA 全流程训练与评测（单卡 24GB 或多卡 DDP）
python scripts/prepare_hotpotqa.py --out-dir data --train-size 400 --dev-size 100 --sft-size 150
python scripts/train_sft.py --config configs/sft_qwen.yaml

USE_HUB_KERNELS=0 PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True \
  python scripts/train_rl.py --config configs/rl_grpo_baseline.yaml

USE_HUB_KERNELS=0 PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True \
  python scripts/train_rl.py --config configs/rl_dapo_ablation.yaml

# 多卡 DDP 示例（4 卡）
torchrun --nproc_per_node=4 scripts/train_rl.py --config configs/rl_dapo_ablation.yaml

# 固定验证集 Pass@4 评测
python scripts/evaluate.py --config configs/rl_dapo_ablation.yaml --k 4 --adapter outputs/rl_dapo_hotpot/checkpoint-200/adapter
```

> **说明**：全量逐 Step 训练曲线日志（`results/grpo_metrics.jsonl`、`results/dapo_metrics.jsonl`）与评测汇总（`results/eval_summary.txt`）已完整收录在 [`results/`](results/) 目录；训练产出的 LoRA 权重保存在本地 `outputs/` 目录（已通过 `.gitignore` 忽略二进制大文件）。

---

## 📁 目录结构

```text
agentic-search-rl/
├── 📁 assets/                      # 训练动态曲线与验证集对比图
├── 📁 configs/
│   ├── sft_qwen.yaml               # Stage 1: SFT 冷启动配置
│   ├── rl_grpo_baseline.yaml       # Stage 2a: Vanilla GRPO 基线配置
│   ├── rl_dapo_ablation.yaml       # Stage 2b: DAPO + LATA + PRM-Lite 配置
│   └── rl_autodl_4090.yaml         # 单卡 24GB HotpotQA 调优配置
├── 📁 data/
│   ├── sample_corpus.jsonl         # 离线示例维基语料库
│   ├── sample_sft.jsonl            # 多轮 SFT 示例轨迹
│   └── sample_qa.jsonl             # 多跳问答示例集
├── 📁 docs/
│   ├── CLOUD_GUIDE.md              # 云端 GPU 环境搭建与排坑指南
│   └── EXPERIMENT_REPORT.md        # 详细消融实验与工程分析报告
├── 📁 results/
│   ├── grpo_metrics.jsonl          # GRPO 全量逐 Step 训练指标（400 步）
│   ├── dapo_metrics.jsonl          # DAPO+LATA 全量逐 Step 训练指标（200 步）
│   └── eval_summary.txt            # 固定验证集 Pass@4 评测汇总结果
├── 📁 scripts/
│   ├── prepare_hotpotqa.py         # HotpotQA 数据集与 SFT 轨迹构建脚本
│   ├── train_sft.py                # Stage 1 SFT 启动脚本
│   ├── train_rl.py                 # Stage 2 GRPO/DAPO 启动脚本（支持 --mock / --resume）
│   ├── evaluate.py                 # 固定验证集评测脚本（Pass@k / EM / F1 / Format / Evidence）
│   └── run_ablation.sh             # 一键全流程消融脚本
├── 📁 src/agentic_rl/
│   ├── config.py                   # 强类型配置与 YAML 加载器
│   ├── env/                        # 标签解析器、BM25/Serper 检索、多轮状态机
│   ├── rollout/                    # 批量多轮采样器与 Mock 策略
│   ├── rewards/                    # EM/F1/Pass@k、5 维可验证奖励、PRM-Lite
│   ├── algo/                       # GRPO/DAPO/LATA 与 Render-Twice-Diff Loss Mask
│   └── train/                      # SFT/RL 训练器与 DDP 完整断点恢复
└── 📁 tests/                       # Pytest 单元测试与集成测试
```

## 📄 开源协议

本项目基于 [MIT License](LICENSE) 开源。
