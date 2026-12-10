# Agentic-Search-RL

[English](README.md) | **简体中文**

**面向 `Search -> Visit -> Evidence -> Final` 多轮工具调用智能体的强化学习训练框架**

[![Python 3.10+](https://img.shields.io/badge/Python-3.10%2B-blue.svg)](https://www.python.org/)
[![PyTorch 2.2+](https://img.shields.io/badge/PyTorch-2.2%2B-ee4c2c.svg)](https://pytorch.org/)
[![License: MIT](https://img.shields.io/badge/License-MIT-green.svg)](LICENSE)

`Agentic-Search-RL` 是一个轻量级、可复现的多跳检索智能体后训练框架，完整实现了 **SFT 冷启动 → 异步批量多轮 Rollout → GRPO / DAPO + LATA** 训练闭环，内置可验证多维奖励、Assistant-only Loss Mask、显存优化与多卡 DDP 断点恢复机制。

---

## 核心特性

- **多轮工具交互环境 (`Search -> Visit -> Evidence -> Final`)**
  - **截断安全解析器**：支持 `<think>`、`<search>`、`<visit>`、`<evidence>`、`<answer>` 结构化标签，生成被截断时安全降级不崩溃。
  - **离线与在线双后端**：内置纯 Python BM25 本地维基语料检索（零外部依赖即可离线运行），并支持接入 Serper 网页检索。
  - **并发状态隔离**：通过 `contextvars.ContextVar` 与 `asyncio.Semaphore` 隔离每条轨迹的工具调用状态并控制并发限流。
- **批量锁步多轮采样引擎 (Batched Turn Rollout)**
  - 支持同轮次左填充批量生成（`generate_batch`）与 Rollout/Train 阶段 `KV-Cache` 自动切换。
  - 在单张 24GB 消费级显卡上实现 **~5× 采样加速**，GPU 利用率从 `7–10%` 提升至 **`41–99%`**。
- **5 维可验证奖励 + PRM-Lite + Overlong Shaping**
  - 解耦 **Answer**（`0.5 * EM + 0.5 * Token-F1`）、**Format**（格式合规度）、**Evidence Grounding**（校验 `<evidence>` 引文是否真实存在于已访问文档中）、**重复检索惩罚**与**工具开销惩罚**。
  - 引入 **PRM-Lite** 过程奖励约束 `Search -> Visit -> Evidence` 递进链路，有效抑制只刷格式分的 Reward Hacking。
  - 支持 **Overlong Reward Shaping**，在接近最大生成长度时施加平滑惩罚。
- **GRPO / DAPO / LATA 算法引擎**
  - **Render-Twice-Diff Loss Mask**：仅对 Assistant 回复 token 计算策略梯度，屏蔽系统提示与工具返回内容。
  - **DAPO 改进机制**：非对称裁剪 **Clip-Higher**（`[1 - 0.2, 1 + 0.28]`）、**Dynamic Sampling**（自动过滤零方差组）、**Token-Level Loss**。
  - **LATA 长度归一化**：按轨迹相对长度 $1/\sqrt{L_{\text{rel}}}$ 缩放组内优势，抑制长轨迹梯度偏差。
  - **显存极致优化**：使用融合 `F.cross_entropy` 计算 `log_probs`、128-token 分块 `no_grad` 计算熵、`micro_bs = 4` 微批次梯度累积，并通过 PEFT `disable_adapter()` 零额外显存计算 Reference Log-probs。
- **多卡 DDP 与完整断点恢复**
  - 支持 `torchrun` 多卡 DDP 训练，Checkpoint 同步保存并恢复 LoRA 权重、Optimizer、LR Scheduler、训练步数与 Python/NumPy/PyTorch/CUDA 随机状态。

---

## 系统架构

```mermaid
flowchart LR
    Q["多跳问题"] --> R["批量多轮采样 (Search / Visit)"]
    R --> E["多轮环境 (BM25 / Web + ContextVar)"]
    E --> R
    R --> T["完整交互轨迹"]
    T --> V["5 维可验证奖励 + PRM-Lite"]
    V --> A["组内相对优势 (Dynamic Sampling + LATA)"]
    A --> M["Render-Twice-Diff Assistant Loss Mask"]
    M --> L["Clip-Higher + Token-Level Loss + KL"]
    L --> U["LoRA 策略更新 & DDP 断点保存"]
```

---

## 全流程可视化与输入输出展示

### 1. 三阶段训练全流程

```mermaid
sequenceDiagram
    participant Data as HotpotQA + BM25 语料库
    participant SFT as Stage 1: SFT 冷启动
    participant Rollout as 批量锁步采样引擎
    participant Env as 多轮搜索环境
    participant Reward as 5 维奖励 + PRM-Lite
    participant RL as Stage 2: GRPO / DAPO + LATA

    Data->>SFT: 150 条多轮轨迹（3 Epochs）
    SFT->>RL: 对齐工具调用格式的初始策略
    loop 每个 RL Step (B × G 条轨迹)
        RL->>Rollout: 活跃轨迹上下文（use_cache=True，左填充）
        Rollout->>Env: <search> / <visit>（ContextVar + Semaphore）
        Env-->>Rollout: [Search Results] / [Document Content]
        Rollout->>Reward: 完整轨迹 + <evidence>/<answer>
        Reward->>RL: 5 维 + PRM-Lite 评分 -> Dynamic Sampling + LATA
        RL->>RL: Render-Twice-Diff 掩码 + Clip-Higher + KL 更新
    end
```

### 2. 端到端多轮交互输入 / 输出示例

**输入（Question）**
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

### 3. 训练动态曲线与评测对比图

![训练动态曲线](assets/training_curves.png)

![验证集评测对比](assets/eval_comparison.png)

---

## 详细实验成果（HotpotQA 子集，`Qwen2.5-1.5B-Instruct`）

在单张 24GB 显存 GPU 上基于 HotpotQA（`400` 训练题 / `100` 固定验证题 / `4,924` 维基段落语料库 / `150` 条 SFT 轨迹）完成全流程实测：

### 1. 工程性能与显存优化成果
- **单元测试**：`pytest -v` 全部 **8/8 通过**（`2.13s`）。
- **显存峰值优化**：针对 `Qwen2.5` 151,665 大词表，使用融合 `F.cross_entropy` + 分块熵计算 + `micro_bs=4` 微批次累积，将 RL 训练峰值显存从 OOM（`>23.5 GiB`）降至 **`3.8 – 9.3 GiB`**。
- **吞吐量提速 ~5×**：修复 `gradient_checkpointing_enable()` 遗留的 `use_cache=False` 问题并引入 `Batched Turn Rollout`，单步耗时从 `~110s` 降至 **`~20s`**（400 步 GRPO 全程仅耗时 **76 分钟**），GPU 利用率由 `7–10%` 跃升至 **`41–99%`**。
- **Stage 1 SFT 收敛**：150 条多轮轨迹训练 3 个 Epoch（225 步，耗时 ~1 分钟），Loss 从 `0.8199` 稳定收敛至 `0.3904`（epoch 2 step 220）/ `0.4417`（step 225）。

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

## 目录结构

```text
agentic-search-rl-github/
├── configs/
│   ├── sft_qwen.yaml               # Stage 1: SFT 冷启动配置
│   ├── rl_grpo_baseline.yaml       # Stage 2a: Vanilla GRPO 基线配置
│   ├── rl_dapo_ablation.yaml       # Stage 2b: DAPO + LATA + PRM-Lite 配置
│   └── rl_autodl_4090.yaml         # 单卡 24GB HotpotQA 调优配置
├── data/
│   ├── sample_corpus.jsonl         # 离线示例维基语料库
│   ├── sample_sft.jsonl            # 多轮 SFT 示例轨迹
│   └── sample_qa.jsonl             # 多跳问答示例集
├── docs/
│   ├── CLOUD_GUIDE.md              # 云端 GPU 环境搭建与排坑指南
│   └── EXPERIMENT_REPORT.md        # 详细消融实验与工程分析报告
├── results/
│   ├── grpo_metrics.jsonl          # GRPO 全量逐 Step 训练指标（400 步）
│   ├── dapo_metrics.jsonl          # DAPO+LATA 全量逐 Step 训练指标（200 步）
│   └── eval_summary.txt            # 固定验证集 Pass@4 评测汇总结果
├── scripts/
│   ├── prepare_hotpotqa.py         # HotpotQA 数据集与 SFT 轨迹构建脚本
│   ├── train_sft.py                # Stage 1 SFT 启动脚本
│   ├── train_rl.py                 # Stage 2 GRPO/DAPO 启动脚本（支持 --mock / --resume）
│   ├── evaluate.py                 # 固定验证集评测脚本（Pass@k / EM / F1 / Format / Evidence）
│   └── run_ablation.sh             # 一键全流程消融脚本
├── src/agentic_rl/
│   ├── config.py                   # 强类型配置与 YAML 加载器
│   ├── env/                        # 标签解析器、BM25/Serper 检索、多轮状态机
│   ├── rollout/                    # 批量多轮采样器与 Mock 策略
│   ├── rewards/                    # EM/F1/Pass@k、5 维可验证奖励、PRM-Lite
│   ├── algo/                       # GRPO/DAPO/LATA 与 Render-Twice-Diff Loss Mask
│   └── train/                      # SFT/RL 训练器与 DDP 完整断点恢复
└── tests/                          # Pytest 单元测试与集成测试
```

---

## 快速开始

### 1. 安装依赖
```bash
git clone https://github.com/weiyuansuisuipingan/agentic-search-rl.git
cd agentic-search-rl
pip install -r requirements.txt
pip install -e .
```

### 2. 运行单元测试与本地无卡干跑（无需 GPU）
```bash
pytest -v
python scripts/train_rl.py --config configs/rl_dapo_ablation.yaml --mock
python scripts/evaluate.py --config configs/rl_dapo_ablation.yaml --mock --k 4
```

### 3. HotpotQA 全流程训练与评测（单卡 24GB 或多卡 DDP）
```bash
# 准备 HotpotQA 语料库、训练/验证集与 SFT 数据
python scripts/prepare_hotpotqa.py --out-dir data --train-size 400 --dev-size 100 --sft-size 150

# Stage 1: SFT 冷启动
python scripts/train_sft.py --config configs/sft_qwen.yaml

# Stage 2: GRPO 基线 vs DAPO + LATA 消融
USE_HUB_KERNELS=0 PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True \
  python scripts/train_rl.py --config configs/rl_grpo_baseline.yaml

USE_HUB_KERNELS=0 PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True \
  python scripts/train_rl.py --config configs/rl_dapo_ablation.yaml

# 多卡 DDP 示例（4 卡）
torchrun --nproc_per_node=4 scripts/train_rl.py --config configs/rl_dapo_ablation.yaml

# Stage 3: 固定验证集 Pass@4 评测
python scripts/evaluate.py --config configs/rl_dapo_ablation.yaml --k 4 --adapter outputs/rl_dapo_hotpot/checkpoint-200/adapter
```

> **说明**：全量逐 Step 训练曲线日志（`results/grpo_metrics.jsonl`、`results/dapo_metrics.jsonl`）与评测汇总（`results/eval_summary.txt`）已完整收录在 [`results/`](results/) 目录；训练产出的 LoRA 权重（`sft_qwen`、`rl_grpo_baseline/checkpoint-400`、`rl_dapo_hotpot/checkpoint-200`）保存在本地 `outputs/` 目录（已通过 `.gitignore` 忽略二进制大文件，保持 Git 仓库轻量）。

---

## 文档与报告

- [详细实验报告与消融分析](docs/EXPERIMENT_REPORT.md)
- [云端 GPU 配置与排坑指南](docs/CLOUD_GUIDE.md)

## 开源协议

本项目基于 [MIT License](LICENSE) 开源。
