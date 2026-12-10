# Agentic-Search-RL

**English** | [简体中文](README_ZH.md)

**Multi-Turn Agentic Reinforcement Learning Framework for `Search -> Visit -> Evidence -> Final` Tool-Use Agents**

[![Python 3.10+](https://img.shields.io/badge/Python-3.10%2B-blue.svg)](https://www.python.org/)
[![PyTorch 2.2+](https://img.shields.io/badge/PyTorch-2.2%2B-ee4c2c.svg)](https://pytorch.org/)
[![License: MIT](https://img.shields.io/badge/License-MIT-green.svg)](LICENSE)

`Agentic-Search-RL` is a lightweight, reproducible post-training framework for multi-hop search agents. It implements a complete **SFT Warm-up → On-Policy Multi-Turn Rollout → GRPO / DAPO + LATA** pipeline with verifiable multi-dimensional rewards, assistant-only loss masking, memory-efficient policy optimization, and multi-GPU DDP checkpoint resumption.

---

## Key Features

- **Multi-Turn Tool Environment (`Search -> Visit -> Evidence -> Final`)**
  - Truncation-safe structured tag parser (`<think>`, `<search>`, `<visit>`, `<evidence>`, `<answer>`).
  - Offline pure-Python BM25 local corpus search + optional Serper web search backend.
  - Async concurrency isolation via `contextvars.ContextVar` and `asyncio.Semaphore`.
- **Batched Turn Rollout Engine**
  - Lock-step batched multi-turn generation (`generate_batch` with left-padding and KV-cache toggling), achieving **~5× rollout speedup** and **80–99% GPU utilization** on a single 24GB GPU.
- **Verifiable 5D Reward + PRM-Lite + Overlong Shaping**
  - Decoupled **Answer** (`0.5 * EM + 0.5 * Token-F1`), **Format**, **Evidence Grounding** (verifying `<evidence>` against visited documents), **Duplicate Query Penalty**, and **Tool Cost Penalty**.
  - **PRM-Lite** step-level process reward to discourage format-only reward hacking.
  - **Overlong Reward Shaping** near maximum response length.
- **GRPO / DAPO / LATA Optimization**
  - **Render-Twice-Diff** assistant-only loss masking so tool observations do not pollute policy gradients.
  - **DAPO** mechanisms: Asymmetric **Clip-Higher** (`[1 - 0.2, 1 + 0.28]`), **Dynamic Sampling** (filtering zero-variance groups), and **Token-Level Loss**.
  - **LATA** (Length-Aware Trajectory Advantage normalization via $1/\sqrt{L_{\text{rel}}}$).
  - Memory-efficient fused `F.cross_entropy` log-prob computation + micro-batched gradient accumulation + `disable_adapter()` reference log-probs.
- **Multi-GPU DDP & Full Checkpoint Resume**
  - Saves and restores LoRA weights, optimizer, LR scheduler, global step/epoch, and Python/NumPy/PyTorch/CUDA RNG states.

---

## Architecture

```mermaid
flowchart LR
    Q["Multi-Hop Question"] --> R["Batched Turn Rollout (Search / Visit)"]
    R --> E["Multi-Turn Env (BM25 / Web + ContextVar)"]
    E --> R
    R --> T["Complete Trajectory"]
    T --> V["5D Verifiable Reward + PRM-Lite"]
    V --> A["Group Advantage (DAPO Dynamic Sampling + LATA)"]
    A --> M["Render-Twice-Diff Assistant Loss Mask"]
    M --> L["Clip-Higher + Token-Level Loss + KL"]
    L --> U["LoRA Policy Update & DDP Checkpoint"]
```

---

## Visualization & End-to-End I/O Showcase

### 1. Full Training Pipeline (3-Stage Workflow)

```mermaid
sequenceDiagram
    participant Data as HotpotQA + BM25 Corpus
    participant SFT as Stage 1: SFT Warm-up
    participant Rollout as Batched Turn Rollout
    participant Env as MultiTurnSearchEnv
    participant Reward as 5D Verifier + PRM-Lite
    participant RL as Stage 2: GRPO / DAPO + LATA

    Data->>SFT: 150 multi-turn trajectories (3 epochs)
    SFT->>RL: Format-aligned policy initialization
    loop Each RL Step (B × G trajectories)
        RL->>Rollout: Active prompts (use_cache=True, left-pad)
        Rollout->>Env: <search> / <visit> (ContextVar + Semaphore)
        Env-->>Rollout: [Search Results] / [Document Content]
        Rollout->>Reward: Completed trajectories + <evidence>/<answer>
        Reward->>RL: 5D + PRM-Lite scores -> Dynamic Sampling + LATA
        RL->>RL: Render-Twice-Diff mask + Clip-Higher + KL update
    end
```

### 2. Concrete Multi-Turn Input / Output Trace

**Input (Prompt)**
```text
Question: Which organization developed Qwen2.5?
```

**Multi-Turn Agent Rollout (`Search -> Visit -> Evidence -> Final`)**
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

**Reward & Optimization Output**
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

### 3. Training Curves & Evaluation Charts

![Training Curves](assets/training_curves.png)

![Evaluation Comparison](assets/eval_comparison.png)

---

## Experimental Results & Engineering Achievements (HotpotQA Subset, `Qwen2.5-1.5B-Instruct`)

Evaluated on a fixed 100-question HotpotQA validation split (`Pass@4`, 400 rollouts/model, `1× 24GB GPU`, `4,924` indexed Wikipedia paragraphs):

### 1. Engineering & Systems Achievements
- **Unit & Integration Tests**: `8/8` passing (`pytest -v` in `2.13s`).
- **Peak VRAM Reduction (`>23.5 GiB OOM -> 3.8–9.3 GiB`)**: Replaced full-vocab `[B, T, 151665]` `log_softmax + probs * log_probs` autograd tensors with fused `F.cross_entropy`, 128-token chunked `no_grad` entropy, and `micro_bs = 4` gradient accumulation.
- **~5× Rollout Throughput Speedup**: Toggled `use_cache=True` during rollout (fixing `gradient_checkpointing_enable()` leaving `use_cache=False`) and added lock-step `generate_batch` left-padding, cutting step latency from `~110s` to `~20s` (400 GRPO steps in **76 min**) and raising GPU utilization from `7–10%` to **`41–99%`**.
- **Stage 1 SFT Convergence**: 150 multi-turn trajectories × 3 epochs (225 steps, ~1 min), converging smoothly from `0.8199` to `0.3904` (epoch 2 step 220) / `0.4417` (step 225).

### 2. Training Dynamics (Last 20 Steps)

| Method | Steps | `avg_reward` (all) | `avg_reward` (last20) | `avg_em` (last20) | `avg_f1` (last20) | `avg_kl` (last20) | `zero_variance_group_ratio` (last20) |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **Vanilla GRPO** | 400 | 0.2374 | 0.3022 | 0.0375 | 0.0668 | 0.8563 | 0.6500 |
| **DAPO + LATA + PRM-Lite** | 200 | 0.2365 | 0.2924 | **0.0719** | **0.1332** | **0.0391** | **0.0375** (-94%) |

### 3. Fixed Dev Set Evaluation (`Pass@4`)

| Model / Method | `EM` | `Token-F1` | `Format Rate` | `Pass@4` | `Avg Tool Calls` | Observation |
| :--- | :---: | :---: | :---: | :---: | :---: | :--- |
| **Base (`Qwen2.5-1.5B-Instruct`)** | 0.0475 | 0.1189 | 0.0875 | 0.13 | 1.59 | Uses tools but low format compliance |
| **Vanilla GRPO (`step 400`)** | 0.0450 | 0.1323 | **0.9825** | 0.13 | **0.01** | Collapses to format-only shortcut (skips search) |
| **DAPO + LATA + PRM-Lite (`step 200`)** | **0.0725** | **0.1753** | 0.1550 | **0.18** | **0.94** | Retains tool use; **+52.6% EM**, **+47.4% F1**, **+38.5% Pass@4** vs Base |

---

## Project Structure

```text
agentic-search-rl-github/
├── configs/
│   ├── sft_qwen.yaml               # Stage 1: SFT warm-up config
│   ├── rl_grpo_baseline.yaml       # Stage 2a: Vanilla GRPO baseline
│   ├── rl_dapo_ablation.yaml       # Stage 2b: DAPO + LATA + PRM-Lite
│   └── rl_autodl_4090.yaml         # 24GB single-GPU HotpotQA config
├── data/
│   ├── sample_corpus.jsonl         # Offline sample Wikipedia corpus
│   ├── sample_sft.jsonl            # Sample multi-turn SFT trajectories
│   └── sample_qa.jsonl             # Sample multi-hop QA pairs
├── docs/
│   ├── CLOUD_GUIDE.md              # Cloud GPU setup & troubleshooting guide
│   └── EXPERIMENT_REPORT.md        # Detailed ablation & engineering analysis
├── results/
│   ├── grpo_metrics.jsonl          # Per-step GRPO training metrics (400 steps)
│   ├── dapo_metrics.jsonl          # Per-step DAPO+LATA training metrics (200 steps)
│   └── eval_summary.txt            # Fixed dev-set Pass@4 evaluation summary
├── scripts/
│   ├── prepare_hotpotqa.py         # HotpotQA downloader & SFT/corpus builder
│   ├── train_sft.py                # Stage 1 SFT entry point
│   ├── train_rl.py                 # Stage 2 GRPO/DAPO entry point (--mock / --resume)
│   ├── evaluate.py                 # Pass@k, EM, Token-F1, Format & Evidence eval
│   └── run_ablation.sh             # End-to-end ablation pipeline
├── src/agentic_rl/
│   ├── config.py                   # Typed dataclasses & YAML loader
│   ├── env/                        # Parser, BM25/Serper tools, multi-turn env
│   ├── rollout/                    # Batched Turn Rollout & Mock policy
│   ├── rewards/                    # EM/F1/Pass@k, 5D reward, PRM-Lite
│   ├── algo/                       # GRPO/DAPO/LATA & Render-Twice-Diff mask
│   └── train/                      # SFT trainer, RL trainer, DDP checkpointing
└── tests/                          # Pytest unit & integration tests
```

---

## Quickstart

### 1. Installation
```bash
git clone https://github.com/weiyuansuisuipingan/agentic-search-rl.git
cd agentic-search-rl
pip install -r requirements.txt
pip install -e .
```

### 2. Run Unit Tests & Local CPU Dry-Run (No GPU Required)
```bash
pytest -v
python scripts/train_rl.py --config configs/rl_dapo_ablation.yaml --mock
python scripts/evaluate.py --config configs/rl_dapo_ablation.yaml --mock --k 4
```

### 3. Full HotpotQA Training & Ablation (1× 24GB GPU or Multi-GPU DDP)
```bash
# Prepare HotpotQA corpus, QA splits, and SFT trajectories
python scripts/prepare_hotpotqa.py --out-dir data --train-size 400 --dev-size 100 --sft-size 150

# Stage 1: SFT Warm-up
python scripts/train_sft.py --config configs/sft_qwen.yaml

# Stage 2: GRPO Baseline vs DAPO + LATA Ablation
USE_HUB_KERNELS=0 PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True \
  python scripts/train_rl.py --config configs/rl_grpo_baseline.yaml

USE_HUB_KERNELS=0 PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True \
  python scripts/train_rl.py --config configs/rl_dapo_ablation.yaml

# Multi-GPU DDP example (4 GPUs)
torchrun --nproc_per_node=4 scripts/train_rl.py --config configs/rl_dapo_ablation.yaml

# Stage 3: Evaluate on Fixed Dev Set (Pass@4)
python scripts/evaluate.py --config configs/rl_dapo_ablation.yaml --k 4 --adapter outputs/rl_dapo_hotpot/checkpoint-200/adapter
```

> **Note**: Full per-step training logs (`results/grpo_metrics.jsonl`, `results/dapo_metrics.jsonl`) and evaluation summaries (`results/eval_summary.txt`) are included in [`results/`](results/). Trained LoRA adapters (`sft_qwen`, `rl_grpo_baseline/checkpoint-400`, `rl_dapo_hotpot/checkpoint-200`) are stored under `outputs/` (ignored by `.gitignore` to keep the git repository lightweight).

---

## Documentation

- [Experiment Report & Ablation Analysis](docs/EXPERIMENT_REPORT.md)
- [Cloud GPU Setup & Troubleshooting Guide](docs/CLOUD_GUIDE.md)

## License

This project is released under the [MIT License](LICENSE).
