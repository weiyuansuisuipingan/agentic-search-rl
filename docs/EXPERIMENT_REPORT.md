# Experiment Report: GRPO vs DAPO + LATA on Multi-Hop Search

## 1. Experimental Setup

- **Backbone**: `Qwen/Qwen2.5-1.5B-Instruct` with LoRA (`r=16, alpha=32, dropout=0.05` on `q_proj, k_proj, v_proj, o_proj`)
- **Hardware**: Single 24GB GPU (`bf16`, gradient checkpointing enabled during backward, KV-cache enabled during rollout)
- **Dataset**: HotpotQA (distractor) subset — `400` train questions, `100` fixed dev questions, `4,924` indexed local Wikipedia paragraphs (BM25), and `150` SFT warm-up trajectories
- **Rollout**: `group_size = 4`, `max_turns = 6`, `max_new_tokens_per_turn = 256`, `temperature = 0.8`, `top_p = 0.95`

---

## 2. Stage 1: SFT Warm-Up

- **Config**: `configs/sft_qwen.yaml` (`epochs = 3`, `batch_size = 2`, `grad_accum = 4`, `lr = 2e-5`)
- **Loss Trajectory**: Converged smoothly from `0.8199` (epoch 1, step 105) to `0.3904` (epoch 2, step 220) / `0.4417` (step 225).

---

## 3. Stage 2: RL Ablation (Vanilla GRPO vs DAPO + LATA + PRM-Lite)

### Training Diagnostics (Last 20 Steps)

| Metric | Vanilla GRPO (400 steps) | DAPO + LATA + PRM-Lite (200 steps) |
| :--- | :---: | :---: |
| `avg_reward` (all steps) | 0.2374 | 0.2365 |
| `avg_reward` (last 20) | 0.3022 | 0.2924 |
| `avg_em` (last 20) | 0.0375 | **0.0719** |
| `avg_f1` (last 20) | 0.0668 | **0.1332** |
| `avg_kl` (last 20) | 0.8563 | **0.0391** |
| `zero_variance_group_ratio` (last 20) | 0.6500 | **0.0375** |

### Fixed Dev Set Evaluation (`100` Questions, `Pass@4`)

| Model | `EM` | `Token-F1` | `Format Rate` | `Pass@4` | `Avg Tool Calls` |
| :--- | :---: | :---: | :---: | :---: | :---: |
| **Base (`Qwen2.5-1.5B-Instruct`)** | 0.0475 | 0.1189 | 0.0875 | 0.13 | 1.59 |
| **Vanilla GRPO (`checkpoint-400`)** | 0.0450 | 0.1323 | **0.9825** | 0.13 | **0.01** |
| **DAPO + LATA + PRM-Lite (`checkpoint-200`)** | **0.0725** | **0.1753** | 0.1550 | **0.18** | **0.94** |

### Key Findings

1. **Vanilla GRPO Format-Only Reward Hacking**: Without `Dynamic Sampling` and `PRM-Lite`, Vanilla GRPO collapsed into a local optimum where it skipped tool calls (`avg_tool_calls = 0.01`) and output `<answer>...</answer>` directly (`98.25%` format rate), causing `zero_variance_group_ratio` to reach `0.65` and KL divergence to drift to `0.8563`.
2. **DAPO + LATA + PRM-Lite Stability**: Combining `Dynamic Sampling`, `Clip-Higher` (`0.28`), `Token-Level Loss`, `LATA`, and `PRM-Lite` reduced zero-variance groups by **94%** (`0.65 -> 0.0375`), kept KL bounded (`0.0391`), preserved tool-use behavior (`avg_tool_calls = 0.94`), and improved dev `EM` by **+52.6%** (`0.0475 -> 0.0725`) and `Pass@4` by **+38.5%** (`0.13 -> 0.18`).

---

## 4. Engineering Optimizations

1. **Memory-Efficient Log-Prob & Entropy**: Replaced full-vocab `[B, T, 151665]` `log_softmax + probs * log_probs` autograd tensors with fused `F.cross_entropy`, chunked `no_grad` entropy (128 tokens), and `micro_bs = 4` gradient accumulation, reducing peak training VRAM on a 24GB GPU from OOM (`>23.5 GiB`) to `~3.8–9.3 GiB`.
2. **Batched Turn Rollout + KV-Cache Toggling**: Fixed `gradient_checkpointing_enable()` leaving `use_cache=False` during rollout, and added lock-step `generate_batch` with left-padding, improving rollout throughput by **~5×** (`~110s/step -> ~20s/step`) and GPU utilization from `7–10%` to `41–99%`.
