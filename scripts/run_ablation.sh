#!/usr/bin/env bash
set -euo pipefail

# Mirror-friendly environment variables
export HF_ENDPOINT="${HF_ENDPOINT:-https://hf-mirror.com}"
export TOKENIZERS_PARALLELISM=false
export USE_HUB_KERNELS=0
export PYTORCH_CUDA_ALLOC_CONF="${PYTORCH_CUDA_ALLOC_CONF:-expandable_segments:True}"

NPROC="${NPROC:-1}"

echo "=== [1/4] Preparing HotpotQA dataset ==="
python scripts/prepare_hotpotqa.py --out-dir data --train-size 400 --dev-size 100 --sft-size 150

echo "=== [2/4] Stage 1: SFT Warm-up ==="
python scripts/train_sft.py --config configs/sft_qwen.yaml

echo "=== [3/4] Stage 2a: Vanilla GRPO Baseline ==="
if [ "$NPROC" -gt 1 ]; then
  torchrun --nproc_per_node="$NPROC" scripts/train_rl.py --config configs/rl_grpo_baseline.yaml
else
  python scripts/train_rl.py --config configs/rl_grpo_baseline.yaml
fi

echo "=== [3/4] Stage 2b: DAPO + LATA + PRM-Lite Ablation ==="
if [ "$NPROC" -gt 1 ]; then
  torchrun --nproc_per_node="$NPROC" scripts/train_rl.py --config configs/rl_autodl_4090.yaml
else
  python scripts/train_rl.py --config configs/rl_autodl_4090.yaml
fi

echo "=== [4/4] Evaluating on Fixed Dev Set (Pass@4) ==="
python scripts/evaluate.py --config configs/rl_autodl_4090.yaml --k 4
