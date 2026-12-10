# Cloud GPU Setup & Troubleshooting Guide

This guide summarizes environment setup and common compatibility fixes for running `Agentic-Search-RL` on a Linux cloud GPU container (PyTorch 2.x + CUDA 12.x, 24GB+ VRAM).

---

## 1. Environment Installation

```bash
git clone https://github.com/weiyuansuisuipingan/agentic-search-rl.git
cd agentic-search-rl
pip install -r requirements.txt
pip install -e .
pip install datasets pytest
```

If you are in a region with throttled HuggingFace Hub access, you can download `Qwen/Qwen2.5-1.5B-Instruct` via ModelScope or a mirror:

```bash
export HF_ENDPOINT=https://hf-mirror.com
# Or download via ModelScope to ./models/Qwen2.5-1.5B-Instruct
pip install modelscope
python3 -c "from modelscope import snapshot_download; snapshot_download('Qwen/Qwen2.5-1.5B-Instruct', local_dir='models/Qwen2.5-1.5B-Instruct')"
```

---

## 2. Verify Unit Tests

```bash
pytest -v
```

Expected: `8 passed`.

---

## 3. Common Compatibility Fixes

1. **`datasets >= 5.x` HotpotQA dataset ID**: Use `"hotpotqa/hotpot_qa"` (already configured in `scripts/prepare_hotpotqa.py`).
2. **`transformers >= 5.x` remote Hub kernel fetch (`401 Unauthorized`)**: Set `USE_HUB_KERNELS=0` in your environment before launching training.
3. **`apply_chat_template` requires `jinja2 >= 3.1.6`**: Upgrade via `pip install -U jinja2`.
4. **`torchvision::nms does not exist` / `Brotli` errors** after upgrading PyTorch: Upgrade both via `pip install -U torchvision Brotli`.
5. **CUDA Memory Fragmentation**: Export `PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True` before running `train_rl.py`.

---

## 4. Recommended Run Commands

```bash
export USE_HUB_KERNELS=0
export TOKENIZERS_PARALLELISM=false
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True

bash scripts/run_ablation.sh
```
