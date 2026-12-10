"""CLI entry point for Stage 1 SFT warm-up."""

from __future__ import annotations

import argparse
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from agentic_rl.config import load_config
from agentic_rl.train.sft_trainer import run_sft


def main() -> None:
    parser = argparse.ArgumentParser(description="Stage 1 SFT Warm-up for Search Agent")
    parser.add_argument("--config", type=str, default="configs/sft_qwen.yaml")
    args = parser.parse_args()
    cfg = load_config(args.config)
    run_sft(cfg)


if __name__ == "__main__":
    main()
