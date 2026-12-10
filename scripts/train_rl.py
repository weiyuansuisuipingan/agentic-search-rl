"""CLI entry point for Stage 2 Agentic GRPO / DAPO RL training."""

from __future__ import annotations

import argparse
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from agentic_rl.config import load_config
from agentic_rl.train.rl_trainer import run_rl


def main() -> None:
    parser = argparse.ArgumentParser(description="Stage 2 Agentic GRPO/DAPO RL Trainer")
    parser.add_argument("--config", type=str, default="configs/rl_dapo_ablation.yaml")
    parser.add_argument("--mock", action="store_true", help="Run CPU/mock dry-run without loading HF model")
    parser.add_argument("--resume", type=str, default=None, help="Checkpoint directory to resume from")
    args = parser.parse_args()

    cfg = load_config(args.config)
    if args.mock:
        cfg.train.use_mock_model = True
    if args.resume:
        cfg.train.resume_from_checkpoint = args.resume
    run_rl(cfg)


if __name__ == "__main__":
    main()
