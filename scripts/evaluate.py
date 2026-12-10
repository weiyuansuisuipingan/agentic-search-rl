"""Evaluation script: EM, Token-F1, Format Rate, Evidence Support Rate, Strict Success, Pass@k."""

from __future__ import annotations

import argparse
import asyncio
import json
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from agentic_rl.config import load_config
from agentic_rl.env.multi_turn_env import MultiTurnSearchEnv
from agentic_rl.env.search_tools import build_search_backend
from agentic_rl.rewards.metrics import pass_at_k
from agentic_rl.rewards.verifier import compute_trajectory_reward
from agentic_rl.rollout.collector import AsyncRolloutCollector, HFPolicyGenerator, MockSearchPolicy


def _load_qa(path: str | Path) -> list[dict[str, str]]:
    rows = []
    with Path(path).open("r", encoding="utf-8") as f:
        for line in f:
            if line.strip():
                rows.append(json.loads(line))
    return rows


def main() -> None:
    parser = argparse.ArgumentParser(description="Evaluate Agentic Search Policy")
    parser.add_argument("--config", type=str, default="configs/rl_dapo_ablation.yaml")
    parser.add_argument("--k", type=int, default=4, help="Rollouts per question for Pass@k")
    parser.add_argument("--mock", action="store_true", help="Use MockSearchPolicy")
    parser.add_argument("--adapter", type=str, default=None, help="Optional LoRA adapter path")
    parser.add_argument("--batch-size", type=int, default=4, help="Questions per batched rollout")
    args = parser.parse_args()

    cfg = load_config(args.config)
    dataset = _load_qa(cfg.train.eval_data_path)
    backend = build_search_backend(cfg.env.search_backend, cfg.env.corpus_path, cfg.env.max_concurrency)
    env = MultiTurnSearchEnv(
        backend=backend,
        max_turns=cfg.env.max_turns,
        top_k_search=cfg.env.top_k_search,
        max_doc_chars=cfg.env.max_doc_chars,
    )
    collector = AsyncRolloutCollector(env=env, group_size=args.k)

    if args.mock:
        policy = MockSearchPolicy(seed=cfg.train.seed)
    else:
        import torch  # type: ignore
        from transformers import AutoModelForCausalLM, AutoTokenizer  # type: ignore
        from peft import PeftModel  # type: ignore

        tokenizer = AutoTokenizer.from_pretrained(cfg.model.model_name_or_path, trust_remote_code=True)
        model = AutoModelForCausalLM.from_pretrained(
            cfg.model.model_name_or_path,
            torch_dtype=torch.bfloat16 if torch.cuda.is_available() else torch.float32,
            trust_remote_code=True,
        )
        if args.adapter:
            model = PeftModel.from_pretrained(model, args.adapter)
        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        model = model.to(device).eval()
        policy = HFPolicyGenerator(
            model=model,
            tokenizer=tokenizer,
            max_new_tokens=cfg.train.max_new_tokens_per_turn,
            temperature=cfg.train.temperature,
            top_p=cfg.train.top_p,
        )

    groups = []
    for start in range(0, len(dataset), args.batch_size):
        chunk = dataset[start : start + args.batch_size]
        groups.extend(asyncio.run(collector.collect_batch(chunk, policy)))
    total_trajs = 0
    em_sum = f1_sum = fmt_cnt = ev_cnt = strict_cnt = passk_sum = 0.0
    tool_calls_sum = 0

    for group in groups:
        correct_in_group = 0
        for traj in group:
            bd = compute_trajectory_reward(traj, cfg.reward)
            total_trajs += 1
            em_sum += bd.em
            f1_sum += bd.f1
            if bd.format_valid:
                fmt_cnt += 1
            if bd.evidence_supported:
                ev_cnt += 1
            if bd.format_valid and bd.evidence_supported and bd.em == 1.0:
                strict_cnt += 1
            if bd.em == 1.0:
                correct_in_group += 1
            tool_calls_sum += len(traj.search_queries) + len(traj.visited_docs)
        passk_sum += pass_at_k(len(group), correct_in_group, min(args.k, len(group)))

    report = {
        "num_questions": len(groups),
        "rollouts_per_question": args.k,
        "em": round(em_sum / max(1, total_trajs), 4),
        "token_f1": round(f1_sum / max(1, total_trajs), 4),
        "format_success_rate": round(fmt_cnt / max(1, total_trajs), 4),
        "evidence_support_rate": round(ev_cnt / max(1, total_trajs), 4),
        "strict_agent_success_rate": round(strict_cnt / max(1, total_trajs), 4),
        f"pass@{args.k}": round(passk_sum / max(1, len(groups)), 4),
        "avg_tool_calls": round(tool_calls_sum / max(1, total_trajs), 2),
    }
    print(json.dumps(report, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
