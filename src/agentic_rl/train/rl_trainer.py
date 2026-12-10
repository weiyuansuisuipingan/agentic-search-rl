"""Stage 2: Multi-GPU DDP Agentic GRPO / DAPO trainer with diagnostics."""

from __future__ import annotations

import asyncio
import json
import os
from pathlib import Path
import random
from typing import Any

from agentic_rl.algo.grpo_dapo import (
    compute_grpo_dapo_loss,
    compute_group_advantages,
    filter_dynamic_sampling,
)
from agentic_rl.algo.loss_mask import build_multiturn_loss_mask
from agentic_rl.config import ProjectConfig
from agentic_rl.env.multi_turn_env import MultiTurnSearchEnv, Trajectory
from agentic_rl.env.search_tools import build_search_backend
from agentic_rl.rewards.verifier import RewardBreakdown, compute_trajectory_reward
from agentic_rl.rollout.collector import AsyncRolloutCollector, HFPolicyGenerator, MockSearchPolicy
from agentic_rl.train.checkpoint import load_training_checkpoint, save_training_checkpoint


def _load_qa_dataset(path: str | Path) -> list[dict[str, str]]:
    items: list[dict[str, str]] = []
    with Path(path).open("r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if line:
                items.append(json.loads(line))
    return items


def _gather_token_logprobs_and_entropy(
    model: Any,
    input_ids: "torch.Tensor",
    attention_mask: "torch.Tensor",
    compute_entropy_grad: bool = False,
) -> tuple["torch.Tensor", "torch.Tensor"]:
    import torch  # type: ignore
    import torch.nn.functional as F  # type: ignore

    outputs = model(input_ids=input_ids, attention_mask=attention_mask)
    logits = outputs.logits[:, :-1, :]
    labels = input_ids[:, 1:]
    bsz, seq_len, vocab = logits.shape

    # Fused cross-entropy avoids materializing full [B, T, V] log_softmax + probs tensors
    token_lp = -F.cross_entropy(
        logits.reshape(-1, vocab), labels.reshape(-1), reduction="none"
    ).reshape(bsz, seq_len)

    if compute_entropy_grad:
        log_probs = F.log_softmax(logits, dim=-1)
        entropy = -(torch.exp(log_probs) * log_probs).sum(dim=-1)
    else:
        ent_chunks = []
        with torch.no_grad():
            for start in range(0, seq_len, 128):
                chunk = logits[:, start : start + 128, :]
                lp_c = F.log_softmax(chunk, dim=-1)
                ent_chunks.append(-(torch.exp(lp_c) * lp_c).sum(dim=-1))
        entropy = torch.cat(ent_chunks, dim=1) if ent_chunks else torch.zeros_like(token_lp)
    return token_lp, entropy


def _run_mock_dry_run(cfg: ProjectConfig, dataset: list[dict[str, str]]) -> None:
    """CPU/Mock dry-run verifying rollout -> 5D reward -> GRPO/DAPO advantage & dynamic sampling."""
    backend = build_search_backend(
        cfg.env.search_backend, cfg.env.corpus_path, max_concurrency=cfg.env.max_concurrency
    )
    env = MultiTurnSearchEnv(
        backend=backend,
        max_turns=cfg.env.max_turns,
        top_k_search=cfg.env.top_k_search,
        max_doc_chars=cfg.env.max_doc_chars,
    )
    collector = AsyncRolloutCollector(env=env, group_size=cfg.algo.group_size)
    policy = MockSearchPolicy(seed=cfg.train.seed)

    out_dir = Path(cfg.train.output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    log_file = out_dir / "train_metrics.jsonl"

    groups = asyncio.run(collector.collect_batch(dataset[: cfg.train.batch_size], policy))
    scored_groups: list[tuple[list[float], list[tuple[Trajectory, RewardBreakdown]]]] = []
    zero_var_count = 0

    for group in groups:
        breakdowns = [compute_trajectory_reward(t, cfg.reward) for t in group]
        rewards = [b.total for b in breakdowns]
        adv_res = compute_group_advantages(rewards, lata_length_norm=cfg.algo.lata_length_norm)
        if adv_res.is_zero_variance:
            zero_var_count += 1
        scored_groups.append((rewards, list(zip(group, breakdowns))))

    if cfg.algo.dynamic_sampling:
        kept, eff_ratio = filter_dynamic_sampling(scored_groups)
    else:
        kept, eff_ratio = scored_groups, 1.0

    all_bd = [b for _, pairs in scored_groups for _, b in pairs]
    metrics = {
        "mode": "mock_dry_run",
        "algorithm": cfg.algo.algorithm,
        "num_groups": len(scored_groups),
        "kept_groups": len(kept),
        "effective_group_ratio": round(eff_ratio, 4),
        "zero_variance_group_ratio": round(zero_var_count / max(1, len(scored_groups)), 4),
        "mean_reward": round(sum(b.total for b in all_bd) / max(1, len(all_bd)), 4),
        "mean_em": round(sum(b.em for b in all_bd) / max(1, len(all_bd)), 4),
        "mean_f1": round(sum(b.f1 for b in all_bd) / max(1, len(all_bd)), 4),
        "format_rate": round(sum(1 for b in all_bd if b.format_valid) / max(1, len(all_bd)), 4),
        "evidence_rate": round(sum(1 for b in all_bd if b.evidence_supported) / max(1, len(all_bd)), 4),
    }
    with log_file.open("a", encoding="utf-8") as f:
        f.write(json.dumps(metrics, ensure_ascii=False) + "\n")
    print("[RL Dry-Run]", json.dumps(metrics, ensure_ascii=False))


def run_rl(cfg: ProjectConfig) -> None:
    """Run Agentic GRPO/DAPO RL training (supports DDP + LoRA + Resume + Mock dry-run)."""
    dataset = _load_qa_dataset(cfg.train.data_path)
    if cfg.train.use_mock_model:
        _run_mock_dry_run(cfg, dataset)
        return

    import numpy as np  # type: ignore
    import torch  # type: ignore
    from torch.nn.parallel import DistributedDataParallel as DDP  # type: ignore
    from transformers import AutoModelForCausalLM, AutoTokenizer, get_cosine_schedule_with_warmup  # type: ignore
    from peft import LoraConfig, get_peft_model  # type: ignore

    local_rank = int(os.environ.get("LOCAL_RANK", 0))
    world_size = int(os.environ.get("WORLD_SIZE", 1))
    is_dist = world_size > 1
    if is_dist and not torch.distributed.is_initialized():
        backend = "nccl" if torch.cuda.is_available() else "gloo"
        torch.distributed.init_process_group(backend=backend)

    device = torch.device(f"cuda:{local_rank}" if torch.cuda.is_available() else "cpu")
    if torch.cuda.is_available():
        torch.cuda.set_device(device)

    random.seed(cfg.train.seed + local_rank)
    np.random.seed(cfg.train.seed + local_rank)
    torch.manual_seed(cfg.train.seed + local_rank)

    tokenizer = AutoTokenizer.from_pretrained(cfg.model.model_name_or_path, trust_remote_code=True)
    if tokenizer.pad_token_id is None:
        tokenizer.pad_token = tokenizer.eos_token

    dtype = torch.bfloat16 if (cfg.model.bf16 and torch.cuda.is_available()) else torch.float32
    model = AutoModelForCausalLM.from_pretrained(
        cfg.model.model_name_or_path, torch_dtype=dtype, trust_remote_code=True
    ).to(device)
    if cfg.model.gradient_checkpointing:
        model.gradient_checkpointing_enable()

    if cfg.model.use_lora:
        lora_cfg = LoraConfig(
            r=cfg.model.lora_r,
            lora_alpha=cfg.model.lora_alpha,
            lora_dropout=cfg.model.lora_dropout,
            target_modules=cfg.model.lora_target_modules,
            task_type="CAUSAL_LM",
        )
        model = get_peft_model(model, lora_cfg)

    if is_dist:
        model = DDP(model, device_ids=[local_rank] if torch.cuda.is_available() else None)

    optimizer = torch.optim.AdamW(
        [p for p in model.parameters() if p.requires_grad],
        lr=cfg.train.learning_rate,
        weight_decay=cfg.train.weight_decay,
    )
    total_steps = max(1, (len(dataset) // max(1, cfg.train.batch_size * world_size)) * cfg.train.epochs)
    scheduler = get_cosine_schedule_with_warmup(
        optimizer,
        num_warmup_steps=int(total_steps * cfg.train.warmup_ratio),
        num_training_steps=total_steps,
    )

    start_step, start_epoch = 0, 0
    if cfg.train.resume_from_checkpoint:
        start_step, start_epoch = load_training_checkpoint(
            cfg.train.resume_from_checkpoint, model, optimizer, scheduler
        )

    backend = build_search_backend(
        cfg.env.search_backend, cfg.env.corpus_path, max_concurrency=cfg.env.max_concurrency
    )
    env = MultiTurnSearchEnv(
        backend=backend,
        max_turns=cfg.env.max_turns,
        top_k_search=cfg.env.top_k_search,
        max_doc_chars=cfg.env.max_doc_chars,
    )
    collector = AsyncRolloutCollector(env=env, group_size=cfg.algo.group_size)

    out_dir = Path(cfg.train.output_dir)
    if local_rank == 0:
        out_dir.mkdir(parents=True, exist_ok=True)
    log_file = out_dir / "train_metrics.jsonl"

    global_step = start_step
    for epoch in range(start_epoch, cfg.train.epochs):
        shard = dataset[local_rank::world_size]
        for i in range(0, len(shard), cfg.train.batch_size):
            batch = shard[i : i + cfg.train.batch_size]
            unwrapped = model.module if hasattr(model, "module") else model
            unwrapped.eval()
            if hasattr(unwrapped, "config"):
                unwrapped.config.use_cache = True
            policy_gen = HFPolicyGenerator(
                model=unwrapped,
                tokenizer=tokenizer,
                max_new_tokens=cfg.train.max_new_tokens_per_turn,
                temperature=cfg.train.temperature,
                top_p=cfg.train.top_p,
            )
            groups = asyncio.run(collector.collect_batch(batch, policy_gen))

            scored_groups = []
            zero_var_count = 0
            for group in groups:
                items = []
                rewards = []
                for traj in group:
                    ids, mask = build_multiturn_loss_mask(traj.messages, tokenizer)
                    resp_len = sum(mask)
                    bd = compute_trajectory_reward(traj, cfg.reward, response_token_len=resp_len)
                    rewards.append(bd.total)
                    items.append((traj, bd, ids, mask, resp_len))
                adv_res = compute_group_advantages(
                    rewards,
                    lengths=[x[4] for x in items],
                    lata_length_norm=cfg.algo.lata_length_norm,
                )
                if adv_res.is_zero_variance:
                    zero_var_count += 1
                scored_groups.append((rewards, (items, adv_res)))

            if cfg.algo.dynamic_sampling:
                kept_groups, eff_ratio = filter_dynamic_sampling(scored_groups)
            else:
                kept_groups, eff_ratio = scored_groups, 1.0

            if not kept_groups:
                global_step += 1
                continue

            # Flatten kept trajectories for policy update
            flat_ids, flat_masks, flat_advs, all_bds = [], [], [], []
            for _, (items, adv_res) in kept_groups:
                for (traj, bd, ids, mask, _), adv in zip(items, adv_res.advantages):
                    flat_ids.append(ids)
                    flat_masks.append(mask)
                    flat_advs.append(adv)
                    all_bds.append(bd)

            max_len = max(len(s) for s in flat_ids)
            pad_id = tokenizer.pad_token_id
            input_ids = torch.tensor([s + [pad_id] * (max_len - len(s)) for s in flat_ids], device=device)
            loss_mask = torch.tensor(
                [m + [0] * (max_len - len(m)) for m in flat_masks], device=device, dtype=torch.float32
            )
            attn_mask = (input_ids != pad_id).long()
            advantages = torch.tensor(flat_advs, device=device, dtype=torch.float32)

            micro_bs = 4
            n_trajs = len(flat_ids)
            num_micro = max(1, (n_trajs + micro_bs - 1) // micro_bs)
            agg_metrics: dict[str, float] = {"loss": 0.0, "policy_loss": 0.0, "kl": 0.0, "clip_fraction": 0.0, "entropy": 0.0}

            if hasattr(unwrapped, "config"):
                unwrapped.config.use_cache = False

            for m_start in range(0, n_trajs, micro_bs):
                mb_ids = input_ids[m_start : m_start + micro_bs]
                mb_attn = attn_mask[m_start : m_start + micro_bs]
                mb_mask = loss_mask[m_start : m_start + micro_bs, 1:]
                mb_adv = advantages[m_start : m_start + micro_bs]

                with torch.no_grad():
                    old_lp, _ = _gather_token_logprobs_and_entropy(unwrapped, mb_ids, mb_attn)
                    if hasattr(unwrapped, "disable_adapter"):
                        with unwrapped.disable_adapter():
                            ref_lp, _ = _gather_token_logprobs_and_entropy(unwrapped, mb_ids, mb_attn)
                    else:
                        ref_lp = old_lp.clone()

                model.train()
                new_lp, entropy = _gather_token_logprobs_and_entropy(
                    model, mb_ids, mb_attn, compute_entropy_grad=(cfg.algo.entropy_coef > 0.0)
                )
                mb_loss, mb_metrics = compute_grpo_dapo_loss(
                    new_logprobs=new_lp,
                    old_logprobs=old_lp,
                    ref_logprobs=ref_lp,
                    advantages=mb_adv,
                    loss_mask=mb_mask,
                    clip_low=cfg.algo.clip_low,
                    clip_high=cfg.algo.clip_high,
                    kl_coef=cfg.algo.kl_coef,
                    token_level_loss=cfg.algo.token_level_loss,
                    entropy=entropy,
                    entropy_coef=cfg.algo.entropy_coef,
                )
                (mb_loss / (cfg.train.grad_accum_steps * num_micro)).backward()
                for k in agg_metrics:
                    agg_metrics[k] += mb_metrics[k] / num_micro

            algo_metrics = agg_metrics
            if torch.cuda.is_available():
                torch.cuda.empty_cache()

            if (global_step + 1) % cfg.train.grad_accum_steps == 0:
                torch.nn.utils.clip_grad_norm_(model.parameters(), cfg.train.max_grad_norm)
                optimizer.step()
                scheduler.step()
                optimizer.zero_grad()

            global_step += 1
            if local_rank == 0 and global_step % cfg.train.log_steps == 0:
                row = {
                    "epoch": epoch,
                    "step": global_step,
                    "effective_group_ratio": round(eff_ratio, 4),
                    "zero_variance_group_ratio": round(zero_var_count / max(1, len(scored_groups)), 4),
                    "mean_reward": round(sum(b.total for b in all_bds) / len(all_bds), 4),
                    "mean_em": round(sum(b.em for b in all_bds) / len(all_bds), 4),
                    "mean_f1": round(sum(b.f1 for b in all_bds) / len(all_bds), 4),
                    **{k: round(v, 5) for k, v in algo_metrics.items()},
                }
                with log_file.open("a", encoding="utf-8") as f:
                    f.write(json.dumps(row, ensure_ascii=False) + "\n")
                print("[RL]", json.dumps(row, ensure_ascii=False))

            if global_step % cfg.train.save_steps == 0:
                save_training_checkpoint(out_dir, global_step, epoch, model, optimizer, scheduler, rank=local_rank)

    save_training_checkpoint(out_dir, global_step, cfg.train.epochs, model, optimizer, scheduler, rank=local_rank)
    if is_dist:
        torch.distributed.destroy_process_group()
