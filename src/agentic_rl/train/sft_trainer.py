"""Stage 1: SFT warm-up trainer with multi-turn assistant-only loss masking."""

from __future__ import annotations

import json
import os
from pathlib import Path
import random

from agentic_rl.algo.loss_mask import build_multiturn_loss_mask
from agentic_rl.config import ProjectConfig
from agentic_rl.train.checkpoint import save_training_checkpoint


def _load_sft_dataset(path: str | Path) -> list[dict]:
    items = []
    with Path(path).open("r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if line:
                items.append(json.loads(line))
    return items


def run_sft(cfg: ProjectConfig) -> None:
    import numpy as np  # type: ignore
    import torch  # type: ignore
    import torch.nn.functional as F  # type: ignore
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

    dataset = _load_sft_dataset(cfg.train.data_path)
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

    out_dir = Path(cfg.train.output_dir)
    if local_rank == 0:
        out_dir.mkdir(parents=True, exist_ok=True)

    global_step = 0
    model.train()
    for epoch in range(cfg.train.epochs):
        shard = dataset[local_rank::world_size]
        for i in range(0, len(shard), cfg.train.batch_size):
            batch = shard[i : i + cfg.train.batch_size]
            seqs, masks = [], []
            for ex in batch:
                ids, m = build_multiturn_loss_mask(ex["messages"], tokenizer)
                seqs.append(ids)
                masks.append(m)

            max_len = max(len(s) for s in seqs)
            pad_id = tokenizer.pad_token_id
            input_ids = torch.tensor([s + [pad_id] * (max_len - len(s)) for s in seqs], device=device)
            loss_mask = torch.tensor([m + [0] * (max_len - len(m)) for m in masks], device=device, dtype=torch.float32)
            attn_mask = (input_ids != pad_id).long()

            outputs = model(input_ids=input_ids, attention_mask=attn_mask)
            logits = outputs.logits[:, :-1, :]
            labels = input_ids[:, 1:]
            shift_mask = loss_mask[:, 1:]

            log_probs = F.log_softmax(logits, dim=-1)
            tok_nll = -log_probs.gather(-1, labels.unsqueeze(-1)).squeeze(-1)
            loss = (tok_nll * shift_mask).sum() / shift_mask.sum().clamp(min=1.0)
            (loss / cfg.train.grad_accum_steps).backward()

            if (global_step + 1) % cfg.train.grad_accum_steps == 0:
                torch.nn.utils.clip_grad_norm_(model.parameters(), cfg.train.max_grad_norm)
                optimizer.step()
                scheduler.step()
                optimizer.zero_grad()

            global_step += 1
            if local_rank == 0 and global_step % cfg.train.log_steps == 0:
                print(f"[SFT] epoch={epoch} step={global_step} loss={loss.item():.4f}")

            if global_step % cfg.train.save_steps == 0:
                save_training_checkpoint(out_dir, global_step, epoch, model, optimizer, scheduler, rank=local_rank)

    save_training_checkpoint(out_dir, global_step, cfg.train.epochs, model, optimizer, scheduler, rank=local_rank)
    if is_dist:
        torch.distributed.destroy_process_group()
