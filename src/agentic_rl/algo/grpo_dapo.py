"""GRPO and DAPO (Clip-Higher, Dynamic Sampling, Token-level Loss, LATA) implementation."""

from __future__ import annotations

from dataclasses import dataclass
import math
from typing import Sequence


@dataclass
class GroupAdvantageResult:
    advantages: list[float]
    mean_reward: float
    std_reward: float
    is_zero_variance: bool


def compute_group_advantages(
    rewards: Sequence[float],
    lengths: Sequence[int] | None = None,
    lata_length_norm: bool = False,
    zero_std_eps: float = 1e-6,
) -> GroupAdvantageResult:
    """Compute group-relative advantages with optional LATA (sqrt(L)) normalization."""
    n = len(rewards)
    if n == 0:
        return GroupAdvantageResult([], 0.0, 0.0, True)

    mean_r = sum(rewards) / n
    var_r = sum((r - mean_r) ** 2 for r in rewards) / n
    std_r = math.sqrt(var_r)
    is_zero_var = std_r < zero_std_eps

    if is_zero_var:
        advs = [0.0] * n
    else:
        advs = [(r - mean_r) / (std_r + 1e-8) for r in rewards]

    if lata_length_norm and lengths is not None and len(lengths) == n and not is_zero_var:
        avg_len = max(1.0, sum(lengths) / n)
        # LATA: attenuate advantage variance on overly long trajectories by 1 / sqrt(L / avg_L)
        scaled = []
        for a, length in zip(advs, lengths):
            rel_len = max(0.25, float(length) / avg_len)
            scaled.append(a / math.sqrt(rel_len))
        advs = scaled

    return GroupAdvantageResult(
        advantages=advs,
        mean_reward=mean_r,
        std_reward=std_r,
        is_zero_variance=is_zero_var,
    )


def filter_dynamic_sampling(
    groups: Sequence[tuple[list[float], object]],
    zero_std_eps: float = 1e-6,
) -> tuple[list[tuple[list[float], object]], float]:
    """DAPO Dynamic Sampling: drop groups with zero reward variance.

    Args:
        groups: Sequence of (rewards_list, payload) per prompt group.

    Returns:
        (kept_groups, effective_group_ratio)
    """
    if not groups:
        return [], 0.0
    kept = []
    for rewards, payload in groups:
        if len(rewards) < 2:
            continue
        mean_r = sum(rewards) / len(rewards)
        std_r = math.sqrt(sum((r - mean_r) ** 2 for r in rewards) / len(rewards))
        if std_r >= zero_std_eps:
            kept.append((rewards, payload))
    ratio = len(kept) / len(groups)
    return kept, ratio


def compute_grpo_dapo_loss(
    new_logprobs: "torch.Tensor",  # [B, T]
    old_logprobs: "torch.Tensor",  # [B, T]
    ref_logprobs: "torch.Tensor",  # [B, T]
    advantages: "torch.Tensor",    # [B]
    loss_mask: "torch.Tensor",     # [B, T] float (0/1)
    clip_low: float = 0.2,
    clip_high: float = 0.28,
    kl_coef: float = 0.01,
    token_level_loss: bool = True,
    entropy: "torch.Tensor | None" = None,
    entropy_coef: float = 0.0,
) -> tuple["torch.Tensor", dict[str, float]]:
    """Compute GRPO or DAPO clipped policy gradient loss with Schulman KL penalty."""
    import torch  # type: ignore

    mask = loss_mask.float()
    adv = advantages.unsqueeze(-1)  # [B, 1]

    log_ratio = torch.clamp(new_logprobs - old_logprobs, min=-20.0, max=20.0)
    ratio = torch.exp(log_ratio)

    clipped_ratio = torch.clamp(ratio, 1.0 - clip_low, 1.0 + clip_high)
    pg_loss_1 = -adv * ratio
    pg_loss_2 = -adv * clipped_ratio
    pg_loss_tok = torch.maximum(pg_loss_1, pg_loss_2)

    # Unbiased non-negative KL approximation: exp(ref - new) - (ref - new) - 1
    ref_diff = torch.clamp(ref_logprobs - new_logprobs, min=-20.0, max=20.0)
    kl_tok = torch.exp(ref_diff) - ref_diff - 1.0

    total_tok = pg_loss_tok + kl_coef * kl_tok
    if entropy is not None and entropy_coef > 0.0:
        total_tok = total_tok - entropy_coef * entropy

    valid_tokens = mask.sum().clamp(min=1.0)
    if token_level_loss:
        # DAPO token-level aggregation
        loss = (total_tok * mask).sum() / valid_tokens
        pg_loss_val = ((pg_loss_tok * mask).sum() / valid_tokens).item()
    else:
        # Vanilla GRPO sequence-level aggregation
        seq_lens = mask.sum(dim=-1).clamp(min=1.0)
        seq_losses = (total_tok * mask).sum(dim=-1) / seq_lens
        loss = seq_losses.mean()
        pg_loss_val = ((pg_loss_tok * mask).sum(dim=-1) / seq_lens).mean().item()

    kl_val = ((kl_tok * mask).sum() / valid_tokens).item()
    is_clipped = ((ratio < (1.0 - clip_low)) | (ratio > (1.0 + clip_high))).float()
    clip_frac = ((is_clipped * mask).sum() / valid_tokens).item()
    ent_val = ((entropy * mask).sum() / valid_tokens).item() if entropy is not None else 0.0

    metrics = {
        "loss": float(loss.item()),
        "policy_loss": float(pg_loss_val),
        "kl": float(kl_val),
        "clip_fraction": float(clip_frac),
        "entropy": float(ent_val),
    }
    return loss, metrics
