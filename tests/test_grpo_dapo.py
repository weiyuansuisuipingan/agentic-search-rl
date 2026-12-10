"""Tests for GRPO/DAPO group advantages, Dynamic Sampling, LATA, and loss."""

import pytest

from agentic_rl.algo.grpo_dapo import (
    compute_grpo_dapo_loss,
    compute_group_advantages,
    filter_dynamic_sampling,
)


def test_group_advantages_and_lata() -> None:
    res = compute_group_advantages([1.0, 0.0, 1.0, 0.0])
    assert res.is_zero_variance is False
    assert abs(sum(res.advantages)) < 1e-6

    zero_res = compute_group_advantages([0.5, 0.5, 0.5, 0.5])
    assert zero_res.is_zero_variance is True
    assert all(a == 0.0 for a in zero_res.advantages)

    lata_res = compute_group_advantages([1.0, 0.0], lengths=[400, 100], lata_length_norm=True)
    # Longer trajectory gets attenuated relative to shorter trajectory
    assert abs(lata_res.advantages[0]) < abs(lata_res.advantages[1])


def test_dynamic_sampling() -> None:
    groups = [
        ([0.5, 0.5, 0.5], "drop_me"),
        ([1.0, 0.0, 0.5], "keep_me"),
    ]
    kept, ratio = filter_dynamic_sampling(groups)
    assert len(kept) == 1
    assert kept[0][1] == "keep_me"
    assert abs(ratio - 0.5) < 1e-6


def test_grpo_dapo_loss_if_torch_available() -> None:
    torch = pytest.importorskip("torch")
    b, t = 2, 6
    new_lp = torch.zeros((b, t), requires_grad=True)
    old_lp = torch.zeros((b, t))
    ref_lp = torch.zeros((b, t))
    adv = torch.tensor([1.0, -1.0])
    mask = torch.tensor([[1, 1, 1, 0, 0, 0], [1, 1, 1, 1, 0, 0]], dtype=torch.float32)

    loss, metrics = compute_grpo_dapo_loss(
        new_logprobs=new_lp,
        old_logprobs=old_lp,
        ref_logprobs=ref_lp,
        advantages=adv,
        loss_mask=mask,
        clip_low=0.2,
        clip_high=0.28,
        kl_coef=0.01,
        token_level_loss=True,
    )
    loss.backward()
    assert new_lp.grad is not None
    assert "kl" in metrics and metrics["kl"] >= 0.0
