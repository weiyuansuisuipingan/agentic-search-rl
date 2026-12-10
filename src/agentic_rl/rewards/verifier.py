"""5-Dimensional Verifiable Reward + PRM-Lite + DAPO Overlong Shaping."""

from __future__ import annotations

from dataclasses import dataclass

from agentic_rl.config import RewardConfig
from agentic_rl.env.multi_turn_env import Trajectory
from .metrics import exact_match, normalize_answer, token_f1


@dataclass
class RewardBreakdown:
    total: float
    answer_reward: float
    format_reward: float
    evidence_reward: float
    prm_lite_reward: float
    duplicate_penalty: float
    tool_cost_penalty: float
    overlong_penalty: float
    em: float
    f1: float
    format_valid: bool
    evidence_supported: bool


def _is_evidence_supported(evidences: list[str], visited_docs: dict[str, str]) -> bool:
    if not evidences or not visited_docs:
        return False
    corpus_norm = " ".join(normalize_answer(v) for v in visited_docs.values())
    for ev in evidences:
        ev_norm = normalize_answer(ev)
        if len(ev_norm) >= 8 and ev_norm in corpus_norm:
            return True
        # Fallback: high token overlap (>= 0.75) with any visited doc
        ev_tokens = set(ev_norm.split())
        if len(ev_tokens) >= 4:
            for doc_text in visited_docs.values():
                doc_tokens = set(normalize_answer(doc_text).split())
                overlap = len(ev_tokens & doc_tokens) / len(ev_tokens)
                if overlap >= 0.75:
                    return True
    return False


def compute_trajectory_reward(
    traj: Trajectory,
    cfg: RewardConfig,
    response_token_len: int | None = None,
) -> RewardBreakdown:
    """Compute decoupled 5D + PRM-Lite + Overlong Shaping reward for a trajectory."""
    em = exact_match(traj.final_answer, traj.ground_truth)
    f1 = token_f1(traj.final_answer, traj.ground_truth)
    ans_score = 0.5 * em + 0.5 * f1

    assistant_turns = [t for t in traj.turns if t.role == "assistant"]
    if assistant_turns:
        valid_turns = sum(1 for t in assistant_turns if t.action and t.action.format_valid)
        fmt_ratio = valid_turns / len(assistant_turns)
    else:
        fmt_ratio = 0.0
    format_valid = bool(traj.done and fmt_ratio == 1.0 and not traj.is_truncated)
    fmt_score = fmt_ratio * (1.0 if traj.done else 0.5)

    ev_supported = _is_evidence_supported(traj.evidences, traj.visited_docs)
    ev_score = 1.0 if ev_supported else 0.0

    # PRM-Lite: process reward for search -> visit -> evidence progression
    prm_score = 0.0
    if traj.search_queries:
        prm_score += 0.35
    if traj.visited_docs:
        prm_score += 0.35
    if traj.done and traj.evidences:
        prm_score += 0.30

    # Duplicate search penalty
    norm_queries = [normalize_answer(q) for q in traj.search_queries]
    num_dups = max(0, len(norm_queries) - len(set(norm_queries)))
    dup_pen = float(num_dups) * cfg.duplicate_penalty

    # Tool cost penalty (encourage concise search after 2 free calls)
    total_tool_calls = len(traj.search_queries) + len(traj.visited_docs)
    extra_calls = max(0, total_tool_calls - 2)
    tool_pen = float(extra_calls) * cfg.tool_cost_penalty

    # DAPO Overlong Reward Shaping
    overlong_pen = 0.0
    if cfg.overlong_shaping and response_token_len is not None:
        soft_start = max(1, cfg.max_response_tokens - cfg.overlong_buffer_tokens)
        if response_token_len > soft_start:
            ratio = min(1.0, (response_token_len - soft_start) / max(1, cfg.overlong_buffer_tokens))
            overlong_pen = ratio * 0.5

    total = (
        cfg.answer_weight * ans_score
        + cfg.format_weight * fmt_score
        + cfg.evidence_weight * ev_score
        + cfg.prm_lite_weight * prm_score
        - dup_pen
        - tool_pen
        - overlong_pen
    )

    return RewardBreakdown(
        total=round(total, 6),
        answer_reward=round(ans_score, 6),
        format_reward=round(fmt_score, 6),
        evidence_reward=round(ev_score, 6),
        prm_lite_reward=round(prm_score, 6),
        duplicate_penalty=round(dup_pen, 6),
        tool_cost_penalty=round(tool_pen, 6),
        overlong_penalty=round(overlong_pen, 6),
        em=em,
        f1=f1,
        format_valid=format_valid,
        evidence_supported=ev_supported,
    )
