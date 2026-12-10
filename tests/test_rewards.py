"""Tests for EM, Token-F1, Pass@k, and 5D + PRM-Lite + Overlong rewards."""

from agentic_rl.config import RewardConfig
from agentic_rl.env.multi_turn_env import Trajectory, TurnRecord
from agentic_rl.env.parser import parse_agent_output
from agentic_rl.rewards.metrics import exact_match, pass_at_k, token_f1
from agentic_rl.rewards.verifier import compute_trajectory_reward


def test_metrics() -> None:
    assert exact_match("The Alibaba Cloud", "Alibaba Cloud") == 1.0
    assert token_f1("Alibaba Cloud Group", "Alibaba Cloud") > 0.75
    assert abs(pass_at_k(4, 2, 1) - 0.5) < 1e-6
    assert pass_at_k(4, 2, 3) == 1.0


def test_5d_reward_and_penalties() -> None:
    cfg = RewardConfig(
        answer_weight=1.0,
        format_weight=0.25,
        evidence_weight=0.35,
        prm_lite_weight=0.15,
        duplicate_penalty=0.15,
        tool_cost_penalty=0.03,
        overlong_shaping=True,
        max_response_tokens=100,
        overlong_buffer_tokens=20,
    )
    traj = Trajectory(
        question="Who developed Qwen2.5?",
        ground_truth="Alibaba Cloud",
        turns=[
            TurnRecord("assistant", "<search>Qwen2.5</search>", parse_agent_output("<search>Qwen2.5</search>")),
            TurnRecord("assistant", "<search>Qwen2.5</search>", parse_agent_output("<search>Qwen2.5</search>")),
            TurnRecord(
                "assistant",
                "<evidence>developed by Alibaba Cloud</evidence><answer>Alibaba Cloud</answer>",
                parse_agent_output("<evidence>developed by Alibaba Cloud</evidence><answer>Alibaba Cloud</answer>"),
            ),
        ],
        search_queries=["Qwen2.5", "Qwen2.5"],
        visited_docs={"wiki_qwen25": "Qwen2.5 is developed by Alibaba Cloud."},
        evidences=["developed by Alibaba Cloud"],
        final_answer="Alibaba Cloud",
        done=True,
    )
    bd = compute_trajectory_reward(traj, cfg, response_token_len=90)
    assert bd.em == 1.0
    assert bd.evidence_supported is True
    assert bd.duplicate_penalty == 0.15
    assert bd.tool_cost_penalty == 0.03
    assert bd.overlong_penalty > 0.0
    assert bd.prm_lite_reward == 1.0
