"""Tests for truncation-safe parser, local BM25 search, and multi-turn env."""

import asyncio
from pathlib import Path

from agentic_rl.env.multi_turn_env import MultiTurnSearchEnv
from agentic_rl.env.parser import parse_agent_output
from agentic_rl.env.search_tools import build_search_backend
from agentic_rl.rollout.collector import AsyncRolloutCollector, MockSearchPolicy


CORPUS = Path(__file__).resolve().parents[1] / "data" / "sample_corpus.jsonl"


def test_parse_valid_actions() -> None:
    p1 = parse_agent_output("<think>find it</think><search>Qwen2.5</search>")
    assert p1.action_type == "search"
    assert p1.argument == "Qwen2.5"
    assert p1.format_valid is True
    assert p1.is_truncated is False

    p2 = parse_agent_output("<visit>wiki_qwen25</visit>")
    assert p2.action_type == "visit"
    assert p2.argument == "wiki_qwen25"
    assert p2.format_valid is True

    p3 = parse_agent_output("<evidence>developed by Alibaba Cloud</evidence><answer>Alibaba Cloud</answer>")
    assert p3.action_type == "final"
    assert p3.argument == "Alibaba Cloud"
    assert p3.evidences == ["developed by Alibaba Cloud"]
    assert p3.format_valid is True


def test_parse_truncated_and_invalid() -> None:
    trunc = parse_agent_output("<think>thinking...</think><search>unclosed query")
    assert trunc.action_type == "invalid"
    assert trunc.is_truncated is True
    assert trunc.format_valid is False

    multi = parse_agent_output("<search>a</search><visit>b</visit>")
    assert multi.format_valid is False


def test_multi_turn_env_and_collector() -> None:
    backend = build_search_backend("local", CORPUS, max_concurrency=4)
    env = MultiTurnSearchEnv(backend=backend, max_turns=6)
    collector = AsyncRolloutCollector(env=env, group_size=2)
    policy = MockSearchPolicy(seed=42)

    trajs = asyncio.run(collector.collect_group("Which organization developed Qwen2.5?", "Alibaba Cloud", policy))
    assert len(trajs) == 2
    for t in trajs:
        assert t.done is True
        assert len(t.search_queries) >= 1
        assert len(t.visited_docs) >= 1
        assert len(t.evidences) >= 1
