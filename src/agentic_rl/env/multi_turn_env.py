"""Multi-turn Search -> Visit -> Evidence -> Final environment."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Callable, Awaitable

from .parser import ParsedAction, parse_agent_output
from .search_tools import RateLimitedSearchBackend, reset_trajectory_context


SYSTEM_PROMPT = """You are a multi-turn research agent. Answer the user's question by searching and visiting documents.
At each turn, output ONE of the following actions (optionally preceded by <think>...</think>):
1. <search>your search query</search>
2. <visit>doc_id</visit>
3. <evidence>exact quote from visited document</evidence> <answer>final concise answer</answer>

Rules:
- Only cite facts you observed in visited documents.
- Keep your final answer concise and directly inside <answer>...</answer>."""


@dataclass
class TurnRecord:
    role: str  # "assistant" | "tool"
    content: str
    action: ParsedAction | None = None


@dataclass
class Trajectory:
    question: str
    ground_truth: str
    messages: list[dict[str, str]] = field(default_factory=list)
    turns: list[TurnRecord] = field(default_factory=list)
    search_queries: list[str] = field(default_factory=list)
    visited_docs: dict[str, str] = field(default_factory=dict)
    evidences: list[str] = field(default_factory=list)
    final_answer: str = ""
    done: bool = False
    is_truncated: bool = False


class MultiTurnSearchEnv:
    """Async state machine for Search -> Visit -> Evidence -> Final rollouts."""

    def __init__(
        self,
        backend: RateLimitedSearchBackend,
        max_turns: int = 6,
        top_k_search: int = 3,
        max_doc_chars: int = 1200,
    ) -> None:
        self.backend = backend
        self.max_turns = max_turns
        self.top_k_search = top_k_search
        self.max_doc_chars = max_doc_chars

    async def run_episode(
        self,
        question: str,
        ground_truth: str,
        policy_fn: Callable[[list[dict[str, str]]], Awaitable[str]],
    ) -> Trajectory:
        """Execute one full multi-turn trajectory."""
        reset_trajectory_context()
        traj = Trajectory(
            question=question,
            ground_truth=ground_truth,
            messages=[
                {"role": "system", "content": SYSTEM_PROMPT},
                {"role": "user", "content": f"Question: {question}"},
            ],
        )

        for _ in range(self.max_turns):
            assistant_text = await policy_fn(traj.messages)
            parsed = parse_agent_output(assistant_text)
            traj.turns.append(TurnRecord(role="assistant", content=assistant_text, action=parsed))
            traj.messages.append({"role": "assistant", "content": assistant_text})

            if parsed.is_truncated:
                traj.is_truncated = True
            if parsed.evidences:
                traj.evidences.extend(parsed.evidences)

            if parsed.action_type == "final":
                traj.final_answer = parsed.argument
                traj.done = True
                break

            if parsed.action_type == "search":
                query = parsed.argument
                traj.search_queries.append(query)
                results = await self.backend.search(query, top_k=self.top_k_search)
                if not results:
                    obs = "[Search Results]\nNo relevant documents found."
                else:
                    lines = ["[Search Results]"]
                    for r in results:
                        lines.append(f"- doc_id: {r.doc_id} | title: {r.title} | snippet: {r.snippet}")
                    obs = "\n".join(lines)
            elif parsed.action_type == "visit":
                doc_id = parsed.argument
                doc_text = await self.backend.visit(doc_id, max_chars=self.max_doc_chars)
                if not doc_text.startswith("[Error]"):
                    traj.visited_docs[doc_id] = doc_text
                obs = f"[Document Content]\n{doc_text}"
            else:
                obs = (
                    "[Format Error] Invalid action. Please output exactly one valid tag: "
                    "<search>...</search>, <visit>...</visit>, or <evidence>...</evidence> <answer>...</answer>."
                )

            traj.turns.append(TurnRecord(role="tool", content=obs))
            traj.messages.append({"role": "user", "content": obs})

        return traj

    async def run_batch_episodes(
        self,
        items: list[tuple[str, str]],
        batch_policy_fn: Callable[[list[list[dict[str, str]]]], Awaitable[list[str]]],
    ) -> list[Trajectory]:
        """Execute N trajectories in lock-step batched turns for high GPU utilization."""
        import asyncio

        trajs = [
            Trajectory(
                question=q,
                ground_truth=gt,
                messages=[
                    {"role": "system", "content": SYSTEM_PROMPT},
                    {"role": "user", "content": f"Question: {q}"},
                ],
            )
            for q, gt in items
        ]

        async def _step_tool(traj: Trajectory, parsed: ParsedAction) -> str:
            if parsed.action_type == "search":
                traj.search_queries.append(parsed.argument)
                results = await self.backend.search(parsed.argument, top_k=self.top_k_search)
                if not results:
                    return "[Search Results]\nNo relevant documents found."
                lines = ["[Search Results]"]
                for r in results:
                    lines.append(f"- doc_id: {r.doc_id} | title: {r.title} | snippet: {r.snippet}")
                return "\n".join(lines)
            if parsed.action_type == "visit":
                doc_text = await self.backend.visit(parsed.argument, max_chars=self.max_doc_chars)
                if not doc_text.startswith("[Error]"):
                    traj.visited_docs[parsed.argument] = doc_text
                return f"[Document Content]\n{doc_text}"
            return (
                "[Format Error] Invalid action. Please output exactly one valid tag: "
                "<search>...</search>, <visit>...</visit>, or <evidence>...</evidence> <answer>...</answer>."
            )

        for _ in range(self.max_turns):
            active = [t for t in trajs if not t.done]
            if not active:
                break

            responses = await batch_policy_fn([t.messages for t in active])
            tool_tasks = []
            tool_targets = []
            for traj, assistant_text in zip(active, responses):
                parsed = parse_agent_output(assistant_text)
                traj.turns.append(TurnRecord(role="assistant", content=assistant_text, action=parsed))
                traj.messages.append({"role": "assistant", "content": assistant_text})

                if parsed.is_truncated:
                    traj.is_truncated = True
                if parsed.evidences:
                    traj.evidences.extend(parsed.evidences)

                if parsed.action_type == "final":
                    traj.final_answer = parsed.argument
                    traj.done = True
                else:
                    tool_targets.append(traj)
                    tool_tasks.append(_step_tool(traj, parsed))

            if tool_tasks:
                observations = await asyncio.gather(*tool_tasks)
                for traj, obs in zip(tool_targets, observations):
                    traj.turns.append(TurnRecord(role="tool", content=obs))
                    traj.messages.append({"role": "user", "content": obs})

        return trajs
