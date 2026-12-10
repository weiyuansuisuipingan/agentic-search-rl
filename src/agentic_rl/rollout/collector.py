"""Async group rollout collector for Agentic GRPO/DAPO."""

from __future__ import annotations

import asyncio
import random
import re
from typing import Any, Callable, Awaitable

from agentic_rl.env.multi_turn_env import MultiTurnSearchEnv, Trajectory


class HFPolicyGenerator:
    """Wraps a HuggingFace causal LM + tokenizer for async turn generation."""

    def __init__(
        self,
        model: Any,
        tokenizer: Any,
        max_new_tokens: int = 256,
        temperature: float = 0.8,
        top_p: float = 0.95,
    ) -> None:
        self.model = model
        self.tokenizer = tokenizer
        self.max_new_tokens = max_new_tokens
        self.temperature = temperature
        self.top_p = top_p

    async def __call__(self, messages: list[dict[str, str]]) -> str:
        import torch  # type: ignore

        prompt_text = self.tokenizer.apply_chat_template(
            messages, tokenize=False, add_generation_prompt=True
        )
        inputs = self.tokenizer(prompt_text, return_tensors="pt")
        device = next(self.model.parameters()).device
        inputs = {k: v.to(device) for k, v in inputs.items()}

        def _generate() -> str:
            with torch.no_grad():
                out = self.model.generate(
                    **inputs,
                    max_new_tokens=self.max_new_tokens,
                    do_sample=self.temperature > 0,
                    temperature=max(self.temperature, 1e-5),
                    top_p=self.top_p,
                    use_cache=True,
                    pad_token_id=self.tokenizer.pad_token_id or self.tokenizer.eos_token_id,
                )
            gen_ids = out[0, inputs["input_ids"].shape[1] :]
            return self.tokenizer.decode(gen_ids, skip_special_tokens=True)

        return await asyncio.to_thread(_generate)

    async def generate_batch(self, messages_list: list[list[dict[str, str]]]) -> list[str]:
        import torch  # type: ignore

        prompts = [
            self.tokenizer.apply_chat_template(m, tokenize=False, add_generation_prompt=True)
            for m in messages_list
        ]
        orig_side = self.tokenizer.padding_side
        self.tokenizer.padding_side = "left"
        if self.tokenizer.pad_token_id is None:
            self.tokenizer.pad_token = self.tokenizer.eos_token
        inputs = self.tokenizer(prompts, return_tensors="pt", padding=True)
        self.tokenizer.padding_side = orig_side

        device = next(self.model.parameters()).device
        inputs = {k: v.to(device) for k, v in inputs.items()}
        prompt_len = inputs["input_ids"].shape[1]

        def _gen_batch() -> list[str]:
            with torch.no_grad():
                out = self.model.generate(
                    **inputs,
                    max_new_tokens=self.max_new_tokens,
                    do_sample=self.temperature > 0,
                    temperature=max(self.temperature, 1e-5),
                    top_p=self.top_p,
                    use_cache=True,
                    pad_token_id=self.tokenizer.pad_token_id or self.tokenizer.eos_token_id,
                )
            gen_ids = out[:, prompt_len:]
            return self.tokenizer.batch_decode(gen_ids, skip_special_tokens=True)

        return await asyncio.to_thread(_gen_batch)


class MockSearchPolicy:
    """Lightweight policy for local dry-runs, CI, and smoke tests without a GPU."""

    def __init__(self, seed: int = 42) -> None:
        self.rng = random.Random(seed)

    async def __call__(self, messages: list[dict[str, str]]) -> str:
        last_user = messages[-1]["content"]
        if last_user.startswith("Question:"):
            q = last_user.removeprefix("Question:").strip()
            keywords = " ".join(re.findall(r"[A-Za-z0-9\u4e00-\u9fff]+", q)[:4])
            return f"<think>I should search for {keywords}.</think><search>{keywords}</search>"

        if last_user.startswith("[Search Results]"):
            m = re.search(r"doc_id:\s*([^\s|]+)", last_user)
            if m:
                doc_id = m.group(1)
                return f"<think>Let me visit {doc_id}.</think><visit>{doc_id}</visit>"
            return "<evidence>No document</evidence><answer>Unknown</answer>"

        if last_user.startswith("[Document Content]"):
            lines = [ln.strip() for ln in last_user.splitlines() if ln.strip() and not ln.startswith("[")]
            quote = lines[1][:100] if len(lines) > 1 else (lines[0][:100] if lines else "")
            # Pick a plausible short phrase or fall back
            ans = quote.split(".")[0][:60] if quote else "Unknown"
            return f"<think>Based on the visited document.</think><evidence>{quote}</evidence><answer>{ans}</answer>"

        return "<answer>Unknown</answer>"


class AsyncRolloutCollector:
    """Collects G on-policy multi-turn trajectories per question."""

    def __init__(self, env: MultiTurnSearchEnv, group_size: int = 4) -> None:
        self.env = env
        self.group_size = group_size

    async def collect_group(
        self,
        question: str,
        ground_truth: str,
        policy_fn: Callable[[list[dict[str, str]]], Awaitable[str]],
    ) -> list[Trajectory]:
        tasks = [
            self.env.run_episode(question=question, ground_truth=ground_truth, policy_fn=policy_fn)
            for _ in range(self.group_size)
        ]
        return await asyncio.gather(*tasks)

    async def collect_batch(
        self,
        batch: list[dict[str, str]],
        policy_fn: Callable[[list[dict[str, str]]], Awaitable[str]],
    ) -> list[list[Trajectory]]:
        if hasattr(policy_fn, "generate_batch"):
            flat_items = [
                (item["question"], item["answer"])
                for item in batch
                for _ in range(self.group_size)
            ]
            flat_trajs = await self.env.run_batch_episodes(flat_items, policy_fn.generate_batch)
            return [
                flat_trajs[i * self.group_size : (i + 1) * self.group_size]
                for i in range(len(batch))
            ]

        tasks = [
            self.collect_group(item["question"], item["answer"], policy_fn)
            for item in batch
        ]
        return await asyncio.gather(*tasks)
