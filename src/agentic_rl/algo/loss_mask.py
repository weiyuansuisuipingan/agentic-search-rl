"""Render-Twice-Diff multi-turn assistant-only loss mask."""

from __future__ import annotations

from typing import Any


def build_multiturn_loss_mask(
    messages: list[dict[str, str]],
    tokenizer: Any,
    max_length: int = 4096,
) -> tuple[list[int], list[int]]:
    """Tokenize multi-turn chat and mask out non-assistant tokens via Render-Twice-Diff.

    Returns:
        (input_ids, loss_mask) where loss_mask[t] == 1 iff token t belongs to an assistant turn.
    """
    full_text = tokenizer.apply_chat_template(messages, tokenize=False, add_generation_prompt=False)
    full_ids: list[int] = tokenizer(full_text, add_special_tokens=False)["input_ids"][:max_length]
    mask = [0] * len(full_ids)

    # Render prefixes iteratively to locate exact token boundaries of assistant turns
    prev_len = 0
    for idx in range(len(messages)):
        prefix_text = tokenizer.apply_chat_template(
            messages[: idx + 1], tokenize=False, add_generation_prompt=False
        )
        prefix_len = min(len(tokenizer(prefix_text, add_special_tokens=False)["input_ids"]), len(full_ids))
        if messages[idx]["role"] == "assistant":
            for pos in range(prev_len, prefix_len):
                mask[pos] = 1
        prev_len = prefix_len
        if prev_len >= len(full_ids):
            break

    return full_ids, mask
