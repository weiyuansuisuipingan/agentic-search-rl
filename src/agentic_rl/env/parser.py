"""Truncation-safe parser for Search -> Visit -> Evidence -> Final agent actions."""

from __future__ import annotations

from dataclasses import dataclass, field
import re


_THINK_RE = re.compile(r"<think>(.*?)</think>", re.DOTALL | re.IGNORECASE)
_SEARCH_RE = re.compile(r"<search>(.*?)</search>", re.DOTALL | re.IGNORECASE)
_VISIT_RE = re.compile(r"<visit>(.*?)</visit>", re.DOTALL | re.IGNORECASE)
_EVIDENCE_RE = re.compile(r"<evidence>(.*?)</evidence>", re.DOTALL | re.IGNORECASE)
_ANSWER_RE = re.compile(r"<answer>(.*?)</answer>", re.DOTALL | re.IGNORECASE)

_UNCLOSED_TAG_RE = re.compile(r"<(think|search|visit|evidence|answer)>(?!.*</\1>)", re.DOTALL | re.IGNORECASE)


@dataclass
class ParsedAction:
    """Structured action parsed from one assistant turn."""

    action_type: str  # "search" | "visit" | "final" | "invalid"
    argument: str = ""
    thought: str = ""
    evidences: list[str] = field(default_factory=list)
    format_valid: bool = False
    is_truncated: bool = False
    raw_text: str = ""


def parse_agent_output(text: str) -> ParsedAction:
    """Parse assistant output into a structured action safely even under truncation.

    Valid turn formats:
    1. Search turn:   [<think>...</think>] <search>query</search>
    2. Visit turn:    [<think>...</think>] <visit>doc_id</visit>
    3. Final turn:    [<think>...</think>] [<evidence>...</evidence>...] <answer>...</answer>
    """
    if not text or not text.strip():
        return ParsedAction(action_type="invalid", format_valid=False, raw_text=text or "")

    is_truncated = bool(_UNCLOSED_TAG_RE.search(text))

    think_match = _THINK_RE.search(text)
    thought = think_match.group(1).strip() if think_match else ""

    evidences = [m.group(1).strip() for m in _EVIDENCE_RE.finditer(text) if m.group(1).strip()]

    search_match = _SEARCH_RE.search(text)
    visit_match = _VISIT_RE.search(text)
    answer_match = _ANSWER_RE.search(text)

    # Check mutual exclusivity of primary action tags for strict format validity
    action_count = sum(1 for m in (search_match, visit_match, answer_match) if m is not None)

    if answer_match is not None:
        answer = answer_match.group(1).strip()
        format_valid = (action_count == 1) and bool(answer) and (not is_truncated)
        return ParsedAction(
            action_type="final" if answer else "invalid",
            argument=answer,
            thought=thought,
            evidences=evidences,
            format_valid=format_valid,
            is_truncated=is_truncated,
            raw_text=text,
        )

    if search_match is not None:
        query = search_match.group(1).strip()
        format_valid = (action_count == 1) and bool(query) and (not is_truncated)
        return ParsedAction(
            action_type="search" if query else "invalid",
            argument=query,
            thought=thought,
            evidences=evidences,
            format_valid=format_valid,
            is_truncated=is_truncated,
            raw_text=text,
        )

    if visit_match is not None:
        doc_id = visit_match.group(1).strip()
        format_valid = (action_count == 1) and bool(doc_id) and (not is_truncated)
        return ParsedAction(
            action_type="visit" if doc_id else "invalid",
            argument=doc_id,
            thought=thought,
            evidences=evidences,
            format_valid=format_valid,
            is_truncated=is_truncated,
            raw_text=text,
        )

    return ParsedAction(
        action_type="invalid",
        thought=thought,
        evidences=evidences,
        format_valid=False,
        is_truncated=is_truncated,
        raw_text=text,
    )
