"""Async search & visit tools with BM25 local corpus and ContextVar/Semaphore isolation."""

from __future__ import annotations

import asyncio
from collections import Counter
from contextvars import ContextVar
from dataclasses import dataclass
import json
import math
import os
from pathlib import Path
import re
from typing import Protocol


# ContextVar to isolate per-trajectory tool-call counters across async coroutines
_TRAJECTORY_TOOL_CALLS: ContextVar[int] = ContextVar("trajectory_tool_calls", default=0)


def reset_trajectory_context() -> None:
    _TRAJECTORY_TOOL_CALLS.set(0)


def get_trajectory_tool_calls() -> int:
    return _TRAJECTORY_TOOL_CALLS.get()


@dataclass
class SearchResult:
    doc_id: str
    title: str
    snippet: str
    score: float


class SearchBackend(Protocol):
    async def search(self, query: str, top_k: int = 3) -> list[SearchResult]:
        ...

    async def visit(self, doc_id: str, max_chars: int = 1200) -> str:
        ...


def _tokenize(text: str) -> list[str]:
    return re.findall(r"[a-z0-9]+|[\u4e00-\u9fff]", text.lower())


class LocalCorpusSearch:
    """Pure-Python BM25 search & document visit over a JSONL corpus."""

    def __init__(self, corpus_path: str | Path, k1: float = 1.5, b: float = 0.75) -> None:
        self.corpus_path = Path(corpus_path)
        self.k1 = k1
        self.b = b
        self.docs: dict[str, dict[str, str]] = {}
        self._doc_ids: list[str] = []
        self._doc_tfs: list[Counter[str]] = []
        self._doc_lens: list[int] = []
        self._df: Counter[str] = Counter()
        self._avgdl: float = 1.0
        self._load_corpus()

    def _load_corpus(self) -> None:
        if not self.corpus_path.exists():
            raise FileNotFoundError(f"Corpus file not found: {self.corpus_path}")
        with self.corpus_path.open("r", encoding="utf-8") as f:
            for idx, line in enumerate(f):
                line = line.strip()
                if not line:
                    continue
                item = json.loads(line)
                doc_id = str(item.get("doc_id") or item.get("id") or f"doc_{idx}")
                title = str(item.get("title", ""))
                text = str(item.get("text") or item.get("content") or "")
                self.docs[doc_id] = {"doc_id": doc_id, "title": title, "text": text}
                tokens = _tokenize(f"{title} {text}")
                tf = Counter(tokens)
                self._doc_ids.append(doc_id)
                self._doc_tfs.append(tf)
                self._doc_lens.append(len(tokens))
                for tok in tf.keys():
                    self._df[tok] += 1

        if self._doc_lens:
            self._avgdl = sum(self._doc_lens) / len(self._doc_lens)

    def _bm25_score(self, query_tokens: list[str], doc_idx: int) -> float:
        n_docs = len(self._doc_ids)
        if n_docs == 0:
            return 0.0
        tf = self._doc_tfs[doc_idx]
        dl = self._doc_lens[doc_idx]
        score = 0.0
        for q in query_tokens:
            if q not in tf:
                continue
            df = self._df[q]
            idf = math.log((n_docs - df + 0.5) / (df + 0.5) + 1.0)
            freq = tf[q]
            denom = freq + self.k1 * (1.0 - self.b + self.b * (dl / max(self._avgdl, 1e-6)))
            score += idf * (freq * (self.k1 + 1.0)) / max(denom, 1e-6)
        return score

    async def search(self, query: str, top_k: int = 3) -> list[SearchResult]:
        _TRAJECTORY_TOOL_CALLS.set(_TRAJECTORY_TOOL_CALLS.get() + 1)
        q_tokens = _tokenize(query)
        scored: list[tuple[float, int]] = []
        for idx in range(len(self._doc_ids)):
            s = self._bm25_score(q_tokens, idx)
            if s > 0:
                scored.append((s, idx))
        scored.sort(key=lambda x: x[0], reverse=True)

        results: list[SearchResult] = []
        for s, idx in scored[:top_k]:
            doc_id = self._doc_ids[idx]
            doc = self.docs[doc_id]
            snippet = doc["text"][:220].replace("\n", " ")
            results.append(
                SearchResult(
                    doc_id=doc_id,
                    title=doc["title"],
                    snippet=snippet,
                    score=round(s, 4),
                )
            )
        return results

    async def visit(self, doc_id: str, max_chars: int = 1200) -> str:
        _TRAJECTORY_TOOL_CALLS.set(_TRAJECTORY_TOOL_CALLS.get() + 1)
        key = doc_id.strip()
        if key not in self.docs:
            # Fallback: match by title (case-insensitive)
            for d in self.docs.values():
                if d["title"].lower() == key.lower():
                    key = d["doc_id"]
                    break
        if key not in self.docs:
            return f"[Error] Document '{doc_id}' not found."
        doc = self.docs[key]
        content = doc["text"][:max_chars]
        return f"[{doc['doc_id']}] {doc['title']}\n{content}"


class SerperSearch:
    """Optional Serper web search backend (requires SERPER_API_KEY)."""

    def __init__(self, api_key: str | None = None, timeout: float = 10.0) -> None:
        self.api_key = api_key or os.environ.get("SERPER_API_KEY", "")
        self.timeout = timeout
        if not self.api_key:
            raise ValueError("SERPER_API_KEY is required for SerperSearch.")

    async def search(self, query: str, top_k: int = 3) -> list[SearchResult]:
        import httpx  # type: ignore

        _TRAJECTORY_TOOL_CALLS.set(_TRAJECTORY_TOOL_CALLS.get() + 1)
        async with httpx.AsyncClient(timeout=self.timeout) as client:
            resp = await client.post(
                "https://google.serper.dev/search",
                headers={"X-API-KEY": self.api_key, "Content-Type": "application/json"},
                json={"q": query, "num": top_k},
            )
            resp.raise_for_status()
            data = resp.json()
        results: list[SearchResult] = []
        for idx, item in enumerate(data.get("organic", [])[:top_k]):
            results.append(
                SearchResult(
                    doc_id=item.get("link", f"web_{idx}"),
                    title=item.get("title", ""),
                    snippet=item.get("snippet", ""),
                    score=1.0 / (idx + 1),
                )
            )
        return results

    async def visit(self, doc_id: str, max_chars: int = 1200) -> str:
        import httpx  # type: ignore

        _TRAJECTORY_TOOL_CALLS.set(_TRAJECTORY_TOOL_CALLS.get() + 1)
        async with httpx.AsyncClient(timeout=self.timeout, follow_redirects=True) as client:
            resp = await client.get(doc_id)
            resp.raise_for_status()
            text = re.sub(r"<[^>]+>", " ", resp.text)
            text = re.sub(r"\s+", " ", text).strip()
            return text[:max_chars]


class RateLimitedSearchBackend:
    """Wraps any SearchBackend with Semaphore concurrency & timeout protection."""

    def __init__(self, inner: SearchBackend, max_concurrency: int = 8, timeout_sec: float = 10.0) -> None:
        self.inner = inner
        self.semaphore = asyncio.Semaphore(max_concurrency)
        self.timeout_sec = timeout_sec

    async def search(self, query: str, top_k: int = 3) -> list[SearchResult]:
        async with self.semaphore:
            return await asyncio.wait_for(self.inner.search(query, top_k=top_k), timeout=self.timeout_sec)

    async def visit(self, doc_id: str, max_chars: int = 1200) -> str:
        async with self.semaphore:
            return await asyncio.wait_for(self.inner.visit(doc_id, max_chars=max_chars), timeout=self.timeout_sec)


def build_search_backend(
    backend_name: str,
    corpus_path: str | Path,
    max_concurrency: int = 8,
    timeout_sec: float = 10.0,
) -> RateLimitedSearchBackend:
    name = backend_name.lower().strip()
    if name == "local":
        inner: SearchBackend = LocalCorpusSearch(corpus_path)
    elif name == "serper":
        inner = SerperSearch(timeout=timeout_sec)
    else:
        raise ValueError(f"Unsupported search backend: {backend_name}")
    return RateLimitedSearchBackend(inner, max_concurrency=max_concurrency, timeout_sec=timeout_sec)
