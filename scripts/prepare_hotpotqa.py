"""Download HotpotQA subset and build local BM25 corpus, RL QA splits, and SFT trajectories."""

from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path


def _doc_id(title: str) -> str:
    slug = "".join(c if c.isalnum() else "_" for c in title.lower()).strip("_")[:40]
    h = hashlib.md5(title.encode("utf-8")).hexdigest()[:6]
    return f"{slug}_{h}"


def main() -> None:
    parser = argparse.ArgumentParser(description="Prepare HotpotQA corpus, QA splits, and SFT data")
    parser.add_argument("--out-dir", type=str, default="data")
    parser.add_argument("--train-size", type=int, default=400)
    parser.add_argument("--dev-size", type=int, default=100)
    parser.add_argument("--sft-size", type=int, default=150)
    args = parser.parse_args()

    from datasets import load_dataset  # type: ignore

    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    print("Loading HotpotQA (distractor) from HuggingFace...")
    ds_train = load_dataset("hotpotqa/hotpot_qa", "distractor", split=f"train[:{args.train_size}]")
    ds_dev = load_dataset("hotpotqa/hotpot_qa", "distractor", split=f"validation[:{args.dev_size}]")

    corpus: dict[str, dict[str, str]] = {}
    train_rows: list[dict[str, str]] = []
    dev_rows: list[dict[str, str]] = []
    sft_rows: list[dict] = []

    def _index_context(context: dict) -> dict[str, tuple[str, str]]:
        title_to_doc: dict[str, tuple[str, str]] = {}
        for title, sents in zip(context["title"], context["sentences"]):
            did = _doc_id(title)
            text = " ".join(sents).strip()
            corpus[did] = {"doc_id": did, "title": title, "text": text}
            title_to_doc[title] = (did, text)
        return title_to_doc

    for idx, ex in enumerate(ds_train):
        title_to_doc = _index_context(ex["context"])
        train_rows.append({"question": ex["question"], "answer": ex["answer"]})

        if idx < args.sft_size:
            supp_titles = list(dict.fromkeys(ex["supporting_facts"]["title"]))[:2]
            messages = [
                {
                    "role": "system",
                    "content": (
                        "You are a multi-turn research agent. Answer the user's question by searching and visiting documents."
                    ),
                },
                {"role": "user", "content": f"Question: {ex['question']}"},
            ]
            evidences: list[str] = []
            for t in supp_titles:
                if t not in title_to_doc:
                    continue
                did, text = title_to_doc[t]
                snippet = text[:180].replace("\n", " ")
                messages.append(
                    {"role": "assistant", "content": f"<think>I should search for {t}.</think><search>{t}</search>"}
                )
                messages.append(
                    {
                        "role": "user",
                        "content": f"[Search Results]\n- doc_id: {did} | title: {t} | snippet: {snippet}",
                    }
                )
                messages.append(
                    {"role": "assistant", "content": f"<think>Let me visit {did} to verify.</think><visit>{did}</visit>"}
                )
                messages.append({"role": "user", "content": f"[Document Content]\n[{did}] {t}\n{text[:1200]}"})
                evidences.append(text[:160])

            ev_str = " ".join(f"<evidence>{e}</evidence>" for e in evidences[:2])
            messages.append(
                {
                    "role": "assistant",
                    "content": f"<think>I have gathered the supporting evidence.</think>{ev_str}<answer>{ex['answer']}</answer>",
                }
            )
            sft_rows.append({"messages": messages})

    for ex in ds_dev:
        _index_context(ex["context"])
        dev_rows.append({"question": ex["question"], "answer": ex["answer"]})

    def _write_jsonl(path: Path, rows: list[dict]) -> None:
        with path.open("w", encoding="utf-8") as f:
            for r in rows:
                f.write(json.dumps(r, ensure_ascii=False) + "\n")

    _write_jsonl(out_dir / "hotpot_corpus.jsonl", list(corpus.values()))
    _write_jsonl(out_dir / "hotpot_train.jsonl", train_rows)
    _write_jsonl(out_dir / "hotpot_dev.jsonl", dev_rows)
    _write_jsonl(out_dir / "hotpot_sft.jsonl", sft_rows)

    print(
        f"Done! corpus={len(corpus)} docs, train={len(train_rows)}, "
        f"dev={len(dev_rows)}, sft={len(sft_rows)} -> {out_dir}"
    )


if __name__ == "__main__":
    main()
