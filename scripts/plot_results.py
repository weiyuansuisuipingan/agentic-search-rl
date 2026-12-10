"""Generate publication-style training & evaluation charts from results/ logs."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
import re

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt


def _load_jsonl(path: Path) -> list[dict]:
    rows = []
    with path.open("r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if line:
                rows.append(json.loads(line))
    return rows


def _ema(values: list[float], alpha: float = 0.15) -> list[float]:
    if not values:
        return []
    out = [values[0]]
    for v in values[1:]:
        out.append(alpha * v + (1.0 - alpha) * out[-1])
    return out


def _parse_eval_summary(path: Path) -> dict[str, dict[str, float]]:
    text = path.read_text(encoding="utf-8")
    sections = {}
    for label in ("BASE", "GRPO", "DAPO"):
        m = re.search(rf"=== EVAL {label} ===\s*(\{{.*?\}})", text, re.DOTALL)
        if m:
            sections[label] = json.loads(m.group(1))
    return sections


def plot_training_curves(grpo_rows: list[dict], dapo_rows: list[dict], out_path: Path) -> None:
    plt.rcParams.update({"font.size": 10, "axes.grid": True, "grid.alpha": 0.25})
    fig, axes = plt.subplots(2, 2, figsize=(13, 8.2), dpi=160)
    fig.suptitle(
        "Training Dynamics: Vanilla GRPO (400 steps) vs DAPO + LATA + PRM-Lite (200 steps)",
        fontsize=13,
        fontweight="bold",
        y=0.98,
    )

    g_x = list(range(1, len(grpo_rows) + 1))
    d_x = list(range(1, len(dapo_rows) + 1))

    panels = [
        ("mean_reward", "Mean Trajectory Reward", axes[0, 0]),
        ("mean_f1", "Mean Token-F1 Score", axes[0, 1]),
        ("kl", "KL Divergence (Schulman Approx.)", axes[1, 0]),
        ("zero_variance_group_ratio", "Zero-Variance Group Ratio (Collapse Indicator)", axes[1, 1]),
    ]

    for key, title, ax in panels:
        g_y = [float(r.get(key, 0.0)) for r in grpo_rows]
        d_y = [float(r.get(key, 0.0)) for r in dapo_rows]

        ax.plot(g_x, g_y, color="#d62728", alpha=0.18, linewidth=0.9)
        ax.plot(g_x, _ema(g_y, 0.12), color="#d62728", linewidth=2.1, label="Vanilla GRPO (EMA)")

        ax.plot(d_x, d_y, color="#1f77b4", alpha=0.22, linewidth=0.9)
        ax.plot(d_x, _ema(d_y, 0.15), color="#1f77b4", linewidth=2.2, label="DAPO + LATA + PRM-Lite (EMA)")

        ax.set_title(title, fontsize=11, fontweight="bold")
        ax.set_xlabel("Training Step")
        ax.legend(loc="best", frameon=True, fontsize=9)

    plt.tight_layout(rect=[0, 0, 1, 0.95])
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path, bbox_inches="tight")
    plt.close(fig)


def plot_eval_comparison(eval_data: dict[str, dict[str, float]], out_path: Path) -> None:
    plt.rcParams.update({"font.size": 10, "axes.grid": True, "grid.alpha": 0.25})
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(13, 4.8), dpi=160)
    fig.suptitle(
        "Fixed HotpotQA Dev Set Evaluation (100 Questions, Pass@4)",
        fontsize=13,
        fontweight="bold",
        y=1.01,
    )

    models = ["BASE", "GRPO", "DAPO"]
    labels = ["Base\n(Qwen2.5-1.5B)", "Vanilla GRPO\n(step 400)", "DAPO + LATA\n(step 200)"]
    colors = ["#7f7f7f", "#d62728", "#1f77b4"]

    # Left panel: Accuracy & Reliability (EM, Token-F1, Pass@4)
    metrics_left = [("em", "EM"), ("token_f1", "Token-F1"), ("pass@4", "Pass@4")]
    x = list(range(len(metrics_left)))
    width = 0.25

    for idx, (m_key, m_label, color) in enumerate(zip(models, labels, colors)):
        vals = [eval_data[m_key][k] for k, _ in metrics_left]
        offsets = [xi + (idx - 1) * width for xi in x]
        bars = ax1.bar(offsets, vals, width=width, label=m_label, color=color, alpha=0.9)
        for b, v in zip(bars, vals):
            ax1.text(b.get_x() + b.get_width() / 2, v + 0.004, f"{v:.3f}", ha="center", va="bottom", fontsize=8.5)

    ax1.set_xticks(x)
    ax1.set_xticklabels([lbl for _, lbl in metrics_left], fontweight="bold")
    ax1.set_ylim(0, 0.23)
    ax1.set_ylabel("Score")
    ax1.set_title("Answer Accuracy & Pass@4", fontsize=11, fontweight="bold")
    ax1.legend(loc="upper left", fontsize=8.5)

    # Right panel: Behavioral Diagnosis (Format Rate vs Avg Tool Calls)
    x2 = list(range(len(models)))
    fmt_vals = [eval_data[m]["format_success_rate"] for m in models]
    tool_vals = [eval_data[m]["avg_tool_calls"] for m in models]

    w2 = 0.34
    b1 = ax2.bar([i - w2 / 2 for i in x2], fmt_vals, width=w2, color="#2ca02c", alpha=0.85, label="Format Success Rate")
    b2 = ax2.bar([i + w2 / 2 for i in x2], tool_vals, width=w2, color="#ff7f0e", alpha=0.85, label="Avg Tool Calls / Trajectory")

    for b, v in zip(b1, fmt_vals):
        ax2.text(b.get_x() + b.get_width() / 2, v + 0.03, f"{v:.2f}", ha="center", va="bottom", fontsize=8.5)
    for b, v in zip(b2, tool_vals):
        ax2.text(b.get_x() + b.get_width() / 2, v + 0.03, f"{v:.2f}", ha="center", va="bottom", fontsize=8.5)

    ax2.annotate(
        "Format-only shortcut\n(skips search: 0.01 calls)",
        xy=(1 + w2 / 2, 0.06),
        xytext=(1.18, 1.34),
        arrowprops=dict(arrowstyle="->", color="#d62728", lw=1.4),
        fontsize=8.5,
        color="#d62728",
        fontweight="bold",
        ha="center",
        bbox=dict(boxstyle="round,pad=0.25", fc="white", ec="#d62728", alpha=0.9),
    )

    ax2.set_xticks(x2)
    ax2.set_xticklabels(labels, fontweight="bold")
    ax2.set_ylim(0, 1.85)
    ax2.set_title("Behavior Diagnosis: Format Rate vs Tool Use", fontsize=11, fontweight="bold")
    ax2.legend(loc="upper right", fontsize=8.5)

    plt.tight_layout()
    fig.savefig(out_path, bbox_inches="tight")
    plt.close(fig)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--results-dir", type=str, default="results")
    parser.add_argument("--assets-dir", type=str, default="assets")
    args = parser.parse_args()

    res_dir = Path(args.results_dir)
    assets_dir = Path(args.assets_dir)

    grpo_rows = _load_jsonl(res_dir / "grpo_metrics.jsonl")
    dapo_rows = _load_jsonl(res_dir / "dapo_metrics.jsonl")
    eval_data = _parse_eval_summary(res_dir / "eval_summary.txt")

    plot_training_curves(grpo_rows, dapo_rows, assets_dir / "training_curves.png")
    plot_eval_comparison(eval_data, assets_dir / "eval_comparison.png")
    print("Generated:", assets_dir / "training_curves.png", "and", assets_dir / "eval_comparison.png")


if __name__ == "__main__":
    main()
