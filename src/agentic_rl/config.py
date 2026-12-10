"""Typed configuration dataclasses for SFT, Agentic RL, Environment, and Rewards."""

from __future__ import annotations

from dataclasses import dataclass, field, asdict
from pathlib import Path
from typing import Any
import json


@dataclass
class ModelConfig:
    model_name_or_path: str = "Qwen/Qwen2.5-1.5B-Instruct"
    use_lora: bool = True
    lora_r: int = 16
    lora_alpha: int = 32
    lora_dropout: float = 0.05
    lora_target_modules: list[str] = field(
        default_factory=lambda: ["q_proj", "k_proj", "v_proj", "o_proj"]
    )
    bf16: bool = True
    gradient_checkpointing: bool = True


@dataclass
class EnvConfig:
    corpus_path: str = "data/sample_corpus.jsonl"
    search_backend: str = "local"  # "local" | "serper" | "tavily"
    max_turns: int = 6
    top_k_search: int = 3
    max_doc_chars: int = 1200
    max_concurrency: int = 8
    tool_timeout_sec: float = 10.0


@dataclass
class RewardConfig:
    answer_weight: float = 1.0
    format_weight: float = 0.25
    evidence_weight: float = 0.35
    prm_lite_weight: float = 0.15
    duplicate_penalty: float = 0.15
    tool_cost_penalty: float = 0.03
    overlong_shaping: bool = True
    max_response_tokens: int = 2048
    overlong_buffer_tokens: int = 256


@dataclass
class AlgoConfig:
    algorithm: str = "dapo"  # "grpo" | "dapo"
    group_size: int = 4
    clip_low: float = 0.2
    clip_high: float = 0.28  # DAPO Clip-Higher (> clip_low)
    kl_coef: float = 0.01
    dynamic_sampling: bool = True
    token_level_loss: bool = True
    lata_length_norm: bool = True  # Length-Aware Trajectory Advantage (sqrt(L))
    entropy_coef: float = 0.0


@dataclass
class TrainConfig:
    seed: int = 42
    output_dir: str = "outputs/rl_run"
    data_path: str = "data/sample_qa.jsonl"
    eval_data_path: str = "data/sample_qa.jsonl"
    epochs: int = 2
    batch_size: int = 2
    grad_accum_steps: int = 2
    learning_rate: float = 1e-5
    weight_decay: float = 0.01
    max_grad_norm: float = 1.0
    warmup_ratio: float = 0.05
    max_new_tokens_per_turn: int = 256
    temperature: float = 0.8
    top_p: float = 0.95
    save_steps: int = 20
    eval_steps: int = 20
    log_steps: int = 1
    resume_from_checkpoint: str | None = None
    use_mock_model: bool = False


@dataclass
class ProjectConfig:
    model: ModelConfig = field(default_factory=ModelConfig)
    env: EnvConfig = field(default_factory=EnvConfig)
    reward: RewardConfig = field(default_factory=RewardConfig)
    algo: AlgoConfig = field(default_factory=AlgoConfig)
    train: TrainConfig = field(default_factory=TrainConfig)

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


def _merge_dataclass(cls: type, data: dict[str, Any] | None) -> Any:
    if not data:
        return cls()
    valid_keys = {f.name for f in cls.__dataclass_fields__.values()}
    filtered = {k: v for k, v in data.items() if k in valid_keys}
    return cls(**filtered)


def load_config(path: str | Path) -> ProjectConfig:
    """Load YAML (or JSON) config into ProjectConfig."""
    path = Path(path)
    text = path.read_text(encoding="utf-8")
    if path.suffix.lower() == ".json":
        raw = json.loads(text)
    else:
        import yaml  # type: ignore

        raw = yaml.safe_load(text) or {}

    return ProjectConfig(
        model=_merge_dataclass(ModelConfig, raw.get("model")),
        env=_merge_dataclass(EnvConfig, raw.get("env")),
        reward=_merge_dataclass(RewardConfig, raw.get("reward")),
        algo=_merge_dataclass(AlgoConfig, raw.get("algo")),
        train=_merge_dataclass(TrainConfig, raw.get("train")),
    )
