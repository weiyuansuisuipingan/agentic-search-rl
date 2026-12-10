"""Full DDP/LoRA checkpoint saving & resuming (weights, optimizer, scheduler, RNG)."""

from __future__ import annotations

from pathlib import Path
import random
from typing import Any


def save_training_checkpoint(
    output_dir: str | Path,
    step: int,
    epoch: int,
    model: Any,
    optimizer: Any,
    scheduler: Any,
    rank: int = 0,
) -> Path:
    """Save LoRA/model weights, optimizer, scheduler, step/epoch, and RNG states."""
    import numpy as np  # type: ignore
    import torch  # type: ignore

    ckpt_dir = Path(output_dir) / f"checkpoint-{step}"
    if rank == 0:
        ckpt_dir.mkdir(parents=True, exist_ok=True)
        unwrapped = model.module if hasattr(model, "module") else model
        if hasattr(unwrapped, "save_pretrained"):
            unwrapped.save_pretrained(ckpt_dir / "adapter")
        else:
            torch.save(unwrapped.state_dict(), ckpt_dir / "model.pt")

        state = {
            "step": step,
            "epoch": epoch,
            "optimizer": optimizer.state_dict(),
            "scheduler": scheduler.state_dict() if scheduler is not None else None,
            "rng_python": random.getstate(),
            "rng_numpy": np.random.get_state(),
            "rng_torch": torch.get_rng_state(),
            "rng_cuda": torch.cuda.get_rng_state_all() if torch.cuda.is_available() else None,
        }
        torch.save(state, ckpt_dir / "trainer_state.pt")

    if torch.distributed.is_available() and torch.distributed.is_initialized():
        torch.distributed.barrier()
    return ckpt_dir


def load_training_checkpoint(
    ckpt_dir: str | Path,
    model: Any,
    optimizer: Any,
    scheduler: Any = None,
) -> tuple[int, int]:
    """Restore model/LoRA weights, optimizer, scheduler, and RNG states. Returns (step, epoch)."""
    import numpy as np  # type: ignore
    import torch  # type: ignore

    ckpt_path = Path(ckpt_dir)
    unwrapped = model.module if hasattr(model, "module") else model

    adapter_dir = ckpt_path / "adapter"
    if adapter_dir.exists() and hasattr(unwrapped, "load_adapter"):
        unwrapped.load_adapter(str(adapter_dir), adapter_name="default")
    elif (ckpt_path / "model.pt").exists():
        unwrapped.load_state_dict(torch.load(ckpt_path / "model.pt", map_location="cpu"))

    state_file = ckpt_path / "trainer_state.pt"
    if not state_file.exists():
        return 0, 0

    state = torch.load(state_file, map_location="cpu", weights_only=False)
    optimizer.load_state_dict(state["optimizer"])
    if scheduler is not None and state.get("scheduler") is not None:
        scheduler.load_state_dict(state["scheduler"])

    random.setstate(state["rng_python"])
    np.random.set_state(state["rng_numpy"])
    torch.set_rng_state(state["rng_torch"])
    if torch.cuda.is_available() and state.get("rng_cuda") is not None:
        torch.cuda.set_rng_state_all(state["rng_cuda"])

    return int(state.get("step", 0)), int(state.get("epoch", 0))
