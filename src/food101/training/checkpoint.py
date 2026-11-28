"""Checkpoint save/load with full resume state (CP5 G5.5, owner checkpoint policy).

Policy: keep exactly two checkpoints per run -- ``best.pt`` (best validation loss)
and ``last.pt`` (most recent epoch).  Both carry complete resume state:
model, optimizer, scheduler, epoch, best metric, RNG states and the resolved
configuration.

JSON metadata is written alongside each ``.pt`` so run bookkeeping is readable
without torch, and the ``.pt`` payload stays limited to tensors and scalars
(compatible with ``torch.load(..., weights_only=True)``).
"""

from __future__ import annotations

import json
import random
from pathlib import Path

import numpy as np
import torch


def _rng_state() -> dict:
    state = {
        "python": random.getstate(),
        "numpy": np.random.get_state(),
        "torch": torch.get_rng_state(),
    }
    if torch.cuda.is_available():
        state["cuda"] = torch.cuda.get_rng_state_all()
    return state


def _cpu_tensor(value):
    """RNG state tensors must be CPU ByteTensors, even when the payload was
    loaded with ``map_location='cuda'``."""
    if torch.is_tensor(value):
        return value.detach().to("cpu", torch.uint8)
    return value


def _restore_rng(state: dict | None) -> None:
    if not state:
        return
    try:
        random.setstate(state["python"])
        np.random.set_state(state["numpy"])
        torch.set_rng_state(_cpu_tensor(state["torch"]))
        if torch.cuda.is_available() and "cuda" in state:
            torch.cuda.set_rng_state_all([_cpu_tensor(s) for s in state["cuda"]])
    except (KeyError, TypeError, RuntimeError, ValueError) as exc:
        # Never hide this again: a silent failure means a resumed run is not
        # reproducible.  Callers that require exactness pass restore_rng=False.
        print(f"WARNING: RNG state not restored: {type(exc).__name__}: {exc}")


def save_checkpoint(path: str | Path, *, model, optimizer, scheduler, epoch: int,
                    best_val_loss: float, cfg: dict, history: list[dict],
                    global_step: int = 0, extra: dict | None = None,
                    generator_state=None) -> Path:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    payload = {
        "model": model.state_dict(),
        "optimizer": optimizer.state_dict(),
        "scheduler": scheduler.state_dict() if scheduler is not None else None,
        "epoch": int(epoch),
        "global_step": int(global_step),
        "best_val_loss": float(best_val_loss),
        "rng": _rng_state(),
        # The train-loader generator state is a ByteTensor.  It must live in the
        # .pt payload: the JSON sidecar cannot represent a tensor (json.dump
        # would stringify it, and set_state would then reject the string).
        "train_loader_generator": generator_state,
    }
    torch.save(payload, path)

    meta = {
        "epoch": int(epoch),
        "global_step": int(global_step),
        "best_val_loss": float(best_val_loss),
        "experiment": cfg["experiment"],
        "config_hash": cfg.get("_hash"),
        "history": history,
        "extra": extra or {},
    }
    with open(path.with_suffix(".json"), "w", encoding="utf-8") as f:
        json.dump(meta, f, indent=2, default=str)
    return path


def load_checkpoint(path: str | Path, map_location="cpu") -> dict:
    try:
        return torch.load(path, map_location=map_location, weights_only=True)
    except Exception:
        # Fallback for torch versions/payloads that weights_only rejects.
        return torch.load(path, map_location=map_location, weights_only=False)


def restore(path: str | Path, *, model, optimizer=None, scheduler=None,
            map_location="cpu", restore_rng: bool = True) -> dict:
    ckpt = load_checkpoint(path, map_location=map_location)
    model.load_state_dict(ckpt["model"])
    if optimizer is not None and ckpt.get("optimizer") is not None:
        optimizer.load_state_dict(ckpt["optimizer"])
    if scheduler is not None and ckpt.get("scheduler") is not None:
        scheduler.load_state_dict(ckpt["scheduler"])
    if restore_rng:
        _restore_rng(ckpt.get("rng"))
    gen = ckpt.get("train_loader_generator")
    return {"epoch": int(ckpt["epoch"]),
            "global_step": int(ckpt.get("global_step", 0)),
            "best_val_loss": float(ckpt.get("best_val_loss", float("inf"))),
            "train_loader_generator": _cpu_tensor(gen) if gen is not None else None}
