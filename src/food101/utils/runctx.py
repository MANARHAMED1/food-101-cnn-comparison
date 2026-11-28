"""Run context: seeding, run directories, environment metadata, CSV logging."""

from __future__ import annotations

import json
import os
import platform
import random
import socket
import sys
import time
from pathlib import Path

import numpy as np
import torch


def seed_all(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)
    # 0.E/0.F ran with cudnn.benchmark=False; keep it for run-to-run comparability.
    torch.backends.cudnn.benchmark = False
    torch.backends.cudnn.deterministic = False


def env_metadata() -> dict:
    import torchvision
    meta = {
        "timestamp": time.strftime("%Y-%m-%dT%H:%M:%S"),
        "hostname": socket.gethostname(),
        "platform": platform.platform(),
        "python": sys.version.split()[0],
        "executable": sys.executable,
        "torch": torch.__version__,
        "torchvision": torchvision.__version__,
        "numpy": np.__version__,
        "cuda_available": torch.cuda.is_available(),
        "cuda_version": torch.version.cuda,
        "cudnn_version": torch.backends.cudnn.version(),
        "cudnn_benchmark": torch.backends.cudnn.benchmark,
        "cwd": os.getcwd(),
    }
    if torch.cuda.is_available():
        props = torch.cuda.get_device_properties(0)
        meta.update({
            "gpu_name": props.name,
            "gpu_total_memory_mib": round(props.total_memory / 2 ** 20, 1),
            "gpu_capability": f"{props.major}.{props.minor}",
            "gpu_count": torch.cuda.device_count(),
        })
    return meta


def write_json(path: str | Path, obj) -> None:
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", encoding="utf-8") as f:
        json.dump(obj, f, indent=2, default=str)


def create_run_dir(cfg: dict, outputs_root: str | Path) -> Path:
    exp = cfg["experiment"]
    stamp = time.strftime("%Y%m%d-%H%M%S")
    short = (cfg.get("_hash") or "nohash")[:8]
    name = f"{exp['id']}_{exp['mode']}_{exp['level']}_{stamp}_{short}"
    run_dir = Path(outputs_root) / name
    (run_dir / "checkpoints").mkdir(parents=True, exist_ok=False)
    return run_dir


class CsvLogger:
    """Append-only CSV with a fixed header derived from the first row."""

    def __init__(self, path: str | Path):
        self.path = Path(path)
        self.path.parent.mkdir(parents=True, exist_ok=True)
        self._fields: list[str] | None = None
        if self.path.exists():
            with open(self.path, "r", encoding="utf-8") as f:
                header = f.readline().strip()
            self._fields = header.split(",") if header else None

    def log(self, row: dict) -> None:
        if self._fields is None:
            self._fields = list(row.keys())
            with open(self.path, "w", encoding="utf-8", newline="") as f:
                f.write(",".join(self._fields) + "\n")
        with open(self.path, "a", encoding="utf-8", newline="") as f:
            f.write(",".join(str(row.get(k, "")) for k in self._fields) + "\n")


class Tee:
    """Write to stdout and to a log file simultaneously."""

    def __init__(self, path: str | Path):
        Path(path).parent.mkdir(parents=True, exist_ok=True)
        self.file = open(path, "a", encoding="utf-8")

    def __call__(self, message: str = "") -> None:
        print(message, flush=True)
        self.file.write(str(message) + "\n")
        self.file.flush()

    def close(self) -> None:
        self.file.close()
