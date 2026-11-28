"""Immutable data containers returned by the read-only loaders."""

from __future__ import annotations

from dataclasses import dataclass
from datetime import datetime
from pathlib import Path

import numpy as np
import pandas as pd

from ..config import ExperimentSpec


@dataclass(frozen=True)
class WallClock:
    """Wall-clock interval derived from recorded timestamps."""

    start: datetime
    end: datetime
    source: str

    @property
    def seconds(self) -> float:
        return max(0.0, (self.end - self.start).total_seconds())

    @property
    def start_text(self) -> str:
        return self.start.strftime("%Y-%m-%d %H:%M:%S")

    @property
    def end_text(self) -> str:
        return self.end.strftime("%Y-%m-%d %H:%M:%S")


@dataclass(frozen=True)
class RunData:
    """One official training run, exactly as recorded."""

    spec: ExperimentSpec
    metrics: pd.DataFrame
    summary: dict
    config: dict
    model_info: dict
    run_settings: dict
    best_checkpoint: dict
    monitor: pd.DataFrame | None
    wall_clock: WallClock | None
    monitor_note: str

    # ------------------------------------------------------------------ rows

    @property
    def epochs(self) -> int:
        return int(len(self.metrics))

    @property
    def best_epoch(self) -> int:
        return int(self.metrics.loc[self.metrics["val_loss"].idxmin(), "epoch"])

    def row_at(self, epoch: int) -> pd.Series:
        match = self.metrics.loc[self.metrics["epoch"] == epoch]
        if match.empty:  # pragma: no cover - guarded by loader validation
            raise KeyError(f"epoch {epoch} not present")
        return match.iloc[0]

    @property
    def best_row(self) -> pd.Series:
        return self.row_at(self.best_epoch)

    @property
    def final_row(self) -> pd.Series:
        return self.metrics.iloc[-1]

    # --------------------------------------------------------------- metrics

    @property
    def training_seconds(self) -> float:
        return float(self.metrics["epoch_secs"].sum())

    @property
    def mean_epoch_seconds(self) -> float:
        return float(self.metrics["epoch_secs"].mean())

    @property
    def median_epoch_seconds(self) -> float:
        return float(self.metrics["epoch_secs"].median())

    @property
    def max_epoch_seconds(self) -> float:
        return float(self.metrics["epoch_secs"].max())

    @property
    def min_epoch_seconds(self) -> float:
        return float(self.metrics["epoch_secs"].min())

    @property
    def max_epoch_number(self) -> int:
        idx = self.metrics["epoch_secs"].idxmax()
        return int(self.metrics.loc[idx, "epoch"])

    @property
    def mean_throughput(self) -> float:
        return float(self.metrics["train_img_s"].mean())

    @property
    def peak_temp_c(self) -> float | None:
        if "gpu_max_temp_c" not in self.metrics:
            return None
        value = self.metrics["gpu_max_temp_c"].max()
        return None if pd.isna(value) else float(value)

    @property
    def peak_reserved_mib(self) -> float | None:
        if "peak_reserved_mib" not in self.metrics:
            return None
        value = self.metrics["peak_reserved_mib"].max()
        return None if pd.isna(value) else float(value)

    @property
    def peak_alloc_mib(self) -> float | None:
        if "peak_alloc_mib" not in self.metrics:
            return None
        value = self.metrics["peak_alloc_mib"].max()
        return None if pd.isna(value) else float(value)

    @property
    def has_ram(self) -> bool:
        return "ram_used_gib" in self.metrics and self.metrics["ram_used_gib"].notna().any()

    @property
    def has_disk(self) -> bool:
        return "disk_free_gib" in self.metrics and self.metrics["disk_free_gib"].notna().any()

    @property
    def has_lr_backbone(self) -> bool:
        return "lr_backbone" in self.metrics and self.metrics["lr_backbone"].notna().any()

    @property
    def peak_ram_gib(self) -> float | None:
        if not self.has_ram:
            return None
        return float(self.metrics["ram_used_gib"].max())

    @property
    def min_disk_free_gib(self) -> float | None:
        if not self.has_disk:
            return None
        return float(self.metrics["disk_free_gib"].min())

    # ------------------------------------------------------- early stopping

    @property
    def early_stopping(self) -> dict:
        return self.config.get("train", {}).get("early_stopping", {}) or {}

    @property
    def patience(self) -> int | None:
        patience = self.early_stopping.get("patience")
        return None if patience is None else int(patience)

    @property
    def epochs_without_improvement(self) -> int:
        return int(self.final_row["epochs_without_improvement"])

    @property
    def stopped_early(self) -> bool:
        return bool(self.summary.get("stopped_early", False))

    @property
    def monitor_metric(self) -> str:
        return str(self.early_stopping.get("monitor", "val_loss"))

    @property
    def restore_best(self) -> bool:
        return bool(self.early_stopping.get("restore_best", False))

    @property
    def epochs_since_best(self) -> int:
        return int(self.epochs - self.best_epoch)


@dataclass(frozen=True)
class TestData:
    """Authoritative single-pass test evaluation for one experiment."""

    spec: ExperimentSpec
    raw: dict
    cm: np.ndarray
    class_names: tuple[str, ...]
    per_class: pd.DataFrame
    metrics: dict

    @property
    def epoch(self) -> int:
        return int(self.raw["checkpoint_epoch"])

    @property
    def n(self) -> int:
        return int(self.metrics["n"])

    @property
    def loss(self) -> float:
        return float(self.metrics["loss"])

    @property
    def top1(self) -> float:
        return float(self.metrics["top1"])

    @property
    def top5(self) -> float:
        return float(self.metrics["top5"])

    @property
    def macro_f1(self) -> float:
        return float(self.metrics["macro_f1"])

    @property
    def macro_precision(self) -> float:
        return float(self.metrics["macro_precision"])

    @property
    def macro_recall(self) -> float:
        return float(self.metrics["macro_recall"])

    @property
    def inference_seconds(self) -> float:
        return float(self.metrics.get("secs", float("nan")))

    @property
    def inference_img_s(self) -> float:
        return float(self.metrics.get("img_s", float("nan")))


@dataclass(frozen=True)
class DatasetSummary:
    """Split composition computed from ``data/splits/splits.csv``."""

    classes: tuple[str, ...]
    counts: dict[str, int]
    per_class: dict[str, dict[str, int]]
    source: Path

    @property
    def total(self) -> int:
        return int(sum(self.counts.values()))

    def class_count(self, split: str, class_name: str) -> int:
        return int(self.per_class.get(split, {}).get(class_name, 0))


@dataclass(frozen=True)
class DashboardData:
    """Everything the five pages need, loaded once and cached in memory."""

    runs: dict[str, RunData]
    tests: dict[str, TestData]
    dataset: DatasetSummary
    loaded_at: datetime

    @property
    def keys(self) -> tuple[str, ...]:
        return tuple(self.runs.keys())

    @property
    def selected_key(self) -> str:
        """Experiment with the lowest recorded best validation loss."""
        return min(self.runs, key=lambda k: float(self.runs[k].summary["best_val_loss"]))

    def run(self, key: str) -> RunData:
        return self.runs[key]

    def test(self, key: str) -> TestData:
        return self.tests[key]

    def best_epoch(self, key: str) -> int:
        return self.runs[key].best_epoch


def best_validation_key(runs: dict[str, RunData]) -> str:
    return min(runs, key=lambda k: float(runs[k].summary["best_val_loss"]))
