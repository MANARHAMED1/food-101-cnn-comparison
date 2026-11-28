"""Read-only loaders with schema and invariant validation.

Every file is opened in read mode. Nothing is written, cached on disk, repaired
or regenerated. A failure raises :class:`DashboardDataError` with the offending
path and a short reason, and the page renders the error instead of guessing.
"""

from __future__ import annotations

import csv
import json
import re
from datetime import datetime
from pathlib import Path

import numpy as np
import pandas as pd

from ..config import (
    DEFAULT_DATASET_ROOT,
    DIMENSIONS_CSV,
    EXPECTED_CONFIG_HASHES,
    EXPECTED_PER_CLASS,
    EXPERIMENT_BY_KEY,
    N_CLASSES,
    N_TEST,
    OPTIONAL_METRIC_COLUMNS,
    QUEUE_LOG,
    REQUIRED_METRIC_COLUMNS,
    RUN_FILES,
    SAMPLE_IMAGE_COUNT,
    SPLITS_CSV,
    TEST_FILES,
    ExperimentSpec,
)
from .errors import DashboardDataError, DashboardIntegrityError
from .metrics_ref import metrics_from_confusion
from .models import (
    DashboardData,
    DatasetSummary,
    RunData,
    TestData,
    WallClock,
)

_QUEUE_START = re.compile(r"STARTING\s+(?P<key>[A-Za-z0-9_]+)\s*$")
_QUEUE_FINISH = re.compile(r"(?P<key>[A-Za-z0-9_]+)\s+finished with exit code\s+(?P<code>-?\d+)")
_QUEUE_LINE = re.compile(r"^\[(?P<timestamp>[^\]]+)\]\s*(?P<message>.*)$")

_TIME_TOLERANCE = 1e-5
_METRIC_TOLERANCE = 1e-9


# --------------------------------------------------------------------------- #
# Low-level readers
# --------------------------------------------------------------------------- #


def require_file(path: Path, label: str | None = None) -> None:
    if not path.exists():
        raise DashboardDataError(path, f"missing {label or 'required file'}")
    if not path.is_file():
        raise DashboardDataError(path, f"{label or 'required path'} is not a file")


def read_json(path: Path) -> dict:
    require_file(path)
    try:
        with open(path, "r", encoding="utf-8") as handle:
            payload = json.load(handle)
    except json.JSONDecodeError as exc:
        raise DashboardDataError(path, f"invalid JSON: {exc}") from exc
    if not isinstance(payload, dict):
        raise DashboardDataError(path, "expected a JSON object")
    return payload


def _check_close(path: Path, label: str, actual: float, expected: float, tol: float) -> None:
    if actual is None or expected is None or not np.isfinite(actual) or not np.isfinite(expected):
        raise DashboardDataError(path, f"{label} is not finite")
    if abs(float(actual) - float(expected)) > tol:
        raise DashboardDataError(
            path,
            f"{label} mismatch: recorded {float(actual):.12g} vs expected {float(expected):.12g}",
        )


# --------------------------------------------------------------------------- #
# Queue log -> wall clock
# --------------------------------------------------------------------------- #


def read_queue_times(path: Path = QUEUE_LOG) -> dict[str, WallClock]:
    """Return wall-clock intervals recorded in the orchestration log."""
    if not path.exists():
        return {}
    starts: dict[str, datetime] = {}
    ends: dict[str, datetime] = {}
    with open(path, "r", encoding="utf-8", errors="replace") as handle:
        for line in handle:
            line = line.rstrip("\r\n")
            match = _QUEUE_LINE.match(line)
            if not match:
                continue
            try:
                stamp = datetime.fromisoformat(match.group("timestamp"))
            except ValueError:
                continue
            message = match.group("message")
            start = _QUEUE_START.search(message)
            if start:
                starts.setdefault(start.group("key"), stamp)
                continue
            finish = _QUEUE_FINISH.search(message)
            if finish:
                ends[finish.group("key")] = stamp
    clocks: dict[str, WallClock] = {}
    for key, begin in starts.items():
        end = ends.get(key)
        if end is None or end < begin:
            continue
        clocks[key] = WallClock(begin, end, "queue.log start/finish timestamps")
    return clocks


def _metadata_wall_clock(run_path: Path, env: dict, summary: dict) -> WallClock | None:
    start_raw = env.get("timestamp")
    thermal = summary.get("thermal") or {}
    last = thermal.get("last") or {}
    end_raw = last.get("timestamp")
    if not start_raw or not end_raw:
        return None
    try:
        start = datetime.fromisoformat(str(start_raw))
        end = datetime.fromisoformat(str(end_raw))
    except ValueError:
        return None
    if end < start:
        return None
    return WallClock(start, end, "run metadata (env start -> last thermal sample)")


# --------------------------------------------------------------------------- #
# Run metrics
# --------------------------------------------------------------------------- #


def read_metrics(run_path: Path) -> pd.DataFrame:
    path = run_path / "metrics.csv"
    require_file(path, "metrics.csv")
    try:
        frame = pd.read_csv(path)
    except Exception as exc:  # pandas raises several parser errors
        raise DashboardDataError(path, f"cannot parse metrics.csv: {exc}") from exc

    missing = [column for column in REQUIRED_METRIC_COLUMNS if column not in frame.columns]
    if missing:
        raise DashboardDataError(path, f"missing required columns: {', '.join(missing)}")
    if frame.empty:
        raise DashboardDataError(path, "metrics.csv has no epoch rows")

    for column in frame.columns:
        if column in ("epoch", "global_step", "improved", "epochs_without_improvement", "gpu_check_samples"):
            frame[column] = pd.to_numeric(frame[column], errors="coerce")
        elif column in REQUIRED_METRIC_COLUMNS or column in OPTIONAL_METRIC_COLUMNS:
            frame[column] = pd.to_numeric(frame[column], errors="coerce")

    if "lr_backbone" not in frame.columns:
        frame["lr_backbone"] = np.nan

    if frame["epoch"].isna().any() or frame["val_loss"].isna().any():
        raise DashboardDataError(path, "epoch or val_loss contains non-numeric values")

    frame["epoch"] = frame["epoch"].astype(int)
    expected_epochs = list(range(1, len(frame) + 1))
    if frame["epoch"].tolist() != expected_epochs:
        raise DashboardDataError(path, "epochs are not a strictly increasing 1..N sequence")

    if (frame["val_loss"] < 0).any():
        raise DashboardDataError(path, "negative validation loss recorded")

    improved = frame["improved"].dropna().astype(int)
    if not improved.isin([0, 1]).all():
        raise DashboardDataError(path, "improved flag must be 0 or 1")

    return frame


def _validate_metrics_against_summary(path: Path, metrics: pd.DataFrame, summary: dict) -> None:
    epochs_run = summary.get("epochs_run")
    if epochs_run is None or int(epochs_run) != len(metrics):
        raise DashboardDataError(
            path, f"summary epochs_run={epochs_run} does not match {len(metrics)} metric rows"
        )

    best = summary.get("best_val_loss")
    _check_close(path, "summary.best_val_loss vs min(val_loss)", float(best), float(metrics["val_loss"].min()), _TIME_TOLERANCE)

    history = summary.get("history") or []
    if len(history) != len(metrics):
        raise DashboardDataError(path, "summary.history length differs from metrics.csv")
    history_epochs = [int(row.get("epoch", -1)) for row in history]
    if history_epochs != metrics["epoch"].tolist():
        raise DashboardDataError(path, "summary.history epochs differ from metrics.csv")

    final_best = float(metrics.iloc[-1]["best_val_loss"])
    _check_close(path, "final cumulative best_val_loss", final_best, float(metrics["val_loss"].min()), _TIME_TOLERANCE)


def _validate_best_checkpoint(path: Path, metrics: pd.DataFrame, checkpoint: dict) -> None:
    best_epoch = int(metrics.loc[metrics["val_loss"].idxmin(), "epoch"])
    recorded_epoch = checkpoint.get("epoch")
    if recorded_epoch is None or int(recorded_epoch) != best_epoch:
        raise DashboardDataError(
            path,
            f"checkpoints/best.json epoch {recorded_epoch} is not the minimum-validation-loss epoch {best_epoch}",
        )
    _check_close(
        path,
        "checkpoints/best.json best_val_loss vs min(val_loss)",
        float(checkpoint.get("best_val_loss")),
        float(metrics["val_loss"].min()),
        _TIME_TOLERANCE,
    )


# --------------------------------------------------------------------------- #
# Monitor samples
# --------------------------------------------------------------------------- #


def load_monitor(spec: ExperimentSpec) -> tuple[pd.DataFrame | None, str]:
    path = spec.monitor_path
    if not path.exists():
        return None, "No high-frequency monitor file is present for this run."
    try:
        frame = pd.read_csv(path)
    except Exception as exc:
        raise DashboardDataError(path, f"cannot parse monitor CSV: {exc}") from exc
    if frame.empty:
        return None, "The high-frequency monitor file is empty."

    required = ("timestamp", "elapsed_s", "temperature_c", "utilization_pct")
    missing = [column for column in required if column not in frame.columns]
    if missing:
        raise DashboardDataError(path, f"monitor CSV missing columns: {', '.join(missing)}")

    frame["timestamp"] = pd.to_datetime(frame["timestamp"], errors="coerce")
    for column in frame.columns:
        if column != "timestamp":
            frame[column] = pd.to_numeric(frame[column], errors="coerce")

    if path.parent == spec.run_path:
        first = frame["timestamp"].min()
        last = frame["timestamp"].max()
        note = (
            "Partial coverage: samples run from "
            f"{first:%Y-%m-%d %H:%M:%S} to {last:%Y-%m-%d %H:%M:%S}; "
            "the start of this run was not monitored."
        )
    else:
        note = "Full-run coverage at roughly 2 s sampling."
    return frame, note


# --------------------------------------------------------------------------- #
# Run bundle
# --------------------------------------------------------------------------- #


def load_run(spec: ExperimentSpec, queue_times: dict[str, WallClock] | None = None) -> RunData:
    run_path = spec.run_path
    if not run_path.is_dir():
        raise DashboardDataError(run_path, "run directory not found")

    for name in RUN_FILES:
        require_file(run_path / name, name)
    require_file(run_path / "checkpoints" / "best.json", "checkpoints/best.json")

    config = read_json(run_path / "config_resolved.json")
    summary = read_json(run_path / "summary.json")
    model_info = read_json(run_path / "model.json")
    run_settings = read_json(run_path / "run_settings.json")
    best_checkpoint = read_json(run_path / "checkpoints" / "best.json")
    env = read_json(run_path / "env.json") if (run_path / "env.json").exists() else {}

    experiment = config.get("experiment") or {}
    if experiment.get("config_name") != spec.key:
        raise DashboardDataError(
            run_path / "config_resolved.json",
            f"config_name {experiment.get('config_name')!r} does not match registry key {spec.key!r}",
        )
    if experiment.get("official") is not True:
        raise DashboardDataError(run_path / "config_resolved.json", "run is not marked official")

    recorded_hash = str(config.get("_hash", ""))
    expected_hash = EXPECTED_CONFIG_HASHES.get(spec.key)
    if expected_hash and recorded_hash != expected_hash:
        raise DashboardIntegrityError(
            run_path / "config_resolved.json",
            f"config hash {recorded_hash[:12]}... does not match pinned hash {expected_hash[:12]}...",
        )

    metrics = read_metrics(run_path)
    _validate_metrics_against_summary(run_path, metrics, summary)
    _validate_best_checkpoint(run_path, metrics, best_checkpoint)

    params = model_info.get("params") or {}
    if not params.get("total"):
        raise DashboardDataError(run_path / "model.json", "parameter counts are missing")

    monitor, monitor_note = load_monitor(spec)

    clocks = queue_times if queue_times is not None else read_queue_times()
    wall_clock = clocks.get(spec.key) or _metadata_wall_clock(run_path, env, summary)

    return RunData(
        spec=spec,
        metrics=metrics,
        summary=summary,
        config=config,
        model_info=model_info,
        run_settings=run_settings,
        best_checkpoint=best_checkpoint,
        monitor=monitor,
        wall_clock=wall_clock,
        monitor_note=monitor_note,
    )


# --------------------------------------------------------------------------- #
# Test bundle
# --------------------------------------------------------------------------- #


def _load_confusion(eval_path: Path, payload: dict) -> np.ndarray:
    npy_path = eval_path / "eval_test.cm.npy"
    require_file(npy_path, "eval_test.cm.npy")
    try:
        cm = np.load(npy_path, allow_pickle=False)
    except Exception as exc:
        raise DashboardDataError(npy_path, f"cannot read confusion matrix: {exc}") from exc
    if cm.ndim != 2 or cm.shape != (N_CLASSES, N_CLASSES):
        raise DashboardDataError(npy_path, f"confusion matrix shape {cm.shape} != ({N_CLASSES}, {N_CLASSES})")
    if not np.issubdtype(cm.dtype, np.integer):
        raise DashboardDataError(npy_path, f"confusion matrix dtype {cm.dtype} is not integer")
    if int(cm.sum()) != N_TEST:
        raise DashboardDataError(npy_path, f"confusion matrix sums to {int(cm.sum())}, expected {N_TEST}")

    json_cm = np.asarray(payload.get("confusion_matrix"), dtype=np.int64)
    if json_cm.shape != cm.shape:
        raise DashboardDataError(eval_path / "eval_test.json", "JSON and .npy confusion matrix shapes differ")
    if not np.array_equal(json_cm, cm.astype(np.int64)):
        raise DashboardDataError(eval_path / "eval_test.json", "JSON and .npy confusion matrices differ")
    return cm.astype(np.int64)


def load_test(spec: ExperimentSpec, run: RunData, dataset: DatasetSummary) -> TestData:
    eval_path = spec.eval_path
    if not eval_path.is_dir():
        raise DashboardDataError(eval_path, "evaluation directory not found")
    for name in TEST_FILES:
        require_file(eval_path / name, name)

    payload = read_json(eval_path / "eval_test.json")
    if payload.get("split") != "test":
        raise DashboardDataError(eval_path / "eval_test.json", f"split is {payload.get('split')!r}, expected 'test'")

    metrics = payload.get("metrics") or {}
    for key in ("loss", "top1", "top5", "n", "macro_f1", "macro_precision", "macro_recall"):
        if key not in metrics:
            raise DashboardDataError(eval_path / "eval_test.json", f"metrics.{key} is missing")

    if int(metrics["n"]) != N_TEST:
        raise DashboardDataError(eval_path / "eval_test.json", f"n={metrics['n']} != {N_TEST}")

    eval_hash = str(payload.get("config_hash", ""))
    run_hash = str(run.config.get("_hash", ""))
    if eval_hash != run_hash:
        raise DashboardIntegrityError(
            eval_path / "eval_test.json",
            f"evaluation config_hash {eval_hash[:12]}... does not match run hash {run_hash[:12]}...",
        )

    if int(payload.get("checkpoint_epoch", -1)) != run.best_epoch:
        raise DashboardDataError(
            eval_path / "eval_test.json",
            f"checkpoint_epoch {payload.get('checkpoint_epoch')} is not the recorded best epoch {run.best_epoch}",
        )

    cm = _load_confusion(eval_path, payload)

    class_names = tuple(payload.get("class_names") or ())
    if len(class_names) != N_CLASSES:
        raise DashboardDataError(eval_path / "eval_test.json", f"{len(class_names)} class names, expected {N_CLASSES}")
    if class_names != dataset.classes:
        raise DashboardDataError(
            eval_path / "eval_test.json",
            "class_names order differs from data/splits/splits.csv label order",
        )

    recomputed = metrics_from_confusion(cm)

    for key in ("top1", "macro_f1", "macro_precision", "macro_recall"):
        _check_close(
            eval_path / "eval_test.json",
            f"metrics.{key} vs confusion-matrix recomputation",
            float(metrics[key]),
            float(recomputed[key]),
            _METRIC_TOLERANCE,
        )

    for key in ("per_class_precision", "per_class_recall", "per_class_f1", "per_class_support"):
        values = metrics.get(key)
        if not isinstance(values, list) or len(values) != N_CLASSES:
            raise DashboardDataError(eval_path / "eval_test.json", f"{key} must have {N_CLASSES} entries")
        reference = np.asarray(recomputed[key], dtype=np.float64)
        actual = np.asarray(values, dtype=np.float64)
        if not np.allclose(actual, reference, atol=_METRIC_TOLERANCE, rtol=0.0):
            raise DashboardDataError(eval_path / "eval_test.json", f"{key} disagrees with the confusion matrix")

    support = np.asarray(metrics["per_class_support"], dtype=np.int64)
    if int(support.sum()) != N_TEST:
        raise DashboardDataError(eval_path / "eval_test.json", "per-class support does not sum to the test size")
    if not np.array_equal(support, cm.sum(axis=1)):
        raise DashboardDataError(eval_path / "eval_test.json", "per-class support differs from confusion-matrix row sums")

    per_class = pd.DataFrame(
        {
            "class": list(class_names),
            "support": support,
            "precision": np.asarray(metrics["per_class_precision"], dtype=float),
            "recall": np.asarray(metrics["per_class_recall"], dtype=float),
            "f1": np.asarray(metrics["per_class_f1"], dtype=float),
        }
    )

    _check_close(
        eval_path / "eval_test.json",
        "checkpoint best_val_loss vs run summary",
        float(payload.get("best_val_loss", float("nan"))),
        float(run.summary["best_val_loss"]),
        _TIME_TOLERANCE,
    )

    return TestData(
        spec=spec,
        raw=payload,
        cm=cm,
        class_names=class_names,
        per_class=per_class,
        metrics=metrics,
    )


# --------------------------------------------------------------------------- #
# Predictions (loaded lazily for the descriptive confidence view)
# --------------------------------------------------------------------------- #


def predictions_path(spec: ExperimentSpec) -> Path:
    return spec.eval_path / "predictions_test.csv"


def load_predictions(spec: ExperimentSpec, test: TestData) -> pd.DataFrame:
    path = predictions_path(spec)
    require_file(path, "predictions_test.csv")
    try:
        frame = pd.read_csv(path)
    except Exception as exc:
        raise DashboardDataError(path, f"cannot parse predictions_test.csv: {exc}") from exc

    required = ("class", "label", "pred_label", "pred_class", "top1_prob", "top5_classes", "correct")
    missing = [column for column in required if column not in frame.columns]
    if missing:
        raise DashboardDataError(path, f"missing columns: {', '.join(missing)}")
    if len(frame) != test.n:
        raise DashboardDataError(path, f"{len(frame)} prediction rows, expected {test.n}")

    frame["label"] = pd.to_numeric(frame["label"], errors="coerce")
    frame["pred_label"] = pd.to_numeric(frame["pred_label"], errors="coerce")
    frame["top1_prob"] = pd.to_numeric(frame["top1_prob"], errors="coerce")
    frame["correct"] = pd.to_numeric(frame["correct"], errors="coerce")
    if frame[["label", "pred_label", "top1_prob", "correct"]].isna().any().any():
        raise DashboardDataError(path, "prediction columns contain non-numeric values")
    if not frame["top1_prob"].between(0.0, 1.0).all():
        raise DashboardDataError(path, "top1_prob outside [0, 1]")

    derived_correct = (frame["label"] == frame["pred_label"]).astype(int)
    if not np.array_equal(derived_correct.to_numpy(), frame["correct"].astype(int).to_numpy()):
        raise DashboardDataError(path, "correct flag disagrees with label == pred_label")

    top1 = float(frame["correct"].mean())
    _check_close(path, "Top-1 accuracy vs stored evaluation", top1, test.top1, _METRIC_TOLERANCE)

    class_to_label = {name: index for index, name in enumerate(test.class_names)}
    unknown = set(frame["pred_class"].unique()) - set(class_to_label)
    if unknown:
        raise DashboardDataError(path, f"unknown predicted classes: {sorted(unknown)[:3]}")

    top5_labels = frame["top5_classes"].fillna("").str.split("|")
    top5_hits = [
        any(class_to_label.get(name, -1) == label for name in names)
        for names, label in zip(top5_labels, frame["label"].astype(int))
    ]
    top5 = float(np.mean(top5_hits))
    _check_close(path, "Top-5 accuracy vs stored evaluation", top5, test.top5, 1e-9)

    return frame


# --------------------------------------------------------------------------- #
# Dataset summary
# --------------------------------------------------------------------------- #


def load_dataset_summary(path: Path = SPLITS_CSV) -> DatasetSummary:
    require_file(path, "data/splits/splits.csv")
    classes: dict[int, str] = {}
    counts: dict[str, int] = {}
    per_class: dict[str, dict[str, int]] = {}
    seen: set[str] = set()
    rows = 0

    try:
        with open(path, "r", encoding="utf-8", newline="") as handle:
            reader = csv.DictReader(handle)
            required = {"relpath", "class", "label", "split"}
            if reader.fieldnames is None or not required.issubset(set(reader.fieldnames)):
                raise DashboardDataError(path, "manifest header must contain relpath, class, label, split")
            for row in reader:
                rows += 1
                relpath = row["relpath"]
                if relpath in seen:
                    raise DashboardDataError(path, f"duplicate relpath: {relpath}")
                seen.add(relpath)
                label = int(row["label"])
                name = row["class"]
                split = row["split"]
                if split not in ("train", "val", "test"):
                    raise DashboardDataError(path, f"unexpected split {split!r}")
                classes.setdefault(label, name)
                if classes[label] != name:
                    raise DashboardDataError(path, f"label {label} maps to multiple class names")
                counts[split] = counts.get(split, 0) + 1
                per_class.setdefault(split, {})
                per_class[split][name] = per_class[split].get(name, 0) + 1
    except OSError as exc:
        raise DashboardDataError(path, f"cannot read manifest: {exc}") from exc

    if rows != 101_000:
        raise DashboardDataError(path, f"{rows} manifest rows, expected 101000")

    ordered_labels = sorted(classes)
    if ordered_labels != list(range(N_CLASSES)):
        raise DashboardDataError(path, "class labels are not contiguous 0..100")
    ordered_classes = tuple(classes[label] for label in ordered_labels)

    for split, expected_total in (("train", 68_175), ("val", 7_575), ("test", N_TEST)):
        if counts.get(split) != expected_total:
            raise DashboardDataError(path, f"{split} count {counts.get(split)} != {expected_total}")
        expected_each = EXPECTED_PER_CLASS[split]
        bad = {name: n for name, n in per_class[split].items() if n != expected_each}
        if bad:
            raise DashboardDataError(path, f"{split} is not balanced: {bad}")
        if len(per_class[split]) != N_CLASSES:
            raise DashboardDataError(path, f"{split} contains {len(per_class[split])} classes")

    return DatasetSummary(
        classes=ordered_classes,
        counts={split: int(counts[split]) for split in ("train", "val", "test")},
        per_class={split: dict(values) for split, values in per_class.items()},
        source=path,
    )


# --------------------------------------------------------------------------- #
# Optional descriptive artefacts
# --------------------------------------------------------------------------- #


def load_resolution_profile(path: Path = DIMENSIONS_CSV) -> dict:
    """Measured width/height profile from ``docs/dataset_dimensions.csv``."""
    if not path.exists():
        return {}
    try:
        frame = pd.read_csv(path, usecols=["width", "height", "ok"])
    except Exception as exc:
        raise DashboardDataError(path, f"cannot read dataset dimensions: {exc}") from exc
    frame = frame[(frame["ok"] == 1) & (frame["width"] > 0) & (frame["height"] > 0)]
    if frame.empty:
        return {}
    width = frame["width"].to_numpy(dtype=np.int32)
    height = frame["height"].to_numpy(dtype=np.int32)
    short_side = np.minimum(width, height)
    return {
        "n": int(len(frame)),
        "short_side": short_side,
        "aspect": width / height,
        "width_median": float(np.median(width)),
        "height_median": float(np.median(height)),
        "short_median": float(np.median(short_side)),
        "portrait_share": float(np.mean(height > width)),
        "below_300_share": float(np.mean(short_side < 300)),
        "min_short": int(short_side.min()),
        "max_short": int(short_side.max()),
    }


def load_sample_grid(limit: int = SAMPLE_IMAGE_COUNT) -> list[dict]:
    """One deterministic training-split image per sampled class.

    Only manifest rows with ``split == 'train'`` are selected. The function
    returns paths but never decodes an image; the view decides whether to render
    them.
    """
    require_file(SPLITS_CSV, "data/splits/splits.csv")
    root = DEFAULT_DATASET_ROOT
    config_path = EXPERIMENT_BY_KEY["E1"].run_path / "config_resolved.json"
    if config_path.exists():
        try:
            payload = read_json(config_path)
            root = Path(payload.get("data", {}).get("root", root))
        except (DashboardDataError, OSError, ValueError):
            pass

    first_train_image: dict[str, str] = {}
    with open(SPLITS_CSV, "r", encoding="utf-8", newline="") as handle:
        for row in csv.DictReader(handle):
            if row["split"] == "train" and row["class"] not in first_train_image:
                first_train_image[row["class"]] = row["relpath"]

    classes = sorted(first_train_image)
    if not classes:
        return []
    step = max(1, len(classes) // limit)
    chosen = classes[::step][:limit]
    items: list[dict] = []
    for name in chosen:
        relpath = first_train_image[name]
        absolute = root / relpath
        items.append(
            {
                "class": name,
                "relpath": relpath,
                "path": absolute,
                "exists": absolute.is_file(),
            }
        )
    return items


# --------------------------------------------------------------------------- #
# Aggregate load
# --------------------------------------------------------------------------- #


def load_dashboard(specs: tuple[ExperimentSpec, ...] | None = None) -> DashboardData:
    from ..config import EXPERIMENTS

    specs = specs or EXPERIMENTS
    dataset = load_dataset_summary()
    queue_times = read_queue_times()

    runs: dict[str, RunData] = {}
    for spec in specs:
        runs[spec.key] = load_run(spec, queue_times=queue_times)

    tests: dict[str, TestData] = {}
    for spec in specs:
        tests[spec.key] = load_test(spec, runs[spec.key], dataset)

    return DashboardData(runs=runs, tests=tests, dataset=dataset, loaded_at=datetime.now())
