"""Streamlit cache wrappers around the pure loaders.

Caching is in-memory only. Each cache entry is keyed by a signature built from
the mtime and size of the underlying artefacts, so replacing an artefact
invalidates the entry without writing anything to disk.
"""

from __future__ import annotations

from datetime import datetime
from pathlib import Path

import pandas as pd
import streamlit as st

from ..config import (
    DIMENSIONS_CSV,
    EXPERIMENT_BY_KEY,
    EXPERIMENTS,
    QUEUE_LOG,
    SPLITS_CSV,
    TEST_FILES,
)
from .loader import (
    load_dashboard,
    load_predictions,
    load_resolution_profile,
    load_sample_grid,
    predictions_path,
)
from .models import DashboardData

_ARTEFACT_FILES = (
    "config_resolved.json",
    "model.json",
    "run_settings.json",
    "metrics.csv",
    "summary.json",
    "checkpoints/best.json",
    "env.json",
)


def _stamp(path: Path) -> tuple[str, int, int]:
    try:
        stat = path.stat()
    except OSError:
        return (str(path), -1, -1)
    return (str(path), int(stat.st_mtime_ns), int(stat.st_size))


def artifact_paths() -> list[Path]:
    paths: list[Path] = [SPLITS_CSV, QUEUE_LOG]
    for spec in EXPERIMENTS:
        for name in _ARTEFACT_FILES:
            paths.append(spec.run_path / name)
        for name in TEST_FILES:
            paths.append(spec.eval_path / name)
        paths.append(predictions_path(spec))
        paths.append(spec.monitor_path)
    return paths


def artifact_signature() -> tuple:
    return tuple(_stamp(path) for path in artifact_paths())


def latest_artifact_mtime() -> datetime:
    newest = 0.0
    for path in artifact_paths():
        try:
            newest = max(newest, path.stat().st_mtime)
        except OSError:
            continue
    return datetime.fromtimestamp(newest) if newest else datetime.now()


@st.cache_data(show_spinner="Reading recorded experiment artefacts…")
def _dashboard(signature: tuple) -> DashboardData:  # noqa: ARG001 - signature is the cache key
    return load_dashboard()


def dashboard_data() -> DashboardData:
    return _dashboard(artifact_signature())


@st.cache_data(show_spinner="Reading stored test predictions…")
def _predictions(key: str, signature: tuple) -> pd.DataFrame:  # noqa: ARG001
    data = dashboard_data()
    return load_predictions(EXPERIMENT_BY_KEY[key], data.tests[key])


def predictions(key: str) -> pd.DataFrame:
    return _predictions(key, artifact_signature())


@st.cache_data(show_spinner="Computing the image resolution profile…")
def _resolution_profile(signature: tuple) -> dict:  # noqa: ARG001
    return load_resolution_profile()


def resolution_profile() -> dict:
    return _resolution_profile((_stamp(DIMENSIONS_CSV),))


@st.cache_data(show_spinner=False)
def _sample_grid(signature: tuple) -> list[dict]:  # noqa: ARG001
    return load_sample_grid()


def sample_grid() -> list[dict]:
    config_path = EXPERIMENT_BY_KEY["E1"].run_path / "config_resolved.json"
    return _sample_grid((_stamp(SPLITS_CSV), _stamp(config_path)))


def clear_caches() -> None:
    st.cache_data.clear()


__all__ = [
    "artifact_signature",
    "dashboard_data",
    "predictions",
    "resolution_profile",
    "sample_grid",
    "latest_artifact_mtime",
    "clear_caches",
    "artifact_paths",
]
