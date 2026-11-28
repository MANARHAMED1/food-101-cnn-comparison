"""Numpy-only reference metrics shipped with the Food-101 project.

``src/food101/evaluation/metrics.py`` is documented as numpy-only, so it is
loaded directly from its file. Loading it this way avoids importing the
``food101`` package, whose ``data`` subpackage pulls in torch.
"""

from __future__ import annotations

import importlib.util
from types import ModuleType

from ..config import PROJECT_ROOT

_METRICS_PATH = PROJECT_ROOT / "src" / "food101" / "evaluation" / "metrics.py"


def _load_reference_module() -> ModuleType:
    spec = importlib.util.spec_from_file_location("_dashboard_food101_metrics", _METRICS_PATH)
    if spec is None or spec.loader is None:  # pragma: no cover - defensive
        raise ImportError(f"cannot load reference metrics from {_METRICS_PATH}")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


_MODULE = _load_reference_module()

metrics_from_confusion = _MODULE.metrics_from_confusion
confusion_matrix = _MODULE.confusion_matrix

__all__ = ["metrics_from_confusion", "confusion_matrix"]
