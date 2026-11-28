"""Read-only integrity helpers.

Used by the checkpoint panel, the verification tool and the test suite. Every
function only reads files.
"""

from __future__ import annotations

import hashlib
from pathlib import Path

from ..config import PROJECT_ROOT, RUNS_DIR
from .errors import DashboardDataError
from .loader import read_json
from .models import ExperimentSpec

PROTECTED_ROOTS = (
    PROJECT_ROOT / "outputs",
    PROJECT_ROOT / "docs",
    PROJECT_ROOT / "configs",
    PROJECT_ROOT / "data",
)

_SKIP_DIRS = {"__pycache__", ".pytest_cache"}
_SKIP_SUFFIXES = {".pyc", ".pyo"}


def sha256_file(path: Path, chunk_size: int = 1 << 20) -> str:
    digest = hashlib.sha256()
    with open(path, "rb") as handle:
        for chunk in iter(lambda: handle.read(chunk_size), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _iter_files(root: Path):
    for path in root.rglob("*"):
        if not path.is_file():
            continue
        if any(part in _SKIP_DIRS for part in path.parts):
            continue
        if path.suffix.lower() in _SKIP_SUFFIXES:
            continue
        yield path


def snapshot(roots: tuple[Path, ...] = PROTECTED_ROOTS) -> dict[str, dict]:
    """Hash every protected file. Keys are paths relative to the project root."""
    records: dict[str, dict] = {}
    for root in roots:
        if not root.exists():
            continue
        for path in _iter_files(root):
            stat = path.stat()
            records[str(path.relative_to(PROJECT_ROOT)).replace("\\", "/")] = {
                "size": int(stat.st_size),
                "mtime_ns": int(stat.st_mtime_ns),
                "sha256": sha256_file(path),
            }
    return records


def compare_snapshots(before: dict[str, dict], after: dict[str, dict]) -> dict[str, list[str]]:
    added = sorted(set(after) - set(before))
    removed = sorted(set(before) - set(after))
    changed = sorted(
        key for key in set(before) & set(after) if before[key]["sha256"] != after[key]["sha256"]
    )
    return {"added": added, "removed": removed, "changed": changed}


def snapshots_equal(before: dict[str, dict], after: dict[str, dict]) -> bool:
    diff = compare_snapshots(before, after)
    return not any(diff.values())


def recorded_integrity(spec: ExperimentSpec) -> dict:
    path = spec.eval_path / "integrity_after.json"
    if not path.exists():
        raise DashboardDataError(path, "recorded evaluation integrity file is missing")
    return read_json(path)


def checkpoint_hash_report(spec: ExperimentSpec) -> list[dict]:
    """Compare current checkpoint hashes with the recorded post-evaluation values."""
    recorded = recorded_integrity(spec)
    run_path = RUNS_DIR / spec.run_dir
    rows: list[dict] = []
    for label, filename, key in (
        ("best.pt", "checkpoints/best.pt", "best_sha256"),
        ("last.pt", "checkpoints/last.pt", "last_sha256"),
    ):
        path = run_path / filename
        expected = recorded.get(key)
        if not path.exists():
            rows.append({"file": label, "recorded": expected, "current": None, "match": False})
            continue
        current = sha256_file(path)
        rows.append(
            {
                "file": label,
                "recorded": expected,
                "current": current,
                "match": bool(expected == current),
            }
        )
    return rows
