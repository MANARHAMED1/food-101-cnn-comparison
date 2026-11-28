"""Canonical train/validation/test split manifest (Task 0.C reproduction).

The canonical manifest produced in Phase 0 lives in ``docs/splits.csv`` and is
never modified.  This module *reproduces* it deterministically from the official
Food-101 metadata and proves the reproduction is byte-identical, then writes the
Phase 1 working copy to ``data/splits/splits.csv`` (decision C2).

Reproduction procedure (identical to the Phase 0 script, seed 42):

1. ``classes = meta/classes.txt`` (file order defines the label index).
2. ``test``    = ids listed in ``meta/test.txt`` (25,250).
3. ``pool``    = ids listed in ``meta/train.txt`` (75,750).
4. For each class, in sorted order: sort the class ids, ``random.Random(42)``
   shuffles them, ``n_val = round(0.10 * n)``, first ``n_val`` go to ``val``,
   the rest to ``train``.
5. Rows are emitted for every id on disk, sorted by id, with
   ``relpath = images/<class>/<id>.jpg``.
"""

from __future__ import annotations

import csv
import hashlib
import os
import random
from pathlib import Path

SEED = 42
VAL_FRACTION = 0.10
EXPECTED_COUNTS = {"train": 68175, "val": 7575, "test": 25250}
EXPECTED_SHA256 = "3897ff22099fe5ec2af5dbaa47263574f2119727cb19029c4dd4b0517b288fe2"

#: Working copy of the split manifest written during Phase 1.
PROJECT_ROOT_DATA = Path(__file__).resolve().parents[3] / "data"


class SplitError(RuntimeError):
    pass


def _read_lines(path: Path) -> list[str]:
    with open(path, "r", encoding="utf-8") as f:
        return [line.strip() for line in f if line.strip()]


def build_manifest(dataset_root: str | Path, seed: int = SEED,
                   val_fraction: float = VAL_FRACTION) -> tuple[list[dict], list[str]]:
    """Rebuild the split manifest from the official metadata.

    Returns ``(rows, classes)`` where each row is
    ``{"relpath", "class", "label", "split"}``.
    """
    root = Path(dataset_root)
    images = root / "images"
    meta = root / "meta"

    classes = _read_lines(meta / "classes.txt")
    if len(classes) != 101 or len(set(classes)) != 101:
        raise SplitError(f"expected 101 unique classes, found {len(classes)}")
    label_of = {c: i for i, c in enumerate(classes)}

    official_train = _read_lines(meta / "train.txt")
    official_test = _read_lines(meta / "test.txt")

    # ids actually present on disk (class/stem), which is the authoritative set
    on_disk: set[str] = set()
    for cls in classes:
        folder = images / cls
        if not folder.is_dir():
            raise SplitError(f"missing class folder: {folder}")
        for name in os.listdir(folder):
            if name.lower().endswith(".jpg"):
                on_disk.add(f"{cls}/{Path(name).stem}")

    if not on_disk:
        raise SplitError(f"no images found under {images}")

    by_class: dict[str, list[str]] = {}
    for key in official_train:
        by_class.setdefault(key.split("/")[0], []).append(key)

    rng = random.Random(seed)
    train_ids: set[str] = set()
    val_ids: set[str] = set()
    for cls in sorted(by_class):
        ids = sorted(by_class[cls])
        rng.shuffle(ids)
        n_val = round(len(ids) * val_fraction)
        val_ids.update(ids[:n_val])
        train_ids.update(ids[n_val:])

    test_ids = set(official_test)
    if (train_ids | val_ids | test_ids) != on_disk:
        raise SplitError(
            "official lists and files on disk disagree: "
            f"{len(on_disk - (train_ids | val_ids | test_ids))} on disk only, "
            f"{len((train_ids | val_ids | test_ids) - on_disk)} listed only"
        )

    rows = []
    for key in sorted(on_disk):
        cls = key.split("/")[0]
        split = "train" if key in train_ids else ("val" if key in val_ids else "test")
        rows.append({"relpath": f"images/{key}.jpg", "class": cls,
                     "label": label_of[cls], "split": split})
    return rows, classes


def write_manifest(rows: list[dict], path: str | Path) -> str:
    """Write the manifest in the canonical CSV format; return its SHA-256."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", newline="", encoding="utf-8") as f:
        wr = csv.writer(f)
        wr.writerow(["relpath", "class", "label", "split"])
        for r in rows:
            wr.writerow([r["relpath"], r["class"], r["label"], r["split"]])
    return sha256_file(path)


def sha256_file(path: str | Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def verify_reproduction(rows: list[dict], canonical_csv: str | Path,
                        work_dir: str | Path | None = None) -> dict:
    """Compare the rebuilt manifest with the Phase 0 canonical file.

    The rebuild is written to ``work_dir`` (never next to the canonical file,
    which is protected) and removed afterwards.
    """
    canonical_csv = Path(canonical_csv)
    if work_dir is None:
        work_dir = PROJECT_ROOT_DATA / "splits"
    rebuilt_path = Path(work_dir) / "_rebuilt_check.csv"
    rebuilt_hash = write_manifest(rows, rebuilt_path)
    canonical_hash = sha256_file(canonical_csv)
    try:
        rebuilt_path.unlink()
    except OSError:
        pass
    counts = {"train": 0, "val": 0, "test": 0}
    for r in rows:
        counts[r["split"]] += 1
    return {
        "canonical_sha256": canonical_hash,
        "reproduced_sha256": rebuilt_hash,
        "byte_identical": rebuilt_hash == canonical_hash,
        "matches_phase0_constant": canonical_hash == EXPECTED_SHA256,
        "counts": counts,
        "counts_match_expected": counts == EXPECTED_COUNTS,
    }


def load_manifest(path: str | Path) -> tuple[list[dict], list[str]]:
    """Load a manifest CSV; return ``(rows, classes)`` ordered by label."""
    with open(path, "r", encoding="utf-8", newline="") as f:
        rows = list(csv.DictReader(f))
    if not rows:
        raise SplitError(f"empty manifest: {path}")
    for r in rows:
        r["label"] = int(r["label"])
    classes = [None] * (max(r["label"] for r in rows) + 1)
    for r in rows:
        classes[r["label"]] = r["class"]
    return rows, classes


def subset(rows: list[dict], split: str, limit: int | None = None) -> list[dict]:
    out = [r for r in rows if r["split"] == split]
    return out[:limit] if limit else out
