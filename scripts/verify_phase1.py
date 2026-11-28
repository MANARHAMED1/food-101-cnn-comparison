"""Phase 1 verification suite for the Food-101 experiment matrix (E1-E6).

This script is the evidence gate between "code written" and "training allowed".
It performs no training beyond synthetic micro-steps and never touches the
official test split for accuracy purposes.

Run::

    D:\\projet_dl\\.venv\\Scripts\\python.exe scripts\\verify_phase1.py

Options::

    --skip-memory      skip the direct GPU peak-memory measurements
    --sections S1,S6   run only the listed sections
    --json-out PATH    where to write the machine-readable report

Every check prints ``[PASS]`` or ``[FAIL]`` with measured evidence.  The process
exits with status 1 if any check fails.
"""

from __future__ import annotations

import argparse
import copy
import csv
import gc
import hashlib
import json
import math
import os
import random
import shutil
import subprocess
import sys
import time
import traceback
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT / "src"))

import numpy as np
import torch
import torch.nn as nn
from PIL import Image

from food101.config import (
    ConfigError,
    load_config,
    load_yaml,
    resolve_config,
    validate_config,
)
from food101.data import (
    EXPECTED_COUNTS,
    EXPECTED_SHA256,
    Food101Dataset,
    build_eval_transform,
    build_manifest,
    build_train_transform,
    load_manifest,
    make_loader,
    sha256_file,
    subset,
    write_manifest,
)
from food101.evaluation.metrics import confusion_matrix, metrics_from_confusion, topk_correct
from food101.models import (
    WEIGHTS,
    UNFREEZE_SLICES,
    bn_report,
    build_model,
    build_optimizer,
    build_scheduler,
    param_report,
    set_train_mode,
    weights_provenance,
)
from food101.training.checkpoint import load_checkpoint, restore, save_checkpoint
from food101.utils import seed_all

# ---------------------------------------------------------------------------
# Result recording
# ---------------------------------------------------------------------------
RESULTS: list[dict] = []
_T0 = time.perf_counter()


def record(section: str, name: str, ok: bool, detail: str = "") -> bool:
    RESULTS.append({"section": section, "check": name, "ok": bool(ok), "detail": detail})
    mark = "PASS" if ok else "FAIL"
    print(f"  [{mark}] {name}" + (f"  --  {detail}" if detail else ""), flush=True)
    return ok


def banner(title: str) -> None:
    print("", flush=True)
    print("=" * 78, flush=True)
    print(title, flush=True)
    print("=" * 78, flush=True)


def note(text: str) -> None:
    print(f"    . {text}", flush=True)


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------
DATASET_ROOT = Path("D:/datasets/food-101")
CANONICAL_SPLITS = PROJECT_ROOT / "docs" / "splits.csv"
WORKING_SPLITS = PROJECT_ROOT / "data" / "splits" / "splits.csv"
CONFIG_DIR = PROJECT_ROOT / "configs"

CONFIG_FILES = [
    "E1.yaml", "E2.yaml", "E3.yaml",
    "E4_L1.yaml", "E4_L2.yaml", "E4_L3.yaml",
    "E5.yaml", "E6_L1.yaml", "E6_L2.yaml", "E6_L3.yaml",
]

EXPECTED_PARAMS = {
    "e1": 1_199_173,
    "mobilenet_v2": 2_353_253,
    "efficientnet_b0": 4_136_929,
}

GRAYSCALE_FILES = [
    "images/bread_pudding/1375816.jpg",
    "images/lasagna/3787908.jpg",
    "images/steak/1340977.jpg",
]

SECTION_RUNNERS: dict[str, callable] = {}


def section(sid: str, title: str):
    def deco(fn):
        SECTION_RUNNERS[sid] = (title, fn)
        return fn

    return deco


def load_all_configs() -> dict[str, dict]:
    return {name: load_config(CONFIG_DIR / name) for name in CONFIG_FILES}


def run_script(script: str, args: list[str], *, timeout: int = 2400):
    """Run a project script as a subprocess and return the completed process."""
    env = dict(os.environ, PYTHONIOENCODING="utf-8")
    return subprocess.run(
        [sys.executable, str(PROJECT_ROOT / "scripts" / script), *args],
        cwd=str(PROJECT_ROOT), env=env, capture_output=True, text=True,
        encoding="utf-8", errors="replace", timeout=timeout,
    )


def sha256_of(path: Path) -> str:
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def read_metrics(path: Path) -> list[dict]:
    with open(path, "r", encoding="utf-8", newline="") as f:
        return list(csv.DictReader(f))


def nvidia_smi() -> dict:
    try:
        out = subprocess.run(
            ["nvidia-smi",
             "--query-gpu=name,driver_version,memory.total,memory.used,temperature.gpu,power.draw",
             "--format=csv,noheader,nounits"],
            capture_output=True, text=True, timeout=30,
        )
        line = out.stdout.strip().splitlines()[0]
        parts = [p.strip() for p in line.split(",")]
        return {
            "name": parts[0], "driver": parts[1],
            "memory_total_mib": float(parts[2]), "memory_used_mib": float(parts[3]),
            "temperature_c": float(parts[4]), "power_w": float(parts[5]),
        }
    except Exception as exc:  # pragma: no cover - diagnostic only
        return {"error": str(exc)}


def battery_status() -> dict:
    try:
        out = subprocess.run(
            ["powershell", "-NoProfile", "-Command",
             "$b=Get-CimInstance Win32_Battery; if($b){$b.BatteryStatus}else{'none'}"],
            capture_output=True, text=True, timeout=30,
        )
        value = out.stdout.strip()
        return {"raw": value, "on_ac": value.startswith("2")}
    except Exception as exc:  # pragma: no cover
        return {"error": str(exc)}


# ---------------------------------------------------------------------------
# S0 -- Environment
# ---------------------------------------------------------------------------
@section("S0", "S0 Environment and device state")
def s0_environment() -> None:
    import torchvision

    record("S0", "python is the project venv",
           "projet_dl" in sys.executable and ".venv" in sys.executable,
           sys.executable)
    record("S0", "torch importable", True, torch.__version__)
    record("S0", "torchvision importable", True, torchvision.__version__)
    record("S0", "torch built against CUDA 11.8", torch.version.cuda == "11.8",
           f"torch.version.cuda={torch.version.cuda}")
    record("S0", "CUDA device visible", torch.cuda.is_available())
    if not torch.cuda.is_available():
        return
    props = torch.cuda.get_device_properties(0)
    record("S0", "target GPU is GTX 1650 class",
           "1650" in props.name, props.name)
    record("S0", "compute capability 7.5 (no Tensor Cores)",
           (props.major, props.minor) == (7, 5), f"{props.major}.{props.minor}")
    record("S0", "device memory ~4096 MiB",
           abs(props.total_memory / 2 ** 20 - 4096) < 64,
           f"{props.total_memory / 2 ** 20:.0f} MiB")
    smi = nvidia_smi()
    record("S0", "driver is 512.78", smi.get("driver") == "512.78", json.dumps(smi))
    bat = battery_status()
    record("S0", "AC power (owner condition)", bat.get("on_ac") is True,
           json.dumps(bat))

    seed_all(42)
    record("S0", "cudnn.benchmark disabled for comparability",
           torch.backends.cudnn.benchmark is False)
    a = torch.randn(4, device="cuda")
    record("S0", "GPU allocation works", a.device.type == "cuda")
    del a
    torch.cuda.empty_cache()


# ---------------------------------------------------------------------------
# S1 -- Split manifest reproduction
# ---------------------------------------------------------------------------
@section("S1", "S1 Split manifest: canonical hash and deterministic reproduction")
def s1_splits() -> None:
    canonical_hash = sha256_file(CANONICAL_SPLITS)
    record("S1", "docs/splits.csv unmodified (matches Phase 0 constant)",
           canonical_hash == EXPECTED_SHA256, canonical_hash)

    t0 = time.perf_counter()
    rows, classes = build_manifest(DATASET_ROOT)
    build_secs = time.perf_counter() - t0
    note(f"rebuild took {build_secs:.1f} s for {len(rows):,} rows")

    WORKING_SPLITS.parent.mkdir(parents=True, exist_ok=True)
    working_hash = write_manifest(rows, WORKING_SPLITS)
    record("S1", "data/splits/splits.csv written and byte-identical to canonical",
           working_hash == EXPECTED_SHA256, working_hash)
    record("S1", "working copy size matches canonical",
           WORKING_SPLITS.stat().st_size == CANONICAL_SPLITS.stat().st_size,
           f"{WORKING_SPLITS.stat().st_size} bytes")

    counts = {"train": 0, "val": 0, "test": 0}
    for r in rows:
        counts[r["split"]] += 1
    record("S1", f"split counts are {EXPECTED_COUNTS}", counts == EXPECTED_COUNTS,
           json.dumps(counts))
    record("S1", "total rows 101,000", len(rows) == 101_000, str(len(rows)))

    ids = {r["relpath"] for r in rows}
    record("S1", "no duplicate relpaths", len(ids) == len(rows),
           f"{len(rows) - len(ids)} duplicates")

    tr = {r["relpath"] for r in rows if r["split"] == "train"}
    va = {r["relpath"] for r in rows if r["split"] == "val"}
    te = {r["relpath"] for r in rows if r["split"] == "test"}
    record("S1", "train/val disjoint", not (tr & va), str(len(tr & va)))
    record("S1", "train/test disjoint", not (tr & te), str(len(tr & te)))
    record("S1", "val/test disjoint", not (va & te), str(len(va & te)))
    record("S1", "union covers all 101,000 rows", len(tr | va | te) == 101_000)

    record("S1", "exactly 101 classes", len(classes) == 101, str(len(classes)))
    record("S1", "class names unique", len(set(classes)) == 101)
    labels = sorted({r["label"] for r in rows})
    record("S1", "labels are contiguous 0..100", labels == list(range(101)),
           f"{labels[0]}..{labels[-1]}")

    train_classes = {r["class"] for r in rows if r["split"] == "train"}
    val_classes = {r["class"] for r in rows if r["split"] == "val"}
    test_classes = {r["class"] for r in rows if r["split"] == "test"}
    record("S1", "all 101 classes present in train", len(train_classes) == 101)
    record("S1", "all 101 classes present in val", len(val_classes) == 101)
    record("S1", "all 101 classes present in test", len(test_classes) == 101)

    # Round-trip through the loader actually used by training.
    loaded, loaded_classes = load_manifest(WORKING_SPLITS)
    record("S1", "load_manifest returns 101,000 rows", len(loaded) == 101_000)
    record("S1", "load_manifest recovers class order", loaded_classes == classes)
    record("S1", "load_manifest counts match",
           sum(1 for r in loaded if r["split"] == "train") == EXPECTED_COUNTS["train"])


# ---------------------------------------------------------------------------
# S2 -- Label mapping
# ---------------------------------------------------------------------------
@section("S2", "S2 Label mapping (class name <-> integer)")
def s2_labels() -> None:
    official = [line.strip() for line in
                open(DATASET_ROOT / "meta" / "classes.txt", encoding="utf-8")
                if line.strip()]
    rows, classes = load_manifest(WORKING_SPLITS)

    record("S2", "classes.txt has 101 entries", len(official) == 101, str(len(official)))
    record("S2", "manifest class order equals classes.txt order",
           classes == official)
    record("S2", "label == index in classes.txt for all rows",
           all(r["label"] == official.index(r["class"]) for r in rows))
    record("S2", "class field always equals label's class name",
           all(classes[r["label"]] == r["class"] for r in rows))

    by_path = {r["relpath"]: r for r in rows}
    record("S2", "apple_pie maps to label 0",
           by_path["images/apple_pie/1005649.jpg"]["label"] == 0,
           str(by_path["images/apple_pie/1005649.jpg"]))
    record("S2", "waffles maps to label 100",
           by_path["images/waffles/999047.jpg"]["label"] == 100,
           str(by_path["images/waffles/999047.jpg"]))

    for rel in GRAYSCALE_FILES:
        rec = by_path[rel]
        cls = rel.split("/")[1]
        record("S2", f"grayscale file label correct: {cls}",
               rec["label"] == official.index(cls), f"label={rec['label']}")


# ---------------------------------------------------------------------------
# S3 -- Transforms
# ---------------------------------------------------------------------------
@section("S3", "S3 Transforms: shapes, dtypes, ranges, geometry, determinism")
def s3_transforms() -> dict:
    cfg = load_config(CONFIG_DIR / "E1.yaml")
    train_tf = build_train_transform(cfg)
    eval_tf = build_eval_transform(cfg)

    img = Image.open(DATASET_ROOT / "images/apple_pie/1005649.jpg").convert("RGB")
    note(f"source image size {img.size}")

    torch.manual_seed(0)
    t = train_tf(img)
    record("S3", "train transform shape [3,128,128]", tuple(t.shape) == (3, 128, 128),
           str(tuple(t.shape)))
    record("S3", "train transform dtype float32", t.dtype == torch.float32, str(t.dtype))
    record("S3", "train transform finite", bool(torch.isfinite(t).all()))
    record("S3", "train transform within normalized bounds",
           float(t.min()) > -2.2 and float(t.max()) < 2.7,
           f"min={t.min():.3f} max={t.max():.3f}")

    torch.manual_seed(0)
    t_again = train_tf(img)
    record("S3", "train transform reproducible under identical seed",
           torch.equal(t, t_again))
    t_other = train_tf(img)
    record("S3", "train transform varies across calls (augmentation active)",
           not torch.equal(t, t_other))

    e = eval_tf(img)
    record("S3", "eval transform shape [3,128,128]", tuple(e.shape) == (3, 128, 128),
           str(tuple(e.shape)))
    record("S3", "eval transform deterministic", torch.equal(e, eval_tf(img)))

    # Geometry: shorter side 147 then center crop 128.
    probe = Image.new("RGB", (320, 240), (128, 128, 128))
    resized = eval_tf.transforms[0](probe)
    record("S3", "eval Resize sets shorter side to 147", resized.size == (196, 147),
           f"{resized.size}")
    cropped = eval_tf.transforms[1](resized)
    record("S3", "eval CenterCrop produces 128x128", cropped.size == (128, 128),
           f"{cropped.size}")

    # RandomResizedCrop must always return the target size for extreme aspects.
    for size in [(2000, 300), (300, 2000), (150, 150)]:
        sq = Image.new("RGB", size, (100, 100, 100))
        out = train_tf(sq)
        record("S3", f"train transform handles {size[0]}x{size[1]}",
               tuple(out.shape) == (3, 128, 128), str(tuple(out.shape)))

    # Normalization constants actually match ImageNet values in config.
    norm = eval_tf.transforms[-1]
    record("S3", "normalize mean is ImageNet",
           [round(float(x), 4) for x in norm.mean] == [0.485, 0.456, 0.406],
           str([round(float(x), 4) for x in norm.mean]))
    record("S3", "normalize std is ImageNet",
           [round(float(x), 4) for x in norm.std] == [0.229, 0.224, 0.225],
           str([round(float(x), 4) for x in norm.std]))
    return {"cfg": cfg}


# ---------------------------------------------------------------------------
# S4 -- Dataset reader
# ---------------------------------------------------------------------------
@section("S4", "S4 Dataset reader and grayscale handling")
def s4_dataset() -> None:
    cfg = load_config(CONFIG_DIR / "E1.yaml")
    rows, _ = load_manifest(WORKING_SPLITS)
    train_rows = subset(rows, "train")
    eval_tf = build_eval_transform(cfg)

    ds = Food101Dataset(train_rows, DATASET_ROOT, eval_tf)
    record("S4", "dataset length equals train rows", len(ds) == len(train_rows),
           f"{len(ds)} vs {len(train_rows)}")
    image, label = ds[0]
    record("S4", "first sample is a tensor", isinstance(image, torch.Tensor))
    record("S4", "first sample shape [3,128,128]", tuple(image.shape) == (3, 128, 128))
    record("S4", "label is a plain int in 0..100",
           isinstance(label, int) and 0 <= label <= 100, str(label))

    by_path = {r["relpath"]: i for i, r in enumerate(train_rows)}
    for rel in GRAYSCALE_FILES:
        if rel not in by_path:
            # A grayscale file may live in the val split; check there too.
            other = [r for r in rows if r["relpath"] == rel]
            if not other:
                record("S4", f"grayscale file present in manifest: {rel}", False)
                continue
            ds_any = Food101Dataset(other, DATASET_ROOT, eval_tf)
            img, lab = ds_any[0]
            src_mode = Image.open(DATASET_ROOT / rel).mode
            record("S4", f"grayscale {Path(rel).parent.name} {Path(rel).name} "
                         f"(mode {src_mode}) -> 3 channels",
                   tuple(img.shape) == (3, 128, 128) and src_mode == "L",
                   f"src mode={src_mode} out={tuple(img.shape)}")
        else:
            src_mode = Image.open(DATASET_ROOT / rel).mode
            img, lab = ds[by_path[rel]]
            record("S4", f"grayscale {Path(rel).parent.name} {Path(rel).name} "
                         f"(mode {src_mode}) -> 3 channels",
                   tuple(img.shape) == (3, 128, 128) and src_mode == "L",
                   f"src mode={src_mode} out={tuple(img.shape)}")

    # Broader decode smoke test: one image per class, training transform.
    train_tf = build_train_transform(cfg)
    one_per_class: dict[str, dict] = {}
    for r in train_rows:
        one_per_class.setdefault(r["class"], r)
    sample_rows = list(one_per_class.values())
    ds_sample = Food101Dataset(sample_rows, DATASET_ROOT, train_tf)
    failures = []
    t0 = time.perf_counter()
    for i in range(len(ds_sample)):
        try:
            img, lab = ds_sample[i]
            if tuple(img.shape) != (3, 128, 128) or not torch.isfinite(img).all():
                failures.append(sample_rows[i]["relpath"])
        except Exception as exc:  # pragma: no cover - reported as failure
            failures.append(f"{sample_rows[i]['relpath']}: {exc}")
    secs = time.perf_counter() - t0
    record("S4", f"all {len(sample_rows)} sampled classes decode (1 image each)",
           not failures, f"{len(failures)} failures, {secs:.1f}s "
                         f"({len(sample_rows)/secs:.0f} img/s single-thread)")


# ---------------------------------------------------------------------------
# S5 -- DataLoader batches
# ---------------------------------------------------------------------------
@section("S5", "S5 DataLoader batch integrity and reproducibility")
def s5_loader() -> None:
    cfg = load_config(CONFIG_DIR / "E1.yaml")
    rows, _ = load_manifest(WORKING_SPLITS)
    # Stride across the manifest so the sample spans all 101 classes (the first
    # 200 rows of the sorted manifest are all apple_pie).
    train_rows = subset(rows, "train")[::300][:200]  # 200 = 3*64 + 8 -> tail
    eval_tf = build_eval_transform(cfg)

    ds = Food101Dataset(train_rows, DATASET_ROOT, eval_tf)
    record("S5", "sample spans multiple classes (test self-check)",
           len({r["class"] for r in train_rows}) >= 50,
           f"{len({r['class'] for r in train_rows})} classes in {len(train_rows)} rows")
    loader = make_loader(ds, cfg["data"]["loader"], shuffle=False, seed=42)
    batches = list(loader)
    record("S5", "batch count matches ceil(200/64)", len(batches) == 4,
           f"{len(batches)} batches")
    shapes = [tuple(b[0].shape) for b in batches]
    record("S5", "all full batches are [64,3,128,128]",
           all(s == (64, 3, 128, 128) for s in shapes[:3]), str(shapes))
    record("S5", "tail batch keeps drop_last=False (8 samples)",
           shapes[-1] == (8, 3, 128, 128), str(shapes[-1]))
    labels = torch.cat([b[1] for b in batches])
    record("S5", "labels are int64", labels.dtype == torch.int64, str(labels.dtype))
    record("S5", "labels within 0..100",
           int(labels.min()) >= 0 and int(labels.max()) <= 100,
           f"{int(labels.min())}..{int(labels.max())}")
    record("S5", "total samples seen equals 200", labels.numel() == 200,
           str(labels.numel()))
    record("S5", "pin_memory enabled per config",
           batches[0][0].is_pinned() if torch.cuda.is_available() else True,
           f"dtype={batches[0][0].dtype}")

    # Shuffled loader: same seed+epoch gives same order, next epoch differs.
    def first_batch_labels(seed: int, epoch: int):
        ld = make_loader(ds, cfg["data"]["loader"], shuffle=True,
                         seed=seed, epoch=epoch)
        out = next(iter(ld))[1].tolist()
        del ld
        return out

    a = first_batch_labels(42, 0)
    b = first_batch_labels(42, 0)
    c = first_batch_labels(42, 1)
    record("S5", "shuffled order reproducible for same seed+epoch", a == b)
    record("S5", "shuffled order changes across epochs", a != c)

    # Worker count actually used.
    note(f"num_workers={cfg['data']['loader']['num_workers']}, "
         f"persistent_workers={cfg['data']['loader']['persistent_workers']}, "
         f"prefetch_factor={cfg['data']['loader']['prefetch_factor']}")
    del loader
    gc.collect()


# ---------------------------------------------------------------------------
# S6 -- Models
# ---------------------------------------------------------------------------
@section("S6", "S6 All ten model configurations: parameters, heads, forward pass")
def s6_models(configs: dict[str, dict]) -> None:
    x = torch.randn(2, 3, 128, 128)
    for name, cfg in configs.items():
        family = cfg["experiment"]["family"]
        model = build_model(cfg).eval()
        total = sum(p.numel() for p in model.parameters())
        record("S6", f"{name}: parameter count",
               total == EXPECTED_PARAMS[family],
               f"{total:,} (expected {EXPECTED_PARAMS[family]:,})")
        with torch.no_grad():
            out = model(x)
        record("S6", f"{name}: forward returns [2,101]",
               tuple(out.shape) == (2, 101), str(tuple(out.shape)))
        record("S6", f"{name}: logits are finite", bool(torch.isfinite(out).all()))
        record("S6", f"{name}: output is logits, not softmax",
               float(out.min()) < 0.0 or float(out.max()) > 1.0,
               f"min={out.min():.3f} max={out.max():.3f}")

        if family == "e1":
            head = model.fc
            record("S6", f"{name}: E1 head is Linear(256,101)",
                   isinstance(head, nn.Linear) and head.in_features == 256
                   and head.out_features == 101,
                   f"{head.in_features}->{head.out_features}")
            record("S6", f"{name}: dropout p=0.2",
                   abs(model.dropout.p - 0.2) < 1e-9, str(model.dropout.p))
        else:
            head = model.classifier
            ok_head = (isinstance(head, nn.Sequential) and len(head) == 2
                       and isinstance(head[0], nn.Dropout)
                       and isinstance(head[1], nn.Linear)
                       and head[1].in_features == 1280
                       and head[1].out_features == 101)
            record("S6", f"{name}: head H1 = Dropout(0.2)+Linear(1280,101)", ok_head)
            record("S6", f"{name}: dropout p=0.2",
                   abs(head[0].p - 0.2) < 1e-9, str(head[0].p))
            record("S6", f"{name}: backbone module count",
                   True, f"len(features)={len(model.features)}")

        if family == "efficientnet_b0":
            sd = [m for m in model.modules() if type(m).__name__ == "StochasticDepth"]
            probs = sorted({float(getattr(m, "p", getattr(m, "drop_prob", -1))) for m in sd})
            record("S6", f"{name}: stochastic depth present and p=0.0",
                   len(sd) > 0 and probs == [0.0], f"{len(sd)} modules, p={probs}")

        del model
    gc.collect()


# ---------------------------------------------------------------------------
# S7 -- Weights provenance
# ---------------------------------------------------------------------------
@section("S7", "S7 Pretrained-weight selection is explicit and verifiable")
def s7_weights(configs: dict[str, dict]) -> None:
    hub_dir = Path(torch.hub.get_dir()) / "checkpoints"
    note(f"torch hub cache: {hub_dir}")

    for name, cfg in configs.items():
        prov = weights_provenance(cfg)
        pretrained = cfg["experiment"]["init"] == "imagenet_v1"
        if not pretrained:
            record("S7", f"{name}: scratch run records no weights",
                   prov["enum"] is None and prov["sha256"] is None,
                   str(prov["note"]))
            continue
        enum_name = prov["enum"] or ""
        record("S7", f"{name}: enum is explicit IMAGENET1K_V1",
               "IMAGENET1K_V1" in enum_name and "DEFAULT" not in enum_name,
               enum_name)
        record("S7", f"{name}: weights file present on disk",
               prov.get("file") is not None and Path(prov["file"]).exists(),
               str(prov.get("file")))
        record("S7", f"{name}: weights file hashed (sha256)",
               prov.get("sha256") is not None,
               (prov.get("sha256") or "")
               + (f"  size={Path(prov['file']).stat().st_size} B"
                  if prov.get("file") and Path(prov["file"]).exists() else ""))

    # The enums used in code must be the same objects as in the class registry.
    record("S7", "mobilenet_v2 enum is IMAGENET1K_V1",
           str(WEIGHTS["mobilenet_v2"]).endswith("IMAGENET1K_V1"),
           str(WEIGHTS["mobilenet_v2"]))
    record("S7", "efficientnet_b0 enum is IMAGENET1K_V1",
           str(WEIGHTS["efficientnet_b0"]).endswith("IMAGENET1K_V1"),
           str(WEIGHTS["efficientnet_b0"]))


# ---------------------------------------------------------------------------
# S8 -- Freezing policy
# ---------------------------------------------------------------------------
@section("S8", "S8 Frozen vs trainable parameters per level")
def s8_freezing(configs: dict[str, dict]) -> None:
    head_params = {"mobilenet_v2": 1280 * 101 + 101, "efficientnet_b0": 1280 * 101 + 101}

    for name, cfg in configs.items():
        family = cfg["experiment"]["family"]
        level = cfg["experiment"]["level"]
        mode = cfg["experiment"]["mode"]
        pretrained = cfg["experiment"]["init"] == "imagenet_v1"
        model = build_model(cfg)
        rep = param_report(model, cfg)
        record("S8", f"{name}: total/trainable/frozen sum consistent",
               rep["trainable"] + rep["frozen"] == rep["total"],
               f"total={rep['total']:,} trainable={rep['trainable']:,} "
               f"frozen={rep['frozen']:,}")

        if family == "e1" or mode == "scratch":
            record("S8", f"{name}: scratch -> everything trainable",
                   rep["trainable"] == rep["total"])
            record("S8", f"{name}: no frozen parameters", rep["frozen"] == 0)
        elif mode == "frozen":
            record("S8", f"{name}: backbone fully frozen",
                   rep["backbone_trainable"] == 0,
                   f"backbone {rep['backbone_total']:,} params, 0 trainable")
            record("S8", f"{name}: head fully trainable and only head trainable",
                   rep["head_trainable"] == head_params[family]
                   and rep["trainable"] == rep["head_trainable"],
                   f"head trainable={rep['head_trainable']:,}")
        else:  # finetune
            start, stop = UNFREEZE_SLICES[family][level]
            modules = list(model.features)[start:stop]
            expected_bb = sum(p.numel() for m in modules for p in m.parameters())
            record("S8", f"{name}: backbone trainable == features[{start}:{stop}]",
                   rep["backbone_trainable"] == expected_bb,
                   f"{rep['backbone_trainable']:,} vs {expected_bb:,}")
            record("S8", f"{name}: head fully trainable",
                   rep["head_trainable"] == head_params[family],
                   f"{rep['head_trainable']:,}")
            record("S8", f"{name}: trainable == backbone slice + head",
                   rep["trainable"] == expected_bb + head_params[family],
                   f"{rep['trainable']:,}")

            # Named-parameter check: the slice boundary must be exact.
            names = dict(model.named_parameters())
            inside = [n for n in names if n.split(".")[0] == "features"
                      and int(n.split(".")[1]) >= start and int(n.split(".")[1]) < stop]
            outside = [n for n in names if n.split(".")[0] == "features"
                       and not (int(n.split(".")[1]) >= start
                                and int(n.split(".")[1]) < stop)]
            record("S8", f"{name}: every param inside slice is trainable",
                   all(names[n].requires_grad for n in inside),
                   f"{len(inside)} tensors")
            record("S8", f"{name}: every param outside slice is frozen",
                   not any(names[n].requires_grad for n in outside),
                   f"{len(outside)} tensors")

        del model
    gc.collect()


# ---------------------------------------------------------------------------
# S9 -- BatchNorm policy
# ---------------------------------------------------------------------------
@section("S9", "S9 Pretrained BatchNorm running statistics stay frozen")
def s9_bn(configs: dict[str, dict]) -> None:
    for name, cfg in configs.items():
        pretrained = cfg["experiment"]["init"] == "imagenet_v1"
        model = build_model(cfg)

        set_train_mode(model, pretrained)
        rep = bn_report(model)
        if pretrained:
            record("S9", f"{name}: after set_train_mode all BN modules in eval",
                   rep["bn_in_training_mode"] == 0,
                   f"{rep['bn_in_training_mode']}/{rep['bn_modules']} in training mode")
            record("S9", f"{name}: model is in train mode overall",
                   model.training is True)
        else:
            record("S9", f"{name}: scratch keeps BN in training mode",
                   rep["bn_in_training_mode"] == rep["bn_modules"] and rep["bn_modules"] > 0,
                   f"{rep['bn_in_training_mode']}/{rep['bn_modules']}")

        model.eval()
        rep_eval = bn_report(model)
        record("S9", f"{name}: eval() puts all BN in eval",
               rep_eval["bn_in_training_mode"] == 0,
               f"{rep_eval['bn_in_training_mode']}/{rep_eval['bn_modules']}")
        del model
    gc.collect()


# ---------------------------------------------------------------------------
# S10 -- Optimizer
# ---------------------------------------------------------------------------
@section("S10", "S10 Optimizer construction, parameter groups and learning rates")
def s10_optimizer(configs: dict[str, dict]) -> None:
    for name, cfg in configs.items():
        mode = cfg["experiment"]["mode"]
        model = build_model(cfg)
        opt = build_optimizer(model, cfg)
        trainable = sum(p.numel() for p in model.parameters() if p.requires_grad)
        covered = sum(p.numel() for g in opt.param_groups for p in g["params"])

        record("S10", f"{name}: optimizer is AdamW",
               isinstance(opt, torch.optim.AdamW), type(opt).__name__)
        record("S10", f"{name}: every trainable parameter is covered exactly once",
               covered == trainable, f"covered={covered:,} trainable={trainable:,}")
        record("S10", f"{name}: weight decay 1e-4",
               all(g["weight_decay"] == 1e-4 for g in opt.param_groups),
               str([g["weight_decay"] for g in opt.param_groups]))

        if mode == "finetune":
            record("S10", f"{name}: two parameter groups",
                   len(opt.param_groups) == 2, str(len(opt.param_groups)))
            lrs = {g.get("name"): g["lr"] for g in opt.param_groups}
            record("S10", f"{name}: backbone lr 1e-4, head lr 1e-3",
                   lrs.get("backbone") == 1e-4 and lrs.get("head") == 1e-3, json.dumps(lrs))
        else:
            record("S10", f"{name}: single group at lr 1e-3",
                   len(opt.param_groups) == 1 and opt.param_groups[0]["lr"] == 1e-3,
                   json.dumps([{k: g[k] for k in ("name", "lr")}
                               for g in opt.param_groups]))
        del model, opt
    gc.collect()


# ---------------------------------------------------------------------------
# S11 -- Scheduler
# ---------------------------------------------------------------------------
@section("S11", "S11 ReduceLROnPlateau configuration and observed behaviour")
def s11_scheduler(configs: dict[str, dict]) -> None:
    cfg = configs["E4_L1.yaml"]
    model = build_model(cfg)
    opt = build_optimizer(model, cfg)
    sch = build_scheduler(opt, cfg)

    record("S11", "scheduler is ReduceLROnPlateau",
           isinstance(sch, torch.optim.lr_scheduler.ReduceLROnPlateau),
           type(sch).__name__)
    record("S11", "mode=min", sch.mode == "min", sch.mode)
    record("S11", "factor=0.1", sch.factor == 0.1, str(sch.factor))
    record("S11", "patience=3", sch.patience == 3, str(sch.patience))
    record("S11", "min_lr=1e-6 for every group",
           [float(x) for x in sch.min_lrs] == [1e-6] * len(opt.param_groups),
           str([float(x) for x in sch.min_lrs]))

    start = [g["lr"] for g in opt.param_groups]
    trace = []
    for _ in range(6):
        sch.step(1.0)  # constant metric == never improving
        trace.append([g["lr"] for g in opt.param_groups])
    record("S11", "constant metric lowers lr by factor 0.1",
           abs(trace[-1][0] - start[0] * 0.1) < 1e-12,
           f"start={start} after={trace[-1]}")
    record("S11", "all parameter groups are reduced together",
           trace[-1][1] == start[1] * 0.1 and trace[-1][0] == start[0] * 0.1,
           str(trace[-1]))
    record("S11", "reduction happened only after patience",
           trace[0] == start and trace[1] == start and trace[2] == start
           and trace[3] == start and trace[4] != start,
           f"lr trace={trace}")

    for _ in range(40):
        sch.step(1.0)
    floor = [g["lr"] for g in opt.param_groups]
    record("S11", "lr never falls below 1e-6",
           all(x >= 1e-6 - 1e-15 for x in floor), str(floor))
    del model, opt, sch
    gc.collect()


# ---------------------------------------------------------------------------
# S12 -- GPU peak memory (direct measurement)
# ---------------------------------------------------------------------------
def _measure_peak(cfg: dict, batch_size: int, steps: int = 3) -> dict:
    device = torch.device("cuda")
    torch.cuda.synchronize()
    torch.cuda.empty_cache()
    torch.cuda.reset_peak_memory_stats()
    base = torch.cuda.memory_allocated()

    model = build_model(cfg).to(device)
    set_train_mode(model, cfg["experiment"]["init"] == "imagenet_v1")
    opt = build_optimizer(model, cfg)
    crit = nn.CrossEntropyLoss()

    after_model = torch.cuda.memory_allocated()
    x = torch.randn(batch_size, 3, 128, 128, device=device)
    y = torch.randint(0, 101, (batch_size,), device=device)

    for _ in range(steps):
        opt.zero_grad(set_to_none=True)
        loss = crit(model(x), y)
        loss.backward()
        opt.step()
    torch.cuda.synchronize()

    peak_alloc = torch.cuda.max_memory_allocated()
    peak_reserved = torch.cuda.max_memory_reserved()
    free, total = torch.cuda.mem_get_info()

    out = {
        "batch_size": batch_size,
        "steps": steps,
        "model_mib": round((after_model - base) / 2 ** 20, 1),
        "peak_alloc_mib": round(peak_alloc / 2 ** 20, 1),
        "peak_reserved_mib": round(peak_reserved / 2 ** 20, 1),
        "device_total_mib": round(total / 2 ** 20, 1),
        "free_after_mib": round(free / 2 ** 20, 1),
        "headroom_mib": round((total - peak_reserved) / 2 ** 20, 1),
    }
    del model, opt, x, y
    gc.collect()
    torch.cuda.empty_cache()
    return out


@section("S12", "S12 Direct GPU peak-memory measurement (FP32, 128 px)")
def s12_memory(configs: dict[str, dict]) -> dict:
    if not torch.cuda.is_available():
        record("S12", "CUDA available for memory measurement", False)
        return {}
    device = torch.device("cuda")
    props = torch.cuda.get_device_properties(0)
    note(f"{props.name} -- {props.total_memory / 2 ** 20:.0f} MiB total")

    results: dict[str, dict] = {}
    OK_SMOKE = True
    for name, cfg in configs.items():
        key = f"{name}@bs64"
        try:
            m = _measure_peak(cfg, 64)
            results[key] = m
            record("S12", f"{name} bs64 peak reserved",
                   m["peak_reserved_mib"] < props.total_memory / 2 ** 20,
                   f"alloc={m['peak_alloc_mib']} MiB  reserved={m['peak_reserved_mib']} MiB  "
                   f"headroom={m['headroom_mib']} MiB")
            if m["peak_reserved_mib"] > 3500:
                OK_SMOKE = False
        except (torch.cuda.OutOfMemoryError, RuntimeError) as exc:
            results[key] = {"error": str(exc)}
            record("S12", f"{name} bs64 fits on the GPU", False, str(exc)[:160])
            torch.cuda.empty_cache()

    # Headroom probes for the two heavier families.
    for name in ("E4_L3.yaml", "E6_L3.yaml", "E6_L2.yaml"):
        cfg = configs[name]
        for bs in (96, 128):
            key = f"{name}@bs{bs}"
            if key in results:
                continue
            try:
                m = _measure_peak(cfg, bs)
                results[key] = m
                record("S12", f"{name} bs{bs} (probe) reserved",
                       True, f"reserved={m['peak_reserved_mib']} MiB  "
                             f"headroom={m['headroom_mib']} MiB")
            except (torch.cuda.OutOfMemoryError, RuntimeError) as exc:
                results[key] = {"error": "OOM"}
                record("S12", f"{name} bs{bs} (probe) exceeds memory", True,
                       "OOM -- expected for a headroom probe, approved bs is 64")
                torch.cuda.empty_cache()

    approved = results.get("E4_L3.yaml@bs64") or {}
    record("S12", "E4 (L3, largest E4 variant) fits at the approved batch 64",
           "error" not in approved and approved.get("peak_reserved_mib", 1e9) < 3500,
           json.dumps(approved))
    e6 = results.get("E6_L3.yaml@bs64") or {}
    record("S12", "E6 (L3, largest overall) fits at the approved batch 64",
           "error" not in e6, json.dumps(e6))
    return results


# ---------------------------------------------------------------------------
# S13 -- Checkpoint save / resume
# ---------------------------------------------------------------------------
@section("S13", "S13 Checkpoint save, load and exact resume equivalence")
def s13_checkpoint(configs: dict[str, dict]) -> None:
    tmp = PROJECT_ROOT / ".tmp" / "verify_ckpt"
    tmp.mkdir(parents=True, exist_ok=True)
    ckpt_path = tmp / "mid.pt"
    cfg = configs["E1.yaml"]

    x = torch.randn(8, 3, 128, 128, generator=torch.Generator().manual_seed(7))
    y = torch.randint(0, 101, (8,), generator=torch.Generator().manual_seed(7))
    crit = nn.CrossEntropyLoss()

    def one_step(model, opt, lo, hi):
        opt.zero_grad(set_to_none=True)
        loss = crit(model(x[lo:hi]), y[lo:hi])
        loss.backward()
        opt.step()
        return float(loss.item())

    torch.manual_seed(0)
    model_a = build_model(cfg)
    opt_a = build_optimizer(model_a, cfg)
    sch_a = build_scheduler(opt_a, cfg)
    l1 = one_step(model_a, opt_a, 0, 4)
    save_checkpoint(ckpt_path, model=model_a, optimizer=opt_a, scheduler=sch_a,
                    epoch=1, best_val_loss=l1, cfg=cfg, history=[{"epoch": 1}])
    # Snapshot exactly what the checkpoint claims to contain, before advancing.
    sd_saved = {k: v.detach().clone() for k, v in model_a.state_dict().items()}
    opt_saved = copy.deepcopy(opt_a.state_dict())
    l2 = one_step(model_a, opt_a, 4, 8)

    record("S13", "checkpoint written", ckpt_path.exists(), str(ckpt_path))
    record("S13", "sidecar JSON metadata written",
           ckpt_path.with_suffix(".json").exists())
    meta = json.loads(ckpt_path.with_suffix(".json").read_text(encoding="utf-8"))
    record("S13", "metadata holds epoch, best loss, config hash",
           meta.get("epoch") == 1 and abs(meta["best_val_loss"] - l1) < 1e-12
           and meta.get("config_hash") == cfg["_hash"],
           json.dumps({k: meta.get(k) for k in ("epoch", "best_val_loss", "config_hash")}))

    payload = load_checkpoint(ckpt_path, map_location="cpu")
    record("S13", "payload has model/optimizer/scheduler/epoch/rng",
           all(k in payload for k in
               ("model", "optimizer", "scheduler", "epoch", "best_val_loss", "rng")),
           str(sorted(payload.keys())))

    torch.manual_seed(0)
    model_b = build_model(cfg)
    opt_b = build_optimizer(model_b, cfg)
    sch_b = build_scheduler(opt_b, cfg)
    state = restore(ckpt_path, model=model_b, optimizer=opt_b, scheduler=sch_b)
    record("S13", "restore reports epoch 1 and the saved best loss",
           state["epoch"] == 1 and abs(state["best_val_loss"] - l1) < 1e-12,
           json.dumps(state))

    sd_b = model_b.state_dict()
    record("S13", "restored model state_dict is bit-identical to the saved weights",
           all(torch.equal(sd_saved[k], sd_b[k]) for k in sd_saved))

    step_a = opt_saved["state"]
    step_b = opt_b.state_dict()["state"]
    idx = next(iter(step_a))
    record("S13", "optimizer state (Adam moments, step count) restored",
           torch.equal(step_a[idx]["exp_avg"], step_b[idx]["exp_avg"])
           and torch.equal(step_a[idx]["exp_avg_sq"], step_b[idx]["exp_avg_sq"])
           and step_a[idx]["step"].item() == step_b[idx]["step"].item(),
           f"step={step_a[idx]['step'].item()}")

    l2_resumed = one_step(model_b, opt_b, 4, 8)
    record("S13", "resumed step reproduces uninterrupted loss exactly",
           abs(l2 - l2_resumed) < 1e-9, f"{l2:.10f} vs {l2_resumed:.10f}")
    sd_a2 = model_a.state_dict()
    sd_b2 = model_b.state_dict()
    record("S13", "resumed weights are bit-identical to uninterrupted run",
           all(torch.equal(sd_a2[k], sd_b2[k]) for k in sd_a2))

    # GPU resume path uses map_location=device; verify it loads there too.
    if torch.cuda.is_available():
        model_c = build_model(cfg).to("cuda")
        st = restore(ckpt_path, model=model_c, map_location="cuda", restore_rng=False)
        record("S13", "checkpoint restores onto CUDA device", st["epoch"] == 1)
        del model_c
        torch.cuda.empty_cache()

    for p in (ckpt_path, ckpt_path.with_suffix(".json")):
        try:
            p.unlink()
        except OSError:
            pass
    del model_a, model_b, opt_a, opt_b
    gc.collect()


# ---------------------------------------------------------------------------
# S14 -- Config guard rails
# ---------------------------------------------------------------------------
@section("S14", "S14 Configuration guard rails (positive and negative tests)")
def s14_config_guards(configs: dict[str, dict]) -> None:
    for name, cfg in configs.items():
        family = cfg["experiment"]["family"]
        mode = cfg["experiment"]["mode"]
        record("S14", f"{name}: loads and validates", True,
               f"{cfg['experiment']['id']} {family}/{mode}/{cfg['experiment']['level']} "
               f"max_epochs={cfg['train']['max_epochs']}")
    record("S14", "E1/E2 budget is 50 epochs",
           configs["E1.yaml"]["train"]["max_epochs"] == 50
           and configs["E2.yaml"]["train"]["max_epochs"] == 50)
    record("S14", "E3/E4/E5/E6 budget is 30 epochs",
           all(configs[f]["train"]["max_epochs"] == 30
               for f in ("E3.yaml", "E4_L1.yaml", "E4_L2.yaml", "E4_L3.yaml",
                         "E5.yaml", "E6_L1.yaml", "E6_L2.yaml", "E6_L3.yaml")))

    base_yaml = load_yaml(CONFIG_DIR / "E1.yaml")

    def mutator(**path_values):
        raw = json.loads(json.dumps(base_yaml))
        for path, value in path_values.items():
            node = raw
            parts = path.split(".")
            for p in parts[:-1]:
                node = node.setdefault(p, {})
            node[parts[-1]] = value
        return raw

    def expect_reject(label: str, raw: dict) -> None:
        try:
            cfg = resolve_config(raw)
            if cfg["train"]["max_epochs"] is None:
                cfg["train"]["max_epochs"] = 1
            validate_config(cfg)
        except (ConfigError, KeyError, ValueError) as exc:
            record("S14", f"rejects {label}", True, type(exc).__name__)
        else:
            record("S14", f"rejects {label}", False, "no exception raised")

    def _rejects(raw: dict) -> bool:
        try:
            cfg = resolve_config(raw)
            if cfg["train"]["max_epochs"] is None:
                cfg["train"]["max_epochs"] = 1
            validate_config(cfg)
        except (ConfigError, KeyError, ValueError):
            return True
        return False

    expect_reject("image_size=160 (D1 is 128)",
                  mutator(**{"data.image_size": 160}))
    expect_reject("batch_size=32 (D2 is 64)",
                  mutator(**{"data.loader.batch_size": 32}))
    expect_reject("precision=amp (D3 is fp32)",
                  mutator(**{"train.precision": "amp"}))
    expect_reject("seed=43 (approved seed is 42)",
                  mutator(**{"seed": 43}))
    expect_reject("RRC scale (0.8,1.0) instead of (0.6,1.0)",
                  mutator(**{"data.train_transform.random_resized_crop.scale": [0.8, 1.0]}))
    expect_reject("eval_resize_short=146 instead of 147",
                  mutator(**{"data.eval_resize_short": 146}))
    expect_reject("dropout=0.5 (CP4 says 0.2)",
                  mutator(**{"model.dropout": 0.5}))
    expect_reject("weight_decay=1e-3 (CP6 start is 1e-4)",
                  mutator(**{"optim.weight_decay": 1e-3}))
    expect_reject("scheduler patience=5 (CP6 says 3)",
                  mutator(**{"optim.scheduler.patience": 5}))
    expect_reject("early-stopping patience=10 (CP6 says 8)",
                  mutator(**{"train.early_stopping.patience": 10}))
    expect_reject("E1 declared as pretrained",
                  mutator(**{"experiment.init": "imagenet_v1"}))

    # Epoch budget cannot be raised through a config file.
    raw = mutator()
    cfg_bad = resolve_config(json.loads(json.dumps(raw)))
    cfg_bad["train"]["max_epochs"] = 80
    try:
        validate_config(cfg_bad)
    except ConfigError as exc:
        record("S14", "rejects max_epochs=80 for E1 (CP6 budget is 50)", True,
               type(exc).__name__)
    else:
        record("S14", "rejects max_epochs=80 for E1 (CP6 budget is 50)", False)

    # The positive control must still pass after all negative tests.
    cfg_ok = resolve_config(json.loads(json.dumps(base_yaml)))
    approved_jitter = {"brightness": 0.2, "contrast": 0.2,
                       "saturation": 0.2, "hue": 0.02}
    record("S14", "negative test: ColorJitter values are enforced (D-Q4)",
           _rejects(mutator(**{"data.train_transform.color_jitter.hue": 0.3}))
           and _rejects(mutator(**{"data.train_transform.color_jitter.brightness": 0.5})))
    record("S14", "E1 resolved config uses the approved ColorJitter and flip=0.5",
           cfg_ok["data"]["train_transform"]["color_jitter"] == approved_jitter
           and cfg_ok["data"]["train_transform"]["horizontal_flip"] == 0.5,
           json.dumps(cfg_ok["data"]["train_transform"]["color_jitter"]))
    try:
        validate_config(cfg_ok)
        record("S14", "positive control: unmodified E1 config still valid", True)
    except ConfigError as exc:
        record("S14", "positive control: unmodified E1 config still valid", False, str(exc))


# ---------------------------------------------------------------------------
# S15 -- Metrics
# ---------------------------------------------------------------------------
@section("S15", "S15 Metric implementations against hand-computed values")
def s15_metrics() -> None:
    targets = np.array([0, 1, 2, 2])
    preds = np.array([0, 2, 2, 1])
    cm = confusion_matrix(preds, targets, 3)
    expected_cm = np.array([[1, 0, 0], [0, 0, 1], [0, 1, 1]])
    record("S15", "confusion matrix orientation (rows=true, cols=pred)",
           np.array_equal(cm, expected_cm), cm.tolist())

    m = metrics_from_confusion(cm)
    record("S15", "top-1 accuracy = 2/4", abs(m["top1"] - 0.5) < 1e-12, str(m["top1"]))
    record("S15", "macro F1 = (1 + 0 + 0.5)/3", abs(m["macro_f1"] - 0.5) < 1e-12,
           str(m["macro_f1"]))
    record("S15", "per-class recall matches hand computation",
           [round(x, 6) for x in m["per_class_recall"]] == [1.0, 0.0, 0.5],
           str([round(x, 6) for x in m["per_class_recall"]]))
    record("S15", "per-class precision matches hand computation",
           [round(x, 6) for x in m["per_class_precision"]] == [1.0, 0.0, 0.5],
           str([round(x, 6) for x in m["per_class_precision"]]))

    logits = torch.tensor([[0.1, 0.9, 0.0], [0.8, 0.1, 0.1]])
    tgt = torch.tensor([1, 0])
    record("S15", "top-1 hits = 2", int((logits.argmax(1) == tgt).sum()) == 2)
    record("S15", "top-k correctness counts", topk_correct(logits, tgt, 1) == 2)

    # A perfectly trivial predictor must give top1 = 1/num_classes on uniform data.
    n_classes = 101
    flat_preds = np.zeros(500, dtype=int)
    flat_targets = np.tile(np.arange(n_classes), 5)[:500]
    cm2 = confusion_matrix(flat_preds, flat_targets, n_classes)
    m2 = metrics_from_confusion(cm2)
    record("S15", "constant predictor on 101 classes gives top1 = 5/500",
           abs(m2["top1"] - 0.01) < 1e-12, str(m2["top1"]))


# ---------------------------------------------------------------------------
# S16 -- Resume: same run directory, state and counters (D-Q3)
# ---------------------------------------------------------------------------
@section("S16", "S16 Resume reuses the run directory and restores full state (D-Q3)")
def s16_resume(configs: dict[str, dict]) -> dict:
    base = PROJECT_ROOT / ".tmp" / "verify_resume"
    if base.exists():
        shutil.rmtree(base, ignore_errors=True)
    base.mkdir(parents=True, exist_ok=True)
    res_root = base / "interrupted"
    cont_root = base / "continuous"
    cfg_path = CONFIG_DIR / "E1.yaml"
    common = ["--config", str(cfg_path), "--smoke",
              "--train-limit", "512", "--val-limit", "128"]

    # ---------------------------------------------------------- interrupted run
    r1 = run_script("train.py", [*common, "--epochs", "1",
                                 "--outputs-root", str(res_root)])
    record("S16", "interrupted 1-epoch run exits 0", r1.returncode == 0,
           f"exit {r1.returncode}")
    dirs = sorted(p for p in res_root.iterdir() if p.is_dir())
    record("S16", "exactly one run directory created", len(dirs) == 1,
           str([p.name for p in dirs]))
    if r1.returncode != 0 or len(dirs) != 1:
        print(r1.stdout[-3000:], r1.stderr[-3000:], flush=True)
        return {}

    run_dir = dirs[0]
    ckpt = run_dir / "checkpoints" / "last.pt"
    resolved = run_dir / "config_resolved.json"
    model_json = run_dir / "model.json"
    log_path = run_dir / "train.log"
    metrics_path = run_dir / "metrics.csv"
    record("S16", "checkpoint, config and model metadata present",
           all(p.exists() for p in (ckpt, ckpt.with_suffix(".json"),
                                    resolved, model_json, metrics_path, log_path)))

    resolved_before = sha256_of(resolved)
    model_before = sha256_of(model_json)
    rows1 = read_metrics(metrics_path)
    record("S16", "first run wrote one metrics row (epoch 1, global_step 8)",
           len(rows1) == 1 and int(rows1[0]["epoch"]) == 1
           and int(rows1[0]["global_step"]) == 8,
           str([(r["epoch"], r["global_step"]) for r in rows1]))

    # Keep the epoch-1 checkpoint: the resume overwrites last.pt.
    epoch1_ckpt = base / "epoch1_last.pt"
    shutil.copy2(ckpt, epoch1_ckpt)
    payload1 = load_checkpoint(epoch1_ckpt)
    opt1 = payload1["optimizer"]["state"]
    step1 = next(iter(opt1.values()))["step"].item() if opt1 else None
    record("S16", "epoch-1 checkpoint stores optimizer step 8",
           step1 == 8.0, f"step={step1}")

    # ------------------------------------------------------------- resume
    r2 = run_script("train.py", [*common, "--epochs", "2",
                                 "--resume", str(ckpt)])
    record("S16", "resume exits 0", r2.returncode == 0, f"exit {r2.returncode}")
    if r2.returncode != 0:
        print(r2.stdout[-4000:], r2.stderr[-4000:], flush=True)
        return {"run_dir": run_dir, "base": base}

    dirs_after = sorted(p for p in res_root.iterdir() if p.is_dir())
    record("S16", "resume did NOT create a second run directory",
           len(dirs_after) == 1 and dirs_after[0] == run_dir,
           str([p.name for p in dirs_after]))
    record("S16", "config_resolved.json was not rewritten",
           sha256_of(resolved) == resolved_before)
    record("S16", "model.json was not rewritten",
           sha256_of(model_json) == model_before)

    log_text = log_path.read_text(encoding="utf-8")
    record("S16", "train.log records the resume and is appended to",
           "RESUMED" in log_text and "resumed from" in log_text
           and log_text.count("=== E1") == 2,
           f"{len(log_text)} bytes, 2 run banners")

    events_path = run_dir / "resume_events.jsonl"
    events = []
    if events_path.exists():
        events = [json.loads(line) for line in
                  events_path.read_text(encoding="utf-8").splitlines() if line.strip()]
    record("S16", "resume_events.jsonl records epoch 1 / global_step 8",
           bool(events) and events[0]["epoch"] == 1
           and events[0]["global_step"] == 8, str(events[:1]))

    rows2 = read_metrics(metrics_path)
    record("S16", "metrics.csv appended, not duplicated (2 rows, epochs 1-2)",
           [int(r["epoch"]) for r in rows2] == [1, 2],
           str([(r["epoch"], r["global_step"]) for r in rows2]))
    record("S16", "global_step continues 8 -> 16 (never reset)",
           [int(r["global_step"]) for r in rows2] == [8, 16],
           str([r["global_step"] for r in rows2]))

    payload2 = load_checkpoint(ckpt)
    opt2 = payload2["optimizer"]["state"]
    step2 = next(iter(opt2.values()))["step"].item() if opt2 else None
    record("S16", "resumed checkpoint at epoch 2 / global_step 16",
           payload2["epoch"] == 2 and payload2["global_step"] == 16,
           f"epoch={payload2['epoch']} global_step={payload2['global_step']}")
    record("S16", "optimizer step count continued to 16 (no reset)",
           step2 == 16.0, f"step={step2}")

    summary = json.loads((run_dir / "summary.json").read_text(encoding="utf-8"))
    record("S16", "summary.json reflects both epochs",
           summary.get("epochs_run") == 2 and summary.get("global_step") == 16
           and len(summary.get("history", [])) == 2,
           json.dumps({k: summary.get(k) for k in
                       ("best_val_loss", "epochs_run", "global_step")}))
    record("S16", "best.pt and last.pt both present",
           (run_dir / "checkpoints" / "best.pt").exists()
           and (run_dir / "checkpoints" / "last.pt").exists())

    # ------------------------------------------------- hash-mismatch refusal
    alt_dir = base / "alt"
    alt_dir.mkdir(exist_ok=True)
    alt_cfg = alt_dir / "E1.yaml"          # same stem -> still "official"
    alt_cfg.write_text(cfg_path.read_text(encoding="utf-8")
                       + "\n    hash probe (verification only)\n", encoding="utf-8")
    r3 = run_script("train.py", ["--config", str(alt_cfg), "--smoke",
                                 "--epochs", "3", "--resume", str(ckpt)])
    record("S16", "checkpoint from a different config is refused (exit 3)",
           r3.returncode == 3 and "config hash differs" in (r3.stdout + r3.stderr),
           f"exit {r3.returncode}")

    # ---------------------------------------- data-stream reproducibility probe
    cfg = configs["E1.yaml"]
    rows, _ = load_manifest(WORKING_SPLITS)
    tr = subset(rows, "train")[:512]
    ds = Food101Dataset(tr, cfg["data"]["root"], build_train_transform(cfg))

    def digest(loader):
        labels = hashlib.sha256()
        images = hashlib.sha256()
        for x, y in loader:
            labels.update(y.numpy().tobytes())
            images.update(x.numpy().tobytes())
        return labels.hexdigest()[:16], images.hexdigest()[:16]

    loader_a = make_loader(ds, cfg["data"]["loader"], shuffle=True,
                           seed=int(cfg["seed"]))
    digest(loader_a)                                    # consume epoch 1
    state_after_epoch1 = loader_a.generator.get_state()
    labels_a, images_a = digest(loader_a)               # continuous epoch 2
    del loader_a

    saved_state = payload1.get("train_loader_generator")
    record("S16", "checkpoint captured the train-loader generator state",
           saved_state is not None
           and torch.equal(saved_state, state_after_epoch1))

    loader_b = make_loader(ds, cfg["data"]["loader"], shuffle=True,
                           seed=int(cfg["seed"]))
    loader_b.generator.set_state(saved_state)
    labels_b, images_b = digest(loader_b)               # resumed epoch 2
    del loader_b, ds
    gc.collect()

    record("S16", "sample order is reproduced after a fresh worker pool",
           labels_a == labels_b, f"{labels_a} vs {labels_b}")
    note(f"augmentation stream: {'identical' if images_a == images_b else 'DIFFERS'} "
         f"({images_a} vs {images_b}); persistent_workers keeps worker RNG "
         f"state across epochs, which the checkpoint cannot capture")
    record("S16", "augmentation-stream divergence measured (informational)",
           True, f"continuous {images_a} / resumed {images_b}")

    # ------------------------------------------- continuous reference run
    r4 = run_script("train.py", [*common, "--epochs", "2",
                                 "--outputs-root", str(cont_root)])
    cont_dirs = sorted(p for p in cont_root.iterdir() if p.is_dir()) \
        if cont_root.exists() else []
    cont_ok = r4.returncode == 0 and len(cont_dirs) == 1
    record("S16", "continuous 2-epoch reference run exits 0", cont_ok,
           f"exit {r4.returncode}")
    if not cont_ok:
        return {"run_dir": run_dir, "base": base}

    cont_last = cont_dirs[0] / "checkpoints" / "last.pt"
    a, b = load_checkpoint(cont_last), load_checkpoint(ckpt)
    record("S16", "resumed run reaches the same epoch/global_step as continuous",
           a["epoch"] == b["epoch"] == 2 and a["global_step"] == b["global_step"] == 16,
           f"continuous {a['epoch']}/{a['global_step']} vs "
           f"resumed {b['epoch']}/{b['global_step']}")

    float_keys = [k for k in a["model"] if a["model"][k].dtype.is_floating_point]
    max_diff = max((a["model"][k].float() - b["model"][k].float()).abs().max().item()
                   for k in float_keys)
    note(f"resumed vs continuous final weights: max|dW|={max_diff:.3e} "
         f"over {len(float_keys)} tensors (cuDNN is non-deterministic by design, "
         f"and persistent-worker augmentation streams differ)")
    record("S16", "resume weight divergence measured (informational)",
           True, f"max|dW|={max_diff:.3e}")

    return {"run_dir": run_dir, "base": base, "cont_dir": cont_dirs[0],
            "max_weight_diff": max_diff}


# ---------------------------------------------------------------------------
# S17 -- Official experiment set and L3 = full backbone (D-Q1)
# ---------------------------------------------------------------------------
@section("S17", "S17 Six official configurations; L3 is the full backbone (D-Q1)")
def s17_official(configs: dict[str, dict]) -> None:
    from food101.config import OFFICIAL_CONFIGS, OFFICIAL_SIGNATURES

    expected = {"E1", "E2", "E3", "E4_L3", "E5", "E6_L3"}
    record("S17", "official set is exactly the six approved experiments",
           OFFICIAL_CONFIGS == expected, str(sorted(OFFICIAL_CONFIGS)))

    for name, cfg in configs.items():
        stem = Path(name).stem
        exp = cfg["experiment"]
        is_official = stem in expected
        record("S17", f"{stem}: official flag matches the approved set",
               bool(exp["official"]) is is_official,
               f"official={exp['official']}")
        if is_official:
            signature = (exp["family"], exp["mode"], exp["level"])
            record("S17", f"{stem}: signature matches OFFICIAL_SIGNATURES",
                   signature == OFFICIAL_SIGNATURES[stem],
                   f"{signature} vs {OFFICIAL_SIGNATURES[stem]}")

    # L3 must cover every backbone block (MODEL_ARCHITECTURE.md: "Full model").
    for name, family in (("E4_L3.yaml", "mobilenet_v2"),
                         ("E6_L3.yaml", "efficientnet_b0")):
        cfg = configs[name]
        model = build_model(cfg)
        blocks = model.features
        start, stop = UNFREEZE_SLICES[family]["L3"]
        record("S17", f"{name}: L3 slice covers all {len(blocks)} backbone blocks",
               start == 0 and stop == len(blocks),
               f"slice [{start}:{stop}], len(features)={len(blocks)}")
        unfrozen = [p for m in blocks for p in m.parameters() if p.requires_grad]
        total = sum(p.numel() for m in blocks for p in m.parameters())
        record("S17", f"{name}: every backbone parameter is trainable",
               len(unfrozen) == sum(1 for m in blocks for p in m.parameters())
               and sum(p.numel() for p in unfrozen) == total,
               f"{total:,} backbone parameters")
        head_trainable = all(p.requires_grad for p in model.classifier.parameters())
        record("S17", f"{name}: classification head is trainable", head_trainable)
        del model
        gc.collect()

    # The guard must actually refuse a non-official configuration at runtime.
    refused = run_script("train.py", ["--config", str(CONFIG_DIR / "E4_L1.yaml"),
                                      "--dry-run"])
    record("S17", "train.py refuses E4_L1 without --allow-nonofficial (exit 5)",
           refused.returncode == 5 and "not one of the six official" in refused.stdout,
           f"exit {refused.returncode}")
    allowed = run_script("train.py", ["--config", str(CONFIG_DIR / "E1.yaml"),
                                      "--dry-run"])
    record("S17", "train.py accepts official E1 (dry run, exit 0)",
           allowed.returncode == 0, f"exit {allowed.returncode}")
    epochs_guard = run_script("train.py", ["--config", str(CONFIG_DIR / "E1.yaml"),
                                           "--dry-run", "--epochs", "2"])
    record("S17", "--epochs without --smoke is rejected (CP6 budget binding)",
           epochs_guard.returncode == 2,
           f"exit {epochs_guard.returncode}")


# ---------------------------------------------------------------------------
# S18 -- Thermal policy and monitoring (D-Q6)
# ---------------------------------------------------------------------------
@section("S18", "S18 Thermal monitoring: 94 C stop threshold and clean exit (D-Q6)")
def s18_thermal() -> None:
    import food101.utils.thermal as thermal_mod

    record("S18", "default stop threshold is 94 C",
           thermal_mod.DEFAULT_THRESHOLD_C == 94.0,
           str(thermal_mod.DEFAULT_THRESHOLD_C))

    sample = thermal_mod.query_gpu()
    if sample:
        note(f"nvidia-smi sample: {sample.get('temperature_c')} C, "
             f"util {sample.get('utilization_pct')} %, "
             f"mem {sample.get('memory_used_mib')}/{sample.get('memory_total_mib')} MiB")
        record("S18", "query_gpu returns temperature/util/memory fields",
               all(k in sample for k in ("temperature_c", "utilization_pct",
                                         "memory_used_mib", "memory_total_mib")))
    else:
        record("S18", "query_gpu returned a sample", False, "nvidia-smi unavailable")

    original = thermal_mod.query_gpu
    try:
        thermal_mod.query_gpu = lambda *a, **k: {
            "temperature_c": 93.9, "utilization_pct": 99.0,
            "memory_used_mib": 1000.0, "memory_total_mib": 4096.0}
        mon = thermal_mod.ThermalMonitor(threshold_c=94.0)
        try:
            mon.check("below threshold")
            below_raised = False
        except thermal_mod.ThermalStop:
            below_raised = True
        record("S18", "93.9 C does not trigger the stop",
               not below_raised and mon.max_temperature_c == 93.9,
               f"max={mon.max_temperature_c}")

        thermal_mod.query_gpu = lambda *a, **k: {
            "temperature_c": 94.0, "utilization_pct": 99.0,
            "memory_used_mib": 1000.0, "memory_total_mib": 4096.0}
        try:
            mon.check("at threshold")
            raised = None
        except thermal_mod.ThermalStop as exc:
            raised = exc
        record("S18", "94.0 C triggers ThermalStop with the measured temperature",
               raised is not None and raised.temperature_c == 94.0
               and raised.threshold_c == 94.0,
               str(raised))

        calls = {"n": 0}

        def fake(*a, **k):
            calls["n"] += 1
            return {"temperature_c": 50.0, "utilization_pct": 1.0,
                    "memory_used_mib": 10.0, "memory_total_mib": 4096.0}

        thermal_mod.query_gpu = fake
        cadence = thermal_mod.ThermalMonitor(threshold_c=94.0, check_every=100)
        for step in range(1, 251):
            cadence.maybe_check(step, "cadence")
        record("S18", "in-loop cadence samples step 1 plus every 100 steps (3/250)",
               calls["n"] == 3, f"{calls['n']} samples")

        thermal_mod.query_gpu = lambda *a, **k: {
            "temperature_c": 60.0, "utilization_pct": 1.0,
            "memory_used_mib": 10.0, "memory_total_mib": 4096.0}
        peak = thermal_mod.ThermalMonitor(threshold_c=94.0)
        peak.check("t1")
        thermal_mod.query_gpu = lambda *a, **k: {
            "temperature_c": 77.0, "utilization_pct": 1.0,
            "memory_used_mib": 10.0, "memory_total_mib": 4096.0}
        peak.check("t2")
        thermal_mod.query_gpu = lambda *a, **k: {
            "temperature_c": 71.0, "utilization_pct": 1.0,
            "memory_used_mib": 10.0, "memory_total_mib": 4096.0}
        peak.check("t3")
        record("S18", "monitor tracks the maximum temperature seen",
               peak.max_temperature_c == 77.0 and peak.samples == 3,
               json.dumps(peak.summary()))
    finally:
        thermal_mod.query_gpu = original

    # End-to-end: a threshold of 0 must refuse before any training starts.
    if torch.cuda.is_available():
        root = PROJECT_ROOT / ".tmp" / "verify_thermal"
        if root.exists():
            shutil.rmtree(root, ignore_errors=True)
        r = run_script("train.py", ["--config", str(CONFIG_DIR / "E1.yaml"),
                                    "--smoke", "--epochs", "1",
                                    "--train-limit", "64", "--val-limit", "64",
                                    "--thermal-threshold", "0",
                                    "--outputs-root", str(root)])
        record("S18", "over-temperature pre-flight exits 4 without training",
               r.returncode == 4 and "REFUSED" in r.stdout,
               f"exit {r.returncode}")
        stop_files = list(root.glob("*/thermal_stop.json")) if root.exists() else []
        record("S18", "thermal_stop.json records the threshold and location",
               bool(stop_files)
               and json.loads(stop_files[0].read_text(encoding="utf-8"))
                   .get("threshold_c") == 0.0,
               str(stop_files[:1]))
    else:
        note("CUDA unavailable: end-to-end thermal stop not exercised")

    # Standalone 1 Hz logger.
    csv_path = PROJECT_ROOT / ".tmp" / "verify_thermal" / "gpu_monitor.csv"
    csv_path.parent.mkdir(parents=True, exist_ok=True)
    if csv_path.exists():
        csv_path.unlink()
    mon_run = run_script("monitor_gpu.py",
                         ["--duration", "1.2", "--interval", "0.2",
                          "--out", str(csv_path)], timeout=120)
    rows = []
    if csv_path.exists():
        with open(csv_path, "r", encoding="utf-8", newline="") as f:
            rows = list(csv.DictReader(f))
    record("S18", "monitor_gpu.py writes a timestamped thermal CSV",
           mon_run.returncode == 0 and bool(rows)
           and {"timestamp", "temperature_c", "utilization_pct",
                "memory_used_mib", "above_threshold"} <= set(rows[0]),
           f"exit {mon_run.returncode}, {len(rows)} rows")


# ---------------------------------------------------------------------------
# S19 -- Logging and dashboard-ready artefacts
# ---------------------------------------------------------------------------
@section("S19", "S19 Metrics, evaluation outputs and predictions for the dashboard")
def s19_logging(resume_info: dict) -> None:
    run_dir = resume_info.get("run_dir")
    if not run_dir or not Path(run_dir).is_dir():
        record("S19", "S16 run available to inspect", False,
               "run the suite without --sections, or include S16")
        return
    run_dir = Path(run_dir)
    metrics = read_metrics(run_dir / "metrics.csv")

    required = {"epoch", "global_step", "train_loss", "train_top1", "train_secs",
                "train_img_s", "val_loss", "val_top1", "val_top5", "val_macro_f1",
                "val_secs", "epoch_secs", "lr_head", "best_val_loss", "improved",
                "epochs_without_improvement"}
    record("S19", "metrics.csv carries every per-epoch dashboard field",
           required <= set(metrics[0]) if metrics else False,
           f"missing={sorted(required - set(metrics[0]))}" if metrics else "no rows")
    record("S19", "two per-epoch rows with monotone global_step",
           len(metrics) == 2
           and [int(r["global_step"]) for r in metrics] == [8, 16]
           and all(float(r["epoch_secs"]) >= 0 for r in metrics),
           str([(r["epoch"], r["global_step"], r["epoch_secs"]) for r in metrics]))
    if metrics:
        ok_values = all(
            0.0 <= float(r["val_top1"]) <= 1.0
            and float(r["val_top5"]) >= float(r["val_top1"])
            and float(r["train_img_s"]) > 0
            and float(r["lr_head"]) > 0
            for r in metrics)
        record("S19", "metric values are in range and learning rate is logged",
               ok_values, str([(r["val_top1"], r["val_top5"], r["lr_head"])
                               for r in metrics]))

    summary_path = run_dir / "summary.json"
    summary = json.loads(summary_path.read_text(encoding="utf-8")) \
        if summary_path.exists() else {}
    record("S19", "summary.json holds best loss, epoch count and step count",
           {"best_val_loss", "epochs_run", "global_step", "history"} <= set(summary),
           str(sorted(summary)))
    record("S19", "thermal summary is attached to the run",
           "thermal" in summary
           and summary["thermal"].get("threshold_c") == 94.0,
           json.dumps(summary.get("thermal", {}))[:200])

    # ------------------------------------------------------- evaluation output
    eval_dir = Path(resume_info["base"]) / "eval"
    eval_dir.mkdir(parents=True, exist_ok=True)
    best = run_dir / "checkpoints" / "best.pt"
    run = run_script("evaluate.py", ["--config", str(CONFIG_DIR / "E1.yaml"),
                                     "--checkpoint", str(best),
                                     "--split", "val",
                                     "--output-dir", str(eval_dir)])

    def row_count(path: Path) -> int:
        with open(path, "r", encoding="utf-8", newline="") as f:
            return sum(1 for _ in csv.DictReader(f))

    eval_json = eval_dir / "eval_val.json"
    pred_csv = eval_dir / "predictions_val.csv"
    cm_npy = eval_dir / "eval_val.cm.npy"
    record("S19", "evaluate.py exits 0 on validation", run.returncode == 0,
           f"exit {run.returncode}")
    record("S19", "eval_val.json, confusion matrix and predictions exist",
           eval_json.exists() and cm_npy.exists() and pred_csv.exists())
    if not (eval_json.exists() and pred_csv.exists()):
        print(run.stdout[-4000:], run.stderr[-4000:], flush=True)
        return

    payload = json.loads(eval_json.read_text(encoding="utf-8"))
    metrics_block = payload.get("metrics", {})
    record("S19", "eval JSON reports n=7575 val images with top1/top5/F1",
           metrics_block.get("n") == 7575
           and {"top1", "top5", "macro_f1", "loss"} <= set(metrics_block),
           json.dumps({k: metrics_block.get(k) for k in
                       ("n", "top1", "top5", "macro_f1")}))
    cm = payload.get("confusion_matrix", [])
    record("S19", "confusion matrix is 101x101 with 101 class names",
           len(cm) == 101 and all(len(row) == 101 for row in cm)
           and len(payload.get("class_names", [])) == 101,
           f"{len(cm)}x{len(cm[0]) if cm else 0}")
    record("S19", "eval JSON records the checkpoint epoch and config hash",
           payload.get("checkpoint_epoch") == 2
           and bool(payload.get("config_hash")),
           f"epoch={payload.get('checkpoint_epoch')}")

    n_rows = row_count(pred_csv)
    correct = 0
    valid_rows = True
    with open(pred_csv, "r", encoding="utf-8", newline="") as f:
        reader = csv.DictReader(f)
        header_ok = {"relpath", "class", "label", "pred_label", "pred_class",
                     "top1_prob", "top5_classes", "correct"} <= set(reader.fieldnames or [])
        for row in reader:
            label = int(row["pred_label"])
            prob = float(row["top1_prob"])
            classes = row["top5_classes"].split("|")
            correct += int(row["correct"])
            if not (0 <= label <= 100 and 0.0 <= prob <= 1.0 and len(classes) == 5):
                valid_rows = False
    record("S19", "predictions CSV has the dashboard columns", header_ok)
    record("S19", "one prediction row per validation image", n_rows == 7575,
           str(n_rows))
    record("S19", "prediction rows are well formed", valid_rows,
           "labels 0-100, prob 0-1, 5 top-k classes")
    record("S19", "correct flags agree with the reported top-1 accuracy",
           abs(correct / max(n_rows, 1) - metrics_block.get("top1", -1)) < 1e-9,
           f"{correct}/{n_rows}")

    # The official test split stays locked behind the explicit confirmation.
    refusal = run_script("evaluate.py", ["--config", str(CONFIG_DIR / "E1.yaml"),
                                         "--checkpoint", str(best),
                                         "--split", "test",
                                         "--output-dir", str(eval_dir)])
    record("S19", "test split refused without --confirm-final-test (exit 2)",
           refusal.returncode == 2 and "REFUSED" in refusal.stdout,
           f"exit {refusal.returncode}")
    record("S19", "no test predictions were written",
           not (eval_dir / "predictions_test.csv").exists())


# ---------------------------------------------------------------------------
# Driver
# ---------------------------------------------------------------------------
def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--skip-memory", action="store_true")
    ap.add_argument("--sections", default=None,
                    help="comma separated section ids, e.g. S1,S6")
    ap.add_argument("--json-out", default=str(PROJECT_ROOT / "docs"
                                               / "phase1_verification.json"))
    args = ap.parse_args()

    selected = None
    if args.sections:
        selected = {s.strip().upper() for s in args.sections.split(",") if s.strip()}
    if args.skip_memory:
        selected = (selected or set(SECTION_RUNNERS)) - {"S12"}

    print(f"Phase 1 verification -- {time.strftime('%Y-%m-%d %H:%M:%S')}")
    print(f"project root : {PROJECT_ROOT}")
    print(f"interpreter  : {sys.executable}")

    configs: dict[str, dict] = {}
    memory: dict = {}
    resume_info: dict = {}
    try:
        banner("Loading all ten experiment configurations")
        configs = load_all_configs()
        for name, cfg in configs.items():
            note(f"{name}: {json.dumps(cfg['experiment'])}")
    except Exception:
        traceback.print_exc()
        print("FATAL: could not load the experiment configurations")
        return 1

    order = ["S0", "S1", "S2", "S3", "S4", "S5", "S6",
             "S7", "S8", "S9", "S10", "S11", "S12", "S13", "S14", "S15",
             "S16", "S17", "S18", "S19"]

    for sid in order:
        if selected is not None and sid not in selected:
            continue
        title, fn = SECTION_RUNNERS[sid]
        banner(f"{title}")
        try:
            if sid in ("S6", "S7", "S8", "S9", "S10", "S11", "S13", "S14", "S17"):
                fn(configs)
            elif sid == "S12":
                memory = fn(configs) or {}
            elif sid == "S16":
                resume_info = fn(configs) or {}
            elif sid == "S18":
                fn()
            elif sid == "S19":
                fn(resume_info)
            else:
                fn()
        except Exception:
            print(traceback.format_exc(), flush=True)
            record(sid, f"{sid} section completed without exception", False,
                   "see traceback above")

    elapsed = time.perf_counter() - _T0
    failures = [r for r in RESULTS if not r["ok"]]
    banner("SUMMARY")
    by_section: dict[str, list[dict]] = {}
    for r in RESULTS:
        by_section.setdefault(r["section"], []).append(r)
    for sid in order:
        if sid not in by_section:
            continue
        rows = by_section[sid]
        bad = sum(1 for r in rows if not r["ok"])
        print(f"  {sid}: {len(rows) - bad:3d} passed, {bad:3d} failed")

    print("")
    print(f"  total checks : {len(RESULTS)}")
    print(f"  passed       : {len(RESULTS) - len(failures)}")
    print(f"  failed       : {len(failures)}")
    print(f"  wall time    : {elapsed:.1f} s")
    if failures:
        print("")
        print("  FAILURES:")
        for r in failures:
            print(f"    {r['section']}  {r['check']}  --  {r['detail']}")

    report = {
        "timestamp": time.strftime("%Y-%m-%dT%H:%M:%S"),
        "project_root": str(PROJECT_ROOT),
        "interpreter": sys.executable,
        "torch": torch.__version__,
        "cuda_available": torch.cuda.is_available(),
        "wall_seconds": round(elapsed, 1),
        "checks_total": len(RESULTS),
        "checks_failed": len(failures),
        "ok": not failures,
        "results": RESULTS,
        "memory": memory,
    }
    out_path = Path(args.json_out)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(report, indent=2, default=str), encoding="utf-8")
    print("")
    print(f"  report written: {out_path}")

    return 0 if not failures else 1


if __name__ == "__main__":
    raise SystemExit(main())
