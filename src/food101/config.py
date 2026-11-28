"""Configuration loading, validation and guard rails.

Every experiment is described by one YAML file (CP5 requirement G5.3).  This
module:

1. loads the YAML,
2. fills documented defaults,
3. validates the schema,
4. *guards the approved Phase 0 / Phase 1 constants* so that a typo in a YAML
   file cannot silently change the experimental design.

The guard is deliberately strict.  If an approved value ever has to change
(resolution, batch size, precision, seed, epoch budgets, geometry), it must be
changed here explicitly and recorded in the decision register -- not edited into
one config file.
"""

from __future__ import annotations

import copy
import hashlib
import json
from pathlib import Path
from typing import Any

import yaml

PROJECT_ROOT = Path(__file__).resolve().parents[2]
CONFIG_DIR = PROJECT_ROOT / "configs"

# --------------------------------------------------------------------------
# Approved constants (owner decisions D1-D5 + CP6).  Changing these requires a
# recorded decision, not a quiet edit.
# --------------------------------------------------------------------------
APPROVED = {
    "seed": 42,
    "num_classes": 101,
    "image_size": 128,        # D1
    "eval_resize_short": 147,  # D5  ceil(128 / 0.875) = 147
    "batch_size": 64,          # D2
    "precision": "fp32",       # D3
    "train_split": 68175,
    "val_split": 7575,
    "test_split": 25250,
    # D-Q4 (owner approved 2026-11-17): the concrete reading of CP6 "mild
    # color jitter".  Enforced, not merely defaulted.
    "color_jitter": {"brightness": 0.2, "contrast": 0.2,
                     "saturation": 0.2, "hue": 0.02},
}

MAX_EPOCHS_BY_FAMILY = {
    # CP6: E1/E2 scratch 50, E3/E5 frozen 30, E4/E6 fine-tune 30
    ("e1", "scratch"): 50,
    ("mobilenet_v2", "scratch"): 50,
    ("mobilenet_v2", "frozen"): 30,
    ("mobilenet_v2", "finetune"): 30,
    ("efficientnet_b0", "frozen"): 30,
    ("efficientnet_b0", "finetune"): 30,
}

WEIGHTS_ENUM = {
    "mobilenet_v2": "MobileNet_V2_Weights.IMAGENET1K_V1",
    "efficientnet_b0": "EfficientNet_B0_Weights.IMAGENET1K_V1",
}

# ---------------------------------------------------------------------------
# Six official experiments (owner decision D-Q1, 2026-11-17).
#
# E4 and E6 run at L3 only ("Full model" in MODEL_ARCHITECTURE.md), i.e. the
# whole backbone plus head is fine-tuned.  The L1/L2 YAMLs are retained because
# they are implemented and verified, but they are NOT part of the official
# study and `scripts/train.py` refuses to run them without --allow-nonofficial.
# ---------------------------------------------------------------------------
OFFICIAL_CONFIGS = {"E1", "E2", "E3", "E4_L3", "E5", "E6_L3"}

OFFICIAL_SIGNATURES = {
    # config stem -> (family, mode, level)
    "E1": ("e1", "scratch", "L0"),
    "E2": ("mobilenet_v2", "scratch", "L0"),
    "E3": ("mobilenet_v2", "frozen", "L0"),
    "E4_L3": ("mobilenet_v2", "finetune", "L3"),
    "E5": ("efficientnet_b0", "frozen", "L0"),
    "E6_L3": ("efficientnet_b0", "finetune", "L3"),
}

DEFAULTS: dict[str, Any] = {
    "experiment": {
        "id": None,
        "name": None,
        "family": None,          # e1 | mobilenet_v2 | efficientnet_b0
        "init": None,            # scratch | imagenet_v1
        "mode": None,            # scratch | frozen | finetune
        "level": "L0",           # L0 | L1 | L2 | L3
        "config_name": None,     # config file stem, set by load_config
        "official": False,       # in OFFICIAL_CONFIGS, set by load_config
        "notes": "",
    },
    "seed": APPROVED["seed"],
    "data": {
        "root": "D:/datasets/food-101",
        "split_manifest": "data/splits/splits.csv",
        "num_classes": APPROVED["num_classes"],
        "image_size": APPROVED["image_size"],
        "eval_resize_short": APPROVED["eval_resize_short"],
        "train_transform": {
            "random_resized_crop": {
                "scale": [0.6, 1.0],
                "ratio": [0.75, 4.0 / 3.0],
            },
            "horizontal_flip": 0.5,
            "color_jitter": dict(APPROVED["color_jitter"]),
        },
        "normalize": {
            "mean": [0.485, 0.456, 0.406],
            "std": [0.229, 0.224, 0.225],
        },
        "loader": {
            "batch_size": APPROVED["batch_size"],
            "num_workers": 4,
            "pin_memory": True,
            "persistent_workers": True,
            "prefetch_factor": 2,
            "drop_last": False,
        },
    },
    "model": {
        "dropout": 0.2,
        "weights_enum": None,        # filled by resolve_config for pretrained
        "stochastic_depth": 0.0,
    },
    "optim": {
        "name": "AdamW",
        "weight_decay": 1e-4,
        "head_lr": 1e-3,
        "backbone_lr": 1e-4,
        "scheduler": {
            "name": "ReduceLROnPlateau",
            "factor": 0.1,
            "patience": 3,
            "min_lr": 1e-6,
        },
    },
    "train": {
        "max_epochs": None,
        "early_stopping": {"patience": 8, "monitor": "val_loss", "restore_best": True},
        "precision": APPROVED["precision"],
        "grad_accum_steps": 1,
        "loss": {"name": "CrossEntropyLoss", "label_smoothing": 0.0},
        "checkpoint": {"keep": ["best", "last"]},
        "log_every": 50,
    },
}


class ConfigError(ValueError):
    """Raised when a configuration violates the schema or an approved value."""


def _deep_merge(base: dict, override: dict) -> dict:
    out = copy.deepcopy(base)
    for k, v in (override or {}).items():
        if isinstance(v, dict) and isinstance(out.get(k), dict):
            out[k] = _deep_merge(out[k], v)
        else:
            out[k] = v
    return out


def load_yaml(path: str | Path) -> dict:
    with open(path, "r", encoding="utf-8") as f:
        raw = yaml.safe_load(f)
    if not isinstance(raw, dict):
        raise ConfigError(f"{path}: top level of a config must be a mapping")
    return raw


def resolve_config(raw: dict) -> dict:
    """Apply defaults and derive fields that depend on other fields."""
    cfg = _deep_merge(DEFAULTS, raw)

    exp = cfg["experiment"]
    for key in ("id", "family", "init", "mode"):
        if not exp.get(key):
            raise ConfigError(f"experiment.{key} is required")

    if exp["family"] not in ("e1", "mobilenet_v2", "efficientnet_b0"):
        raise ConfigError(f"unknown experiment.family: {exp['family']}")
    if exp["init"] not in ("scratch", "imagenet_v1"):
        raise ConfigError(f"unknown experiment.init: {exp['init']}")
    if exp["mode"] not in ("scratch", "frozen", "finetune"):
        raise ConfigError(f"unknown experiment.mode: {exp['mode']}")
    if exp["level"] not in ("L0", "L1", "L2", "L3"):
        raise ConfigError(f"unknown experiment.level: {exp['level']}")
    if exp["family"] == "e1" and (exp["init"] != "scratch" or exp["level"] != "L0"):
        raise ConfigError("E1 is a scratch custom CNN: init=scratch, level=L0")

    # max epochs from the CP6 budget table
    if cfg["train"]["max_epochs"] is None:
        cfg["train"]["max_epochs"] = MAX_EPOCHS_BY_FAMILY[(exp["family"], exp["mode"])]

    # explicit pretrained enum (never DEFAULT)
    if exp["init"] == "imagenet_v1":
        cfg["model"]["weights_enum"] = WEIGHTS_ENUM[exp["family"]]
    else:
        cfg["model"]["weights_enum"] = None

    if cfg["experiment"].get("name") is None:
        cfg["experiment"]["name"] = (
            f"{exp['family']}_{exp['mode']}_{exp['level']}".lower()
        )
    return cfg


def validate_config(cfg: dict) -> list[str]:
    """Return a list of guard-rail violations (empty list == valid)."""
    problems: list[str] = []

    def expect(path: str, actual, approved):
        if actual != approved:
            problems.append(f"{path} = {actual!r}, approved value is {approved!r}")

    expect("seed", cfg["seed"], APPROVED["seed"])
    expect("data.num_classes", cfg["data"]["num_classes"], APPROVED["num_classes"])
    expect("data.image_size", cfg["data"]["image_size"], APPROVED["image_size"])
    expect("data.eval_resize_short", cfg["data"]["eval_resize_short"],
           APPROVED["eval_resize_short"])
    expect("data.loader.batch_size", cfg["data"]["loader"]["batch_size"],
           APPROVED["batch_size"])
    expect("train.precision", cfg["train"]["precision"], APPROVED["precision"])

    rrc = cfg["data"]["train_transform"]["random_resized_crop"]
    if [float(x) for x in rrc["scale"]] != [0.6, 1.0]:
        problems.append(f"random_resized_crop.scale = {rrc['scale']}, approved [0.6, 1.0]")
    ratio = [float(x) for x in rrc["ratio"]]
    if abs(ratio[0] - 0.75) > 1e-6 or abs(ratio[1] - 4.0 / 3.0) > 1e-6:
        problems.append(f"random_resized_crop.ratio = {ratio}, approved [0.75, 4/3]")

    tt_cfg = cfg["data"]["train_transform"]
    for key, approved_value in APPROVED["color_jitter"].items():
        actual_value = float(tt_cfg["color_jitter"].get(key, -1.0))
        if abs(actual_value - approved_value) > 1e-12:
            problems.append(
                f"color_jitter.{key} = {actual_value!r}, approved {approved_value!r} (D-Q4)")
    if abs(float(tt_cfg["horizontal_flip"]) - 0.5) > 1e-12:
        problems.append(f"horizontal_flip = {tt_cfg['horizontal_flip']!r}, approved 0.5")

    exp = cfg["experiment"]
    if exp.get("official"):
        name = exp.get("config_name")
        signature = OFFICIAL_SIGNATURES.get(name)
        actual_signature = (exp["family"], exp["mode"], exp["level"])
        if signature is None:
            problems.append(f"{name!r} is flagged official but is not in OFFICIAL_CONFIGS")
        elif actual_signature != signature:
            problems.append(
                f"{name} official signature is {signature}, "
                f"config declares {actual_signature}")

    budget = MAX_EPOCHS_BY_FAMILY[(exp["family"], exp["mode"])]
    if cfg["train"]["max_epochs"] != budget:
        problems.append(
            f"train.max_epochs = {cfg['train']['max_epochs']}, "
            f"CP6 budget for {exp['family']}/{exp['mode']} is {budget}"
        )

    if cfg["train"]["precision"] != "fp32":
        problems.append("only FP32 is approved (D3); AMP must stay disabled")

    if cfg["train"]["grad_accum_steps"] != 1:
        problems.append("grad_accum_steps must be 1 (D2 approved batch 64 directly)")

    if exp["init"] == "imagenet_v1" and cfg["model"]["weights_enum"] is None:
        problems.append("pretrained experiment without an explicit weights enum")

    if cfg["model"]["stochastic_depth"] not in (0.0, None):
        problems.append("EfficientNetB0 stochastic depth must be 0.0 (CP4 G4.4)")

    if cfg["model"]["dropout"] != 0.2:
        problems.append("dropout must be 0.2 (CP4 G4.2)")

    wd = float(cfg["optim"]["weight_decay"])
    if abs(wd - 1e-4) > 0:
        problems.append(f"weight_decay = {wd}, CP6 starting value is 0.0001")
    if abs(float(cfg["optim"]["head_lr"]) - 1e-3) > 0:
        problems.append("head_lr must be 0.001 (CP6)")
    sched = cfg["optim"]["scheduler"]
    if (sched["name"] != "ReduceLROnPlateau" or sched["factor"] != 0.1
            or sched["patience"] != 3 or float(sched["min_lr"]) != 1e-6):
        problems.append("scheduler must be ReduceLROnPlateau(factor=0.1, patience=3, min_lr=1e-6)")
    if cfg["train"]["early_stopping"]["patience"] != 8:
        problems.append("early-stopping patience must be 8 (CP6)")

    if problems:
        raise ConfigError("configuration violates approved decisions:\n  - "
                          + "\n  - ".join(problems))
    return problems


def load_config(path: str | Path) -> dict:
    path = Path(path)
    cfg = resolve_config(load_yaml(path))
    cfg["experiment"]["config_name"] = path.stem
    cfg["experiment"]["official"] = path.stem in OFFICIAL_CONFIGS
    validate_config(cfg)
    cfg["_source"] = str(path.resolve())
    cfg["_hash"] = config_hash(cfg)
    return cfg


def config_hash(cfg: dict) -> str:
    clean = {k: v for k, v in cfg.items() if not k.startswith("_")}
    blob = json.dumps(clean, sort_keys=True, default=str).encode("utf-8")
    return hashlib.sha256(blob).hexdigest()


def describe(cfg: dict) -> str:
    exp = cfg["experiment"]
    return (
        f"{exp['id']} [{exp['family']}/{exp['mode']}/{exp['level']}] "
        f"init={exp['init']} {cfg['data']['image_size']}px "
        f"bs={cfg['data']['loader']['batch_size']} {cfg['train']['precision']}"
    )
