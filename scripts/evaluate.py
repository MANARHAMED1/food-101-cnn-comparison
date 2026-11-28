"""Evaluate a trained checkpoint on validation or on the official test set.

Writes, next to the checkpoint (or to ``--output-dir``):

``eval_<split>.json``      aggregate + per-class metrics, confusion matrix, environment
``eval_<split>.cm.npy``    confusion matrix as a numpy array
``predictions_<split>.csv`` per-sample predictions for the dashboard:
                           relpath, class, label, pred_label, pred_class,
                           top1_prob, top5_classes, correct

The official test split is protected (CP6 G6.9): it must be evaluated once, after
the protocol is frozen, so this script refuses ``--split test`` unless
``--confirm-final-test`` is passed explicitly.

Examples
--------
Validation evaluation (safe, repeatable)::

    python scripts/evaluate.py --config configs/E1.yaml --checkpoint <best.pt>

Final test evaluation (once)::

    python scripts/evaluate.py --config configs/E1.yaml --checkpoint <best.pt> \
        --split test --confirm-final-test
"""

from __future__ import annotations

import argparse
import csv
import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT / "src"))

import numpy as np  # noqa: E402
import torch  # noqa: E402
import torch.nn as nn  # noqa: E402

from food101.config import describe, load_config  # noqa: E402
from food101.data import (  # noqa: E402
    Food101Dataset, build_eval_transform, load_manifest, make_loader, subset,
)
from food101.models import build_model, weights_provenance  # noqa: E402
from food101.training import restore  # noqa: E402
from food101.training.engine import evaluate, gpu_peak_mib  # noqa: E402
from food101.utils import env_metadata, seed_all, write_json  # noqa: E402


def write_predictions(path: Path, records: list[dict], classes: list[str],
                      top5_prob: np.ndarray, top5_idx: np.ndarray) -> int:
    """Write one row per evaluated sample; returns the row count."""
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", encoding="utf-8", newline="") as f:
        wr = csv.writer(f)
        wr.writerow(["relpath", "class", "label", "pred_label", "pred_class",
                     "top1_prob", "top5_classes", "correct"])
        for i, rec in enumerate(records):
            pred_label = int(top5_idx[i, 0])
            wr.writerow([
                rec["relpath"], rec["class"], rec["label"], pred_label,
                classes[pred_label], round(float(top5_prob[i, 0]), 6),
                "|".join(classes[int(j)] for j in top5_idx[i]),
                int(pred_label == rec["label"]),
            ])
    return len(records)


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--config", required=True)
    ap.add_argument("--checkpoint", required=True)
    ap.add_argument("--split", default="val", choices=["val", "test"])
    ap.add_argument("--confirm-final-test", action="store_true")
    ap.add_argument("--output-dir", default=None,
                    help="defaults to the checkpoint's directory")
    ap.add_argument("--no-predictions", action="store_true")
    args = ap.parse_args()

    if args.split == "test" and not args.confirm_final_test:
        print("REFUSED: the official test set may only be evaluated once, after the "
              "protocol is frozen. Pass --confirm-final-test to proceed.")
        return 2

    cfg = load_config(args.config)
    seed_all(int(cfg["seed"]))
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    rows, classes = load_manifest(PROJECT_ROOT / cfg["data"]["split_manifest"])
    records = subset(rows, args.split)
    ds = Food101Dataset(records, cfg["data"]["root"], build_eval_transform(cfg))
    loader = make_loader(ds, cfg["data"]["loader"], shuffle=False, seed=int(cfg["seed"]))

    model = build_model(cfg).to(device)
    state = restore(args.checkpoint, model=model, map_location=device, restore_rng=False)
    print(f"{describe(cfg)}  checkpoint epoch {state['epoch']}  "
          f"global_step {state['global_step']}  "
          f"best val loss {state['best_val_loss']:.6f}")

    criterion = nn.CrossEntropyLoss()
    if torch.cuda.is_available():
        torch.cuda.reset_peak_memory_stats()
    res = evaluate(model, loader, criterion, device,
                   num_classes=int(cfg["data"]["num_classes"]),
                   collect_confusion=True,
                   collect_predictions=not args.no_predictions)

    out_dir = Path(args.output_dir) if args.output_dir else Path(args.checkpoint).parent
    target = out_dir / f"eval_{args.split}.json"

    payload = {
        "experiment": cfg["experiment"],
        "config_hash": cfg.get("_hash"),
        "split": args.split,
        "checkpoint": str(Path(args.checkpoint).resolve()),
        "checkpoint_epoch": state["epoch"],
        "global_step": state["global_step"],
        "best_val_loss": state["best_val_loss"],
        "metrics": {k: v for k, v in res.items()
                    if k not in ("confusion_matrix", "top5_prob", "top5_idx")},
        "confusion_matrix": res["confusion_matrix"].tolist(),
        "class_names": classes,
        "memory": gpu_peak_mib(),
        "weights": weights_provenance(cfg),
        "env": env_metadata(),
    }
    write_json(target, payload)
    np.save(target.with_suffix(".cm.npy"), res["confusion_matrix"])

    if not args.no_predictions:
        pred_path = out_dir / f"predictions_{args.split}.csv"
        n = write_predictions(pred_path, records, classes,
                              res["top5_prob"], res["top5_idx"])
        print(f"predictions: {pred_path}  ({n} rows)")

    print(f"split={args.split} n={res['n']} loss={res['loss']:.4f} "
          f"top1={res['top1']:.4f} top5={res['top5']:.4f} macroF1={res['macro_f1']:.4f}")
    print(f"written: {target}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
