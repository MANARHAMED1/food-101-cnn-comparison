"""Train one experiment from a YAML config.

Examples
--------
Dry check of the configuration only::

    python scripts/train.py --config configs/E1.yaml --dry-run

Official run (only after explicit training authorisation)::

    python scripts/train.py --config configs/E1.yaml

Resume an interrupted run **into the same run directory** (owner decision D-Q3)::

    python scripts/train.py --config configs/E1.yaml \
        --resume outputs/runs/<run>/checkpoints/last.pt

Resume keeps the original run identity: ``train.log`` is appended to,
``metrics.csv`` is appended to (no duplicated epochs), ``config_resolved.json``
and ``model.json`` are never rewritten, and the epoch / global-step counters
continue from the checkpoint.

Guards
------
* Only the six official configurations may be trained without
  ``--allow-nonofficial`` (owner decision D-Q1).
* The approved epoch budgets are enforced; ``--epochs`` is accepted only with
  ``--smoke``.
* A checkpoint whose configuration hash differs from the current config is
  refused.
* A GPU at or above 94 degC stops the run after the last completed epoch
  (owner decision D-Q6).
"""

from __future__ import annotations

import argparse
import copy
import json
import subprocess
import sys
import time
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT / "src"))

import torch  # noqa: E402

from food101.config import describe, load_config  # noqa: E402
from food101.data import (  # noqa: E402
    Food101Dataset, build_eval_transform, build_train_transform, load_manifest,
    make_loader, subset,
)
from food101.models import (  # noqa: E402
    bn_report, build_model, build_optimizer, build_scheduler, param_report,
    weights_provenance,
)
from food101.training import ThermalMonitor, ThermalStop  # noqa: E402
from food101.training.checkpoint import load_checkpoint  # noqa: E402
from food101.training.engine import fit  # noqa: E402
from food101.training.checkpoint import restore  # noqa: E402
from food101.utils import (  # noqa: E402
    CsvLogger, Tee, create_run_dir, env_metadata, seed_all, write_json,
)

AC_MESSAGE = ("ABORT: the system reports battery power. GPU throughput on this "
              "machine is ~0.53x under battery (Task 0.F). Re-run on AC, or pass "
              "--allow-battery to override.")


def ac_power_status() -> bool | None:
    """True if the system reports AC power, False on battery, None if unknown."""
    try:
        out = subprocess.run(
            ["powershell", "-NoProfile", "-Command",
             "(Get-CimInstance Win32_Battery).BatteryStatus"],
            capture_output=True, text=True, timeout=30,
        )
        value = out.stdout.strip()
        if not value:
            return None
        # Win32_Battery.BatteryStatus 2 = "connected to AC"
        return int(value.split()[0]) == 2
    except Exception:
        return None


def take_spread(rows: list[dict], split: str, limit: int | None) -> list[dict]:
    """Deterministically subsample a split, striding so all classes appear.

    A plain ``rows[:limit]`` on the sorted manifest would return only the first
    class alphabetically, which would hide label-mapping errors in smoke tests.
    """
    pool = subset(rows, split)
    if not limit or limit >= len(pool):
        return pool
    step = max(1, len(pool) // int(limit))
    return pool[::step][: int(limit)]


def derive_run_dir(checkpoint: Path) -> Path:
    """``<run>/checkpoints/last.pt`` -> ``<run>``."""
    if checkpoint.parent.name != "checkpoints":
        raise SystemExit(
            f"REFUSED: expected a checkpoint inside <run>/checkpoints/, got {checkpoint}")
    run_dir = checkpoint.parent.parent
    if not run_dir.is_dir():
        raise SystemExit(f"REFUSED: run directory does not exist: {run_dir}")
    return run_dir


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--config", required=True)
    ap.add_argument("--resume", default=None, help="checkpoint to resume from")
    ap.add_argument("--outputs-root", default=str(PROJECT_ROOT / "outputs" / "runs"))
    ap.add_argument("--dry-run", action="store_true",
                    help="build config/model and exit without training")
    ap.add_argument("--smoke", action="store_true",
                    help="tiny subset + few epochs; never a real result")
    ap.add_argument("--epochs", type=int, default=None,
                    help="only with --smoke: override epoch count")
    ap.add_argument("--train-limit", type=int, default=None)
    ap.add_argument("--val-limit", type=int, default=None)
    ap.add_argument("--allow-battery", action="store_true")
    ap.add_argument("--allow-nonofficial", action="store_true",
                    help="permit a config outside the six official experiments")
    ap.add_argument("--thermal-threshold", type=float, default=94.0,
                    help="GPU stop threshold in degC (D-Q6)")
    ap.add_argument("--no-thermal-guard", action="store_true")
    ap.add_argument("--quiet", action="store_true")
    args = ap.parse_args()

    # Canonical config (hash identifies the experiment definition).  CLI
    # overrides are applied to a working copy so the stored hash stays stable
    # across smoke epoch counts and across a resume.
    canonical = load_config(args.config)
    cfg = copy.deepcopy(canonical)
    cfg["_hash"] = canonical["_hash"]
    cfg["_source"] = canonical["_source"]

    if not cfg["experiment"]["official"] and not args.allow_nonofficial:
        print(f"REFUSED: {cfg['experiment']['config_name']}.yaml is not one of the "
              f"six official experiments (D-Q1). Official: E1, E2, E3, E4_L3, E5, E6_L3. "
              f"Pass --allow-nonofficial to override (ablation only).")
        return 5

    if args.epochs is not None:
        if not args.smoke:
            ap.error("--epochs is only allowed with --smoke (CP6 budgets are binding)")
        cfg["train"]["max_epochs"] = int(args.epochs)

    if args.smoke:
        args.train_limit = args.train_limit or 2000
        args.val_limit = args.val_limit or 500
        cfg["train"]["max_epochs"] = args.epochs or 1
        cfg["experiment"]["notes"] = (cfg["experiment"].get("notes", "") +
                                      " [SMOKE RUN - not a result]")

    on_ac = ac_power_status()
    if on_ac is False and not args.allow_battery:
        print(AC_MESSAGE)
        return 2

    seed_all(int(cfg["seed"]))

    # ------------------------------------------------------------------ run dir
    resumed = args.resume is not None
    if resumed:
        ckpt_path = Path(args.resume).resolve()
        if not ckpt_path.exists():
            print(f"REFUSED: checkpoint not found: {ckpt_path}")
            return 3
        run_dir = derive_run_dir(ckpt_path)
    else:
        run_dir = create_run_dir(cfg, args.outputs_root)

    log = Tee(run_dir / "train.log")
    log(f"=== {describe(cfg)} ===")
    log(f"run dir     : {run_dir}")
    log(f"config      : {cfg['_source']}")
    log(f"config hash : {cfg['_hash']}")
    log(f"official    : {cfg['experiment']['official']}"
        f"  (config {cfg['experiment']['config_name']})")
    log(f"AC power    : {on_ac}")
    if resumed:
        log(f"RESUMED     : {ckpt_path}")

    # ------------------------------------------------------- resume validation
    start_epoch, start_global_step, best = 0, 0, float("inf")
    history: list[dict] = []
    gen_state = None
    if resumed:
        meta_path = ckpt_path.with_suffix(".json")
        if not meta_path.exists():
            print(f"REFUSED: sidecar metadata missing: {meta_path}")
            return 3
        meta = json.loads(meta_path.read_text(encoding="utf-8"))
        if meta.get("config_hash") and meta["config_hash"] != cfg["_hash"]:
            print("REFUSED: the checkpoint was produced by a different config "
                  f"(checkpoint {meta['config_hash']}, current {cfg['_hash']})")
            log("ABORT: checkpoint config hash differs from this config")
            return 3
        history = meta.get("history", [])
        log(f"resume meta : epoch {meta.get('epoch')}  "
            f"global_step {meta.get('global_step')}  "
            f"best_val_loss {meta.get('best_val_loss')}")
        # Record the resume event without touching the original config files.
        with open(run_dir / "resume_events.jsonl", "a", encoding="utf-8") as f:
            f.write(json.dumps({
                "timestamp": time.strftime("%Y-%m-%dT%H:%M:%S"),
                "checkpoint": str(ckpt_path),
                "epoch": meta.get("epoch"),
                "global_step": meta.get("global_step"),
                "best_val_loss": meta.get("best_val_loss"),
            }) + "\n")
    else:
        write_json(run_dir / "config_resolved.json", canonical)
        write_json(run_dir / "env.json", env_metadata())

    write_json(run_dir / "run_settings.json", {
        "smoke": bool(args.smoke),
        "epochs_override": args.epochs,
        "train_limit": args.train_limit,
        "val_limit": args.val_limit,
        "outputs_root": str(args.outputs_root),
        "thermal_threshold_c": args.thermal_threshold,
        "thermal_guard": not args.no_thermal_guard,
        "resumed": resumed,
    })

    # ------------------------------------------------------------------- data
    manifest_path = PROJECT_ROOT / cfg["data"]["split_manifest"]
    rows, classes = load_manifest(manifest_path)
    train_rows = take_spread(rows, "train", args.train_limit)
    val_rows = take_spread(rows, "val", args.val_limit)
    log(f"manifest    : {manifest_path}  ({len(train_rows)} train / {len(val_rows)} val used)")
    if args.train_limit or args.smoke:
        log(f"subset      : {len({r['class'] for r in train_rows})} distinct classes "
            f"in the train subset, {len({r['class'] for r in val_rows})} in val")

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    log(f"device      : {device}")

    train_ds = Food101Dataset(train_rows, cfg["data"]["root"], build_train_transform(cfg))
    val_ds = Food101Dataset(val_rows, cfg["data"]["root"], build_eval_transform(cfg))
    train_loader = make_loader(train_ds, cfg["data"]["loader"], shuffle=True,
                               seed=int(cfg["seed"]))
    val_loader = make_loader(val_ds, cfg["data"]["loader"], shuffle=False,
                             seed=int(cfg["seed"]))

    # ------------------------------------------------------------------ model
    model = build_model(cfg).to(device)
    if not resumed:
        write_json(run_dir / "model.json", {
            "params": param_report(model, cfg),
            "bn": bn_report(model),
            "weights": weights_provenance(cfg),
        })

    optimizer = build_optimizer(model, cfg)
    scheduler = build_scheduler(optimizer, cfg)
    log("param groups: " + ", ".join(
        f"{g.get('name', '?')}={sum(p.numel() for p in g['params'])}@{g['lr']:g}"
        for g in optimizer.param_groups))

    if resumed:
        state = restore(ckpt_path, model=model, optimizer=optimizer,
                        scheduler=scheduler, map_location=device)
        start_epoch = state["epoch"]
        start_global_step = state["global_step"]
        best = state["best_val_loss"]
        gen_state = state.get("train_loader_generator")
        log(f"resumed from {ckpt_path} at epoch {start_epoch}, "
            f"global_step {start_global_step}, best {best:.6f}")

    if args.dry_run:
        log("dry run: configuration, data pipeline and model built successfully")
        log.close()
        return 0

    # ---------------------------------------------------------------- thermal
    thermal = None
    if not args.no_thermal_guard and torch.cuda.is_available():
        thermal = ThermalMonitor(threshold_c=args.thermal_threshold, log=log,
                                 check_every=100)
        try:
            first = thermal.check("pre-flight")
        except ThermalStop as exc:
            log("")
            log(f"REFUSED: {exc}")
            log("The GPU is already at/above the agreed stop threshold; no "
                "training was started.")
            write_json(run_dir / "thermal_stop.json", {
                "temperature_c": exc.temperature_c,
                "threshold_c": exc.threshold_c,
                "where": exc.where,
                "monitor": thermal.summary(),
            })
            log.close()
            return 4
        log(f"thermal     : guard on, stop threshold {args.thermal_threshold:.0f} C, "
            f"current {first.get('temperature_c')} C, "
            f"util {first.get('utilization_pct')} %, "
            f"mem {first.get('memory_used_mib')}/{first.get('memory_total_mib')} MiB")

    # ------------------------------------------------------------------ train
    csv_logger = CsvLogger(run_dir / "metrics.csv")
    status = 0
    try:
        summary = fit(cfg=cfg, model=model, train_loader=train_loader,
                      val_loader=val_loader, optimizer=optimizer,
                      scheduler=scheduler, device=device, run_dir=run_dir,
                      csv_logger=csv_logger, log=log, start_epoch=start_epoch,
                      start_global_step=start_global_step, best_val_loss=best,
                      history=history, generator_state=gen_state, thermal=thermal)
    except ThermalStop as exc:
        log("")
        log(f"STOPPED FOR THERMAL SAFETY: {exc}")
        log("The run is intact: resume with")
        log(f"  python scripts/train.py --config {args.config} "
            f"--resume {run_dir / 'checkpoints' / 'last.pt'}")
        write_json(run_dir / "thermal_stop.json", {
            "temperature_c": exc.temperature_c,
            "threshold_c": exc.threshold_c,
            "where": exc.where,
            "monitor": thermal.summary() if thermal else {},
        })
        log.close()
        return 4
    except KeyboardInterrupt:
        log("interrupted by user; resume with --resume")
        log.close()
        return 130
    finally:
        if thermal is not None:
            log(f"thermal summary: max {thermal.max_temperature_c} C over "
                f"{thermal.samples} samples")

    if thermal is not None:
        summary["thermal"] = thermal.summary()
    write_json(run_dir / "summary.json", summary)
    log(f"finished: best_val_loss {summary['best_val_loss']:.6f}, "
        f"global_step {summary['global_step']}, epochs {summary['epochs_run']}")
    log.close()
    return status


if __name__ == "__main__":
    raise SystemExit(main())
