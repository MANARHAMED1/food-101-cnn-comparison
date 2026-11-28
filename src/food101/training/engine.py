"""Train / validate loops, scheduler, early stopping, thermal guard, logging.

Two resume-relevant counters are tracked and checkpointed:

``epoch``
    1-based index of the last *completed* epoch.
``global_step``
    Total number of optimizer steps performed since the start of the run.  It is
    never reset by a resume, so ``metrics.csv`` and the dashboard can order
    events monotonically across an interruption.

Thermal policy (owner decision D-Q6): a :class:`ThermalMonitor` is sampled once
per epoch and every ``check_every`` steps.  Reaching 94 degC raises
:class:`ThermalStop`.  Because only completed epochs are checkpointed, the
in-flight epoch is deliberately discarded and the run resumes from the previous
epoch boundary -- this keeps resume semantics exact instead of inventing
partial-epoch state.
"""

from __future__ import annotations

import math
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn

from ..evaluation.metrics import confusion_matrix, metrics_from_confusion, topk_correct
from ..models.factories import apply_bn_policy, is_pretrained, set_train_mode
from ..utils.thermal import ThermalMonitor, ThermalStop, query_system
from .checkpoint import save_checkpoint

NUM_CLASSES = 101


def _sync(device: torch.device) -> None:
    if device.type == "cuda":
        torch.cuda.synchronize(device)


def train_one_epoch(model, loader, optimizer, criterion, device, cfg, log=None,
                    log_every: int = 50, thermal: ThermalMonitor | None = None,
                    epoch: int | None = None,
                    global_step_start: int = 0) -> dict:
    pretrained = is_pretrained(cfg)
    set_train_mode(model, pretrained)
    running_loss, correct, seen = 0.0, 0, 0
    global_step = int(global_step_start)
    t0 = time.perf_counter()
    for step, (images, targets) in enumerate(loader, start=1):
        images = images.to(device, non_blocking=True)
        targets = targets.to(device, non_blocking=True)
        optimizer.zero_grad(set_to_none=True)
        logits = model(images)
        loss = criterion(logits, targets)
        loss.backward()
        optimizer.step()
        global_step += 1
        if pretrained:
            # Re-assert the frozen-BN policy: nothing in the loop should be able
            # to leave a pretrained BN module in training mode.
            apply_bn_policy(model, True)
        running_loss += loss.item() * targets.size(0)
        correct += (logits.argmax(1) == targets).sum().item()
        seen += targets.size(0)
        if log and log_every and step % log_every == 0:
            log(f"    step {step:4d}/{len(loader)}  loss {running_loss / seen:.4f}")
        if thermal is not None:
            thermal.maybe_check(step, f"train epoch {epoch}")
    _sync(device)
    secs = time.perf_counter() - t0
    return {"loss": running_loss / max(seen, 1), "top1": correct / max(seen, 1),
            "n": seen, "secs": secs, "img_s": seen / secs if secs else 0.0,
            "global_step": global_step}


@torch.no_grad()
def evaluate(model, loader, criterion, device, num_classes: int = NUM_CLASSES,
             collect_confusion: bool = False,
             collect_predictions: bool = False) -> dict:
    model.eval()
    total_loss, seen, top1_hits, top5_hits = 0.0, 0, 0, 0
    all_preds, all_targets = [], []
    all_top5_prob, all_top5_idx = [], []
    t0 = time.perf_counter()
    for images, targets in loader:
        images = images.to(device, non_blocking=True)
        targets = targets.to(device, non_blocking=True)
        logits = model(images)
        total_loss += criterion(logits, targets).item() * targets.size(0)
        top1_hits += (logits.argmax(1) == targets).sum().item()
        top5_hits += topk_correct(logits, targets, 5)
        seen += targets.size(0)
        if collect_confusion:
            all_preds.append(logits.argmax(1).cpu().numpy())
            all_targets.append(targets.cpu().numpy())
        if collect_predictions:
            top = torch.softmax(logits, dim=1).topk(5, dim=1)
            all_top5_prob.append(top.values.cpu().numpy())
            all_top5_idx.append(top.indices.cpu().numpy())
    _sync(device)
    secs = time.perf_counter() - t0
    out = {"loss": total_loss / max(seen, 1), "top1": top1_hits / max(seen, 1),
           "top5": top5_hits / max(seen, 1), "n": seen, "secs": secs,
           "img_s": seen / secs if secs else 0.0}
    if collect_confusion:
        preds = np.concatenate(all_preds) if all_preds else np.zeros(0, dtype=int)
        targs = np.concatenate(all_targets) if all_targets else np.zeros(0, dtype=int)
        cm = confusion_matrix(preds, targs, num_classes)
        out["confusion_matrix"] = cm
        out.update({k: v for k, v in metrics_from_confusion(cm).items()
                    if k not in ("n",)})
    if collect_predictions:
        out["top5_prob"] = (np.concatenate(all_top5_prob) if all_top5_prob
                            else np.zeros((0, 5), dtype=np.float32))
        out["top5_idx"] = (np.concatenate(all_top5_idx) if all_top5_idx
                           else np.zeros((0, 5), dtype=np.int64))
    return out


def gpu_peak_mib() -> dict:
    if not torch.cuda.is_available():
        return {}
    return {
        "peak_alloc_mib": round(torch.cuda.max_memory_allocated() / 2 ** 20, 1),
        "peak_reserved_mib": round(torch.cuda.max_memory_reserved() / 2 ** 20, 1),
    }


def fit(*, cfg, model, train_loader, val_loader, optimizer, scheduler, device,
        run_dir: Path, csv_logger, log=print, start_epoch: int = 0,
        start_global_step: int = 0, best_val_loss: float = math.inf,
        history: list[dict] | None = None, generator_state=None,
        thermal: ThermalMonitor | None = None) -> dict:
    """Run the approved training loop with early stopping and checkpointing."""
    history = list(history or [])
    criterion = nn.CrossEntropyLoss(
        label_smoothing=float(cfg["train"]["loss"].get("label_smoothing", 0.0)))
    patience = int(cfg["train"]["early_stopping"]["patience"])
    max_epochs = int(cfg["train"]["max_epochs"])
    ckpt_dir = Path(run_dir) / "checkpoints"
    epochs_without_improvement = 0
    global_step = int(start_global_step)

    if generator_state is not None and getattr(train_loader, "generator", None) is not None:
        train_loader.generator.set_state(generator_state)

    stopped_early = False
    try:
        for epoch in range(start_epoch, max_epochs):
            if torch.cuda.is_available():
                torch.cuda.reset_peak_memory_stats()
            if thermal is not None:
                thermal.check(f"epoch {epoch + 1} start")
            log(f"  epoch {epoch + 1}/{max_epochs}  "
                f"lrs={[round(g['lr'], 8) for g in optimizer.param_groups]}  "
                f"global_step={global_step}")
            tr = train_one_epoch(model, train_loader, optimizer, criterion, device,
                                 cfg, log=log,
                                 log_every=int(cfg["train"].get("log_every", 50)),
                                 thermal=thermal, epoch=epoch + 1,
                                 global_step_start=global_step)
            global_step = tr["global_step"]
            va = evaluate(model, val_loader, criterion, device,
                          num_classes=int(cfg["data"]["num_classes"]),
                          collect_confusion=True)

            scheduler.step(va["loss"])
            improved = va["loss"] < best_val_loss
            if improved:
                best_val_loss = va["loss"]
                epochs_without_improvement = 0
            else:
                epochs_without_improvement += 1

            row = {
                "epoch": epoch + 1,
                "global_step": global_step,
                "train_loss": round(tr["loss"], 6),
                "train_top1": round(tr["top1"], 6),
                "train_secs": round(tr["secs"], 3),
                "train_img_s": round(tr["img_s"], 2),
                "val_loss": round(va["loss"], 6),
                "val_top1": round(va["top1"], 6),
                "val_top5": round(va["top5"], 6),
                "val_macro_f1": round(va["macro_f1"], 6),
                "val_secs": round(va["secs"], 3),
                "epoch_secs": round(tr["secs"] + va["secs"], 3),
                "lr_head": round(optimizer.param_groups[-1]["lr"], 10),
                "lr_backbone": round(optimizer.param_groups[0]["lr"], 10)
                if len(optimizer.param_groups) > 1 else "",
                "best_val_loss": round(best_val_loss, 6),
                "improved": int(improved),
                "epochs_without_improvement": epochs_without_improvement,
            }
            row.update(gpu_peak_mib())
            system = query_system(run_dir)
            for key in ("ram_used_gib", "ram_total_gib", "disk_free_gib"):
                if key in system:
                    row[key] = system[key]
            if thermal is not None:
                row["gpu_max_temp_c"] = thermal.max_temperature_c
                row["gpu_check_samples"] = thermal.samples
            history.append(row)
            csv_logger.log(row)

            gen_state = (train_loader.generator.get_state()
                         if getattr(train_loader, "generator", None) is not None
                         else None)
            save_checkpoint(ckpt_dir / "last.pt", model=model, optimizer=optimizer,
                            scheduler=scheduler, epoch=epoch + 1,
                            best_val_loss=best_val_loss, cfg=cfg, history=history,
                            global_step=global_step, generator_state=gen_state)
            if improved:
                save_checkpoint(ckpt_dir / "best.pt", model=model, optimizer=optimizer,
                                scheduler=scheduler, epoch=epoch + 1,
                                best_val_loss=best_val_loss, cfg=cfg, history=history,
                                global_step=global_step, generator_state=gen_state)

            log(f"    train loss {tr['loss']:.4f} top1 {tr['top1']:.4f} | "
                f"val loss {va['loss']:.4f} top1 {va['top1']:.4f} "
                f"f1 {va['macro_f1']:.4f} | {row['epoch_secs']:.1f}s "
                f"| best {best_val_loss:.4f} | patience {epochs_without_improvement}/{patience}"
                + (f" | gpu max {thermal.max_temperature_c:.0f}C"
                   if thermal is not None and thermal.max_temperature_c else "")
                + (f" | ram {row['ram_used_gib']:.2f}/{row['ram_total_gib']:.2f} GiB"
                   if "ram_used_gib" in row else "")
                + (f" | disk {row['disk_free_gib']:.2f} GiB free"
                   if "disk_free_gib" in row else ""))

            if epochs_without_improvement >= patience:
                log(f"  early stopping at epoch {epoch + 1} "
                    f"(no val improvement for {patience} epochs)")
                stopped_early = True
                break
    except ThermalStop as exc:
        log("")
        log(f"  THERMAL STOP: {exc}")
        log(f"  last completed epoch is checkpointed in {ckpt_dir}")
        log("  let the machine cool, then resume with --resume <run>/checkpoints/last.pt")
        raise
    except KeyboardInterrupt:
        log("  interrupted: last checkpoint kept, resume with --resume")
        raise

    log(f"  restoring best checkpoint (val loss {best_val_loss:.6f})")
    from .checkpoint import restore
    restore(ckpt_dir / "best.pt", model=model, restore_rng=False)
    return {"best_val_loss": best_val_loss, "epochs_run": len(history),
            "global_step": global_step, "stopped_early": stopped_early,
            "history": history}
