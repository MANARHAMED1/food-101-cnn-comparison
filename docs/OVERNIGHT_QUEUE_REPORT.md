# Overnight queue report — real Food-101 matrix (E2–E6)

Status: **prepared, not started.** No real training run is launched until the
owner explicitly authorises it. E1 was still running when this document was
written; the running job is never touched.

Owner instruction 2026-11-18: let E1 finish untouched, run only the approved
essential checks and the single E2 smoke test overnight, and wait for explicit
authorisation before the real queue.

---

## 1. Prerequisites before the queue may start

| Gate | Requirement | Where it is proven |
|---|---|---|
| E1 finished | `summary.json` exists; full report delivered | `outputs/runs/E1_scratch_L0_20261117-223600_b441dc05/` |
| Checks | CUDA probe + five dry-runs green | `docs/post_e1_checks.json` |
| Smoke | E2 `--smoke --epochs 1` green, RAM/disk columns present | `outputs/checks/smoke/E2_*` |
| Split integrity | `data/splits/splits.csv` = `3897ff22…288fe2` | recomputed 2026-11-18 |
| Sleep / restart | AC sleep idle 15 min; hibernate 3 h; **pending Windows Update reboot flagged** (read-only check) | per-run pre-flight + this report |
| Thermal | GPU ≤ 82 °C before launch, 94 °C stop armed | per-run pre-flight |
| Disk | ≥ 5 GiB free on D: (currently 33.8 GiB) | monitor + per-epoch row |
| RAM | ≈ 5 GiB free under load is the observed floor | per-epoch row |

## 2. Queue (sequential, one run at a time)

| # | Config | Model / mode | Backbone | VRAM peak (expected) | Epochs (cap) | s/epoch (est.) | Duration (est.) |
|---|---|---|---|---|---|---|---|
| 1 | `configs/E2.yaml` | MobileNetV2 scratch | — | ~1.8 GiB | 50 | 165–195 | **2.3–2.7 h** |
| 2 | `configs/E3.yaml` | MobileNetV2 frozen | full, frozen | ~0.35 GiB | 30 | 50–65 | **0.4–0.55 h** |
| 3 | `configs/E4_L3.yaml` | MobileNetV2 fine-tune | full (`features[0:19]`) | ~1.8 GiB | 30 | 170–200 | **1.4–1.7 h** |
| 4 | `configs/E5.yaml` | EfficientNetB0 frozen | full, frozen | ~0.36 GiB | 30 | 60–75 | **0.5–0.6 h** |
| 5 | `configs/E6_L3.yaml` | EfficientNetB0 fine-tune | full (`features[0:9]`) | ~2.0 GiB | 30 | 195–225 | **1.6–1.9 h** |

Total: **≈ 6.2–7.5 h**, worst case ≈ 8 h including startup and slower epochs.
Early stopping (patience 8 on val loss) may shorten any run; it cannot extend
past 50 epochs. E1 already provides the sixth model if accepted as official
(see §7).

### Exact commands

Run from `D:\projet_dl`. One run per authorisation; the next run never starts
automatically.

```powershell
# 1) E2
.\.venv\Scripts\python.exe scripts\train.py --config configs\E2.yaml

# 2) E3
.\.venv\Scripts\python.exe scripts\train.py --config configs\E3.yaml

# 3) E4_L3
.\.venv\Scripts\python.exe scripts\train.py --config configs\E4_L3.yaml

# 4) E5
.\.venv\Scripts\python.exe scripts\train.py --config configs\E5.yaml

# 5) E6_L3
.\.venv\Scripts\python.exe scripts\train.py --config configs\E6_L3.yaml
```

Second terminal, started once the run directory is printed:

```powershell
.\.venv\Scripts\python.exe scripts\monitor_gpu.py --interval 2 --min-disk-gib 5 `
  --out outputs\runs\<RUN_DIR>\monitor_system.csv
```

### Fixed configuration (guard-enforced, identical in all six runs)

| Item | Value |
|---|---|
| Resolution / eval resize | 128 px / 147 px short side, centre crop 128 |
| Batch size / precision | 64 / FP32 (AMP measurably slower on this GPU) |
| Seed | 42 |
| Optimiser | AdamW, wd 1e-4; scratch & frozen head lr 1e-3; fine-tune backbone 1e-4 + head 1e-3 |
| Scheduler | ReduceLROnPlateau ×0.1, patience 3, min_lr 1e-6 |
| Loss | CrossEntropyLoss, label smoothing 0.0 |
| Augmentation | RandomResizedCrop 128, hflip, ColorJitter 0.2/0.2/0.2/0.02 |
| Early stopping | val_loss, patience 8, restore best |
| Epoch cap | 50 (E1/E2) / 30 (E3–E6), per family/mode table |
| Config hashes | E2 `b519db3e…`, E3 `63bf0c67…`, E4_L3 `abb4744f…`, E5 `1fcb6b1d…`, E6_L3 `d6dc9adc…` |

Pretrained weights are already cached locally; no download is expected.

## 3. Stop conditions and actions

| Trigger | Behaviour | Action |
|---|---|---|
| GPU ≥ 94 °C (pre-flight) | exit 4, no training starts, `thermal_stop.json` | wait for cool-down, then resume when authorised |
| GPU ≥ 94 °C (in-loop) | stops after last completed epoch, checkpoint already written, exit 4 | cool to ≤ 82 °C, resume same run |
| Battery power | exit 2 before any work | reconnect AC; run again |
| Non-official config | exit 5 | do not override; report |
| Resume hash mismatch / bad checkpoint | exit 3 | do not edit configs; report |
| No val improvement for 8 epochs | clean early stop, `best.pt` restored | normal completion; next experiment needs authorisation |
| Disk < 5 GiB | monitor warns once; per-epoch `disk_free_gib` records it | stop the queue, report; **no automatic deletion** |
| RAM exhausted / CUDA OOM | run aborts with traceback, log preserved | report before any change; approved batch sizes are the fallback |
| Any instability or unexpected error | stop and report (D-Q6) | no driver/CUDA/PyTorch/power changes |

Resume always reuses the same run directory (D-Q3):

```powershell
.\.venv\Scripts\python.exe scripts\train.py --config configs\<CONFIG>.yaml `
  --resume outputs\runs\<RUN_DIR>\checkpoints\last.pt
```

## 4. Artefacts preserved per run

`config_resolved.json`, `env.json`, `model.json`, `run_settings.json`,
`metrics.csv`, `train.log`, `checkpoints/best.pt` + `best.json`,
`checkpoints/last.pt` + `last.json`, `summary.json`, `resume_events.jsonl`
(if resumed), `thermal_stop.json` (if stopped), `monitor_system.csv`.
Checkpoint SHA-256 values are recorded in the per-run report.

## 5. Monitoring during every run

- In-loop: 94 °C guard sampled every 100 steps and at each epoch boundary.
- Per epoch: GPU peak temperature, peak VRAM (allocated/reserved), system RAM
  used/total, free disk — written to `metrics.csv` and `train.log`.
- Independent: 1 Hz+ CSV with GPU temperature, utilisation, VRAM, RAM, disk and
  an `above_threshold` flag.

## 6. Estimated wall-clock plan (if authorised in this order)

| Block | Duration | Cumulative |
|---|---|---|
| E2 | 2.3–2.7 h | 2.3–2.7 h |
| E3 | 0.4–0.55 h | 2.7–3.25 h |
| E4_L3 | 1.4–1.7 h | 4.1–4.95 h |
| E5 | 0.5–0.6 h | 4.6–5.55 h |
| E6_L3 | 1.6–1.9 h | 6.2–7.45 h |

## 7. Open decision: E1

The E1 run that is finishing uses the official config
(`b441dc05…`), the full 68,175 / 7,575 splits, the 50-epoch budget and the
thermal guard. It is protocol-identical to a real E1, except that RAM/disk
per-epoch columns start only with E2 (E1 is covered from ~epoch 34 by
`monitor_system.csv`).

- **Recommended:** accept it as official E1 → queue starts at E2 (table above).
- **Alternative:** re-run E1 first (`--config configs\E1.yaml`, ≈ 2.5 h) for a
  perfectly uniform artefact set → total ≈ 11.5–13 h.

## 8. Authorization

Nothing below is executed automatically:

1. Owner reviews `docs/post_e1_checks.json`, the E1 report and this document.
2. Owner states: “authorize E2” (or a different order).
3. Only then is the exact command above launched; on completion the run is
   reported and the queue waits again.

The official test split stays locked; final test evaluation happens once, after
all six runs are complete and configurations are frozen,
with `--confirm-final-test`.
