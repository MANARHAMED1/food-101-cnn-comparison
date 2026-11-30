# Execution Guide

**Project:** Food-101 CNN comparison (E1-E6)
**Documented snapshot:** `main`, commit `62728c1`
**Guide date:** 2026-11-30
**Shell:** Windows PowerShell 5.1 or PowerShell 7
**Working directory for every command:** `D:\projet_dl`

This guide lists only commands and arguments that exist in the code. Each
command was checked against `scripts/train.py`, `scripts/evaluate.py`,
`scripts/run_queue.py`, `scripts/monitor_gpu.py`,
`scripts/verify_phase1.py`, `dashboard/app.py` and `dashboard/tests/`.

---

## 1. What you need before running anything

| Requirement | Verified value |
|---|---|
| Python | 3.12.0 |
| PyTorch | 2.7.1+cu118 |
| torchvision | 0.22.1+cu118 |
| CUDA runtime | 11.8 |
| cuDNN | 90100 |
| GPU | NVIDIA GTX 1650 Mobile, 4,096 MiB |
| Driver on reference machine | 512.78 |
| Food-101 images | `D:\datasets\food-101\images\<class>\<id>.jpg` |
| Split manifest | `data/splits/splits.csv` |
| Free disk for outputs | at least 5 GiB (the guard refuses below this during queue runs) |

The code reads the dataset root from `data.root`, whose default is
`D:/datasets/food-101` in `src/food101/config.py`. If your dataset lives
elsewhere, change that default or the relevant YAML value **before** training.
Do not edit a config that already has a trained checkpoint.

---

## 2. Environment setup

### 2.1 Create and activate the virtual environment

```powershell
cd D:\projet_dl
python -m venv .venv
.\.venv\Scripts\Activate.ps1
python --version
```

Expected: `Python 3.12.0`.

### 2.2 Install the CUDA 11.8 PyTorch wheels

```powershell
python -m pip install torch==2.7.1+cu118 torchvision==0.22.1+cu118 `
  --index-url https://download.pytorch.org/whl/cu118
```

This is the pair that works with driver 512.78 on the reference machine. The
project did **not** change the NVIDIA driver. If your driver supports a newer
CUDA runtime, install the matching PyTorch wheels instead, but record the change.

### 2.3 Install the rest of the dependencies

```powershell
python -m pip install -r requirements.txt
```

`requirements.txt` pins `torch==2.7.1+cu118` and
`torchvision==0.22.1+cu118`; they are already satisfied by step 2.2.

### 2.4 Verify the environment

```powershell
python -c "import torch, torchvision; print(torch.__version__); print(torchvision.__version__); print(torch.version.cuda); print(torch.cuda.is_available()); print(torch.backends.cudnn.version())"
nvidia-smi
```

Expected on the reference machine:

```text
2.7.1+cu118
0.22.1+cu118
11.8
True
90100
```

If `torch.cuda.is_available()` is `False`, stop. See Section 10.

---

## 3. Verify the split manifest before training

The manifest hash is pinned in `src/food101/data/splits.py`. Check the file with
PowerShell:

```powershell
(Get-FileHash data\splits\splits.csv -Algorithm SHA256).Hash.ToLower()
```

Expected:

```text
3897ff22099fe5ec2af5dbaa47263574f2119727cb19029c4dd4b0517b288fe2
```

Expected row count (header plus 101,000 data rows):

```powershell
(Get-Content data\splits\splits.csv | Measure-Object -Line).Lines
```

Expected: `101001`.

Split sizes can be checked with:

```powershell
Import-Csv data\splits\splits.csv | Group-Object split |
  Select-Object Name, Count
```

Expected:

```text
train 68175
val    7575
test  25250
```

---

## 4. `scripts/train.py` - training

### 4.1 Argument reference

| Argument | Required | Default | Meaning |
|---|---|---|---|
| `--config PATH` | Yes | - | YAML experiment definition |
| `--resume PATH` | No | none | checkpoint inside `<run>/checkpoints/` |
| `--outputs-root PATH` | No | `outputs/runs` | where new run directories are created |
| `--dry-run` | No | off | build config, data and model, then exit |
| `--smoke` | No | off | tiny subset and few epochs; never a result |
| `--epochs N` | No | none | **only with `--smoke`**; overrides epoch count |
| `--train-limit N` | No | none | deterministic strided train subset |
| `--val-limit N` | No | none | deterministic strided validation subset |
| `--allow-battery` | No | off | bypass the AC-power refusal |
| `--allow-nonofficial` | No | off | permit E4_L1/L2 or E6_L1/L2 |
| `--thermal-threshold C` | No | `94.0` | GPU stop threshold |
| `--no-thermal-guard` | No | off | disable the thermal watchdog |
| `--quiet` | No | off | reduce console output |

The six official configs are `E1`, `E2`, `E3`, `E4_L3`, `E5`, `E6_L3`. The
official epoch budgets are 50 for scratch and 30 for frozen/fine-tune. They are
enforced by `src/food101/config.py`; `--epochs` cannot change a real run.

### 4.2 Dry run (safest first check)

```powershell
python scripts/train.py --config configs/E1.yaml --dry-run
```

What happens:

- loads and validates the YAML;
- checks AC power;
- creates a new run directory under `outputs/runs/`;
- writes `config_resolved.json`, `env.json`, `run_settings.json` and
  `model.json`;
- builds the train/validation datasets and the model;
- exits with code `0` without training.

Expected console content includes the config hash, parameter groups, device and
`dry run: configuration, data pipeline and model built successfully`.

### 4.3 Smoke run

```powershell
python scripts/train.py --config configs/E1.yaml --smoke --epochs 1
```

Defaults set by `--smoke`:

| Setting | Value |
|---|---:|
| training images | 2,000 |
| validation images | 500 |
| epochs | 1 |

The run is labelled `[SMOKE RUN - not a result]`. Never report a smoke run as a
study result.

### 4.4 Train an official experiment

```powershell
python scripts/train.py --config configs/E1.yaml
```

Replace `E1.yaml` with `E2.yaml`, `E3.yaml`, `E4_L3.yaml`, `E5.yaml` or
`E6_L3.yaml`. The script:

- refuses a non-official config with exit code `5`;
- refuses battery power with exit code `2`;
- creates `outputs/runs/<ID>_<mode>_<level>_<timestamp>_<hash8>/`;
- trains until early stopping or the epoch budget;
- restores the best-validation-loss checkpoint;
- writes `summary.json`.

### 4.5 Resume an interrupted run

```powershell
python scripts/train.py --config configs/E1.yaml `
  --resume outputs\runs\<RUN>\checkpoints\last.pt
```

Rules enforced by `scripts/train.py`:

- the checkpoint must be inside `<RUN>\checkpoints\`;
- `<RUN>\checkpoints\last.json` must exist;
- the checkpoint's `config_hash` must equal the current config hash;
- the original run directory is reused;
- `train.log` and `metrics.csv` are appended, not duplicated;
- `config_resolved.json` and `model.json` are not rewritten;
- a `resume_events.jsonl` line is appended.

Resume restores model, optimizer, scheduler, epoch, global step, best validation
loss, Python/NumPy/torch/CUDA RNG state and the train-loader generator state.
Because `persistent_workers=True`, the augmentation stream is not bit-identical
to an uninterrupted run. This is documented in `docs/CHANGE_LOG.md` and is not a
defect.

### 4.6 Train an exploratory config

```powershell
python scripts/train.py --config configs/E4_L1.yaml --allow-nonofficial
```

This is an ablation only. It is not part of the official six-experiment study and
must be labelled non-official in any report.

### 4.7 Exit codes

| Code | Meaning |
|---:|---|
| 0 | Success |
| 2 | Battery power and `--allow-battery` not passed |
| 3 | Checkpoint missing, sidecar missing, or config hash mismatch |
| 4 | Thermal stop at or above the threshold |
| 5 | Non-official config without `--allow-nonofficial` |
| 130 | `KeyboardInterrupt` |

---

## 5. `scripts/evaluate.py` - evaluation

### 5.1 Argument reference

| Argument | Required | Default | Meaning |
|---|---|---|---|
| `--config PATH` | Yes | - | must match the checkpoint's config hash |
| `--checkpoint PATH` | Yes | - | `best.pt` or `last.pt` |
| `--split {val,test}` | No | `val` | evaluation split |
| `--confirm-final-test` | Only for `test` | off | explicit one-time test authorisation |
| `--output-dir PATH` | No | checkpoint directory | where results are written |
| `--no-predictions` | No | off | skip `predictions_<split>.csv` |

### 5.2 Validation evaluation

```powershell
python scripts/evaluate.py --config configs/E6_L3.yaml `
  --checkpoint outputs\runs\<RUN>\checkpoints\best.pt --split val
```

Outputs, next to the checkpoint or in `--output-dir`:

| File | Content |
|---|---|
| `eval_val.json` | aggregate and per-class metrics, confusion matrix, environment |
| `eval_val.cm.npy` | confusion matrix as a NumPy array |
| `predictions_val.csv` | one row per image |

Validation evaluation is safe to repeat. It does not touch the official test
split.

### 5.3 Final test evaluation (once)

```powershell
python scripts/evaluate.py --config configs/E6_L3.yaml `
  --checkpoint outputs\runs\<RUN>\checkpoints\best.pt `
  --split test --confirm-final-test
```

Without `--confirm-final-test`, the script prints a refusal and returns exit
code `2`. The test set was already consumed once for the reported study. Do not
re-run it for model selection, threshold tuning or comparison.

Outputs:

| File | Content |
|---|---|
| `eval_test.json` | metrics, per-class metrics, confusion matrix, environment |
| `eval_test.cm.npy` | confusion matrix |
| `predictions_test.csv` | per-image predictions |
| `integrity_before.json`, `integrity_after.json` | hash evidence (when produced by the recorded protocol) |

`predictions_<split>.csv` columns:

```text
relpath, class, label, pred_label, pred_class, top1_prob, top5_classes, correct
```

---

## 6. `scripts/run_queue.py` - sequential E2-E6 queue

### 6.1 Argument reference

| Argument | Required | Default | Choices |
|---|---|---|---|
| `--start EXP` | No | `E2` | `E2`, `E3`, `E4_L3`, `E5`, `E6_L3` |

### 6.2 Run the queue

```powershell
python scripts\run_queue.py --start E2
```

The queue runs:

```text
E2 -> E3 -> E4_L3 -> E5 -> E6_L3
```

E1 is not in the queue; it was trained separately before the queue started.

What the orchestrator does:

- pre-flight before every run: AC power, GPU at or below 85 degC, at least 5 GiB
  free disk, RAM check, config hash, official flag and epoch budget;
- cooldown to at most 82 degC between runs (maximum 15 min);
- starts `monitor_gpu.py` alongside each training process;
- runs a watcher thread that kills the current run on disk below 5 GiB, battery
  power, or GPU at or above 95 degC;
- stops on non-zero exit or missing `summary.json`;
- writes a failure report and does not proceed;
- never retries, never resumes, never edits configs and never deletes files.

Outputs:

```text
outputs/queue/queue.log
outputs/queue/queue_status.json
outputs/queue/<EXP>_train.log
outputs/monitors/<EXP>_monitor.csv
```

### 6.3 Resume the queue after a false stop

The queue preserves prior status and can be restarted at a later experiment:

```powershell
python scripts\run_queue.py --start E4_L3
```

Use this only when the earlier experiments completed and you have inspected
`queue_status.json`. The queue itself never resumes a partially trained run.

---

## 7. `scripts/monitor_gpu.py` - standalone telemetry

### 7.1 Argument reference

| Argument | Required | Default | Meaning |
|---|---|---|---|
| `--interval SECONDS` | No | `2.0` | seconds between samples |
| `--out PATH` | No | `docs/gpu_thermal_monitor.csv` | output CSV |
| `--threshold C` | No | `94.0` | temperature threshold used for warnings; the training loop owns the actual stop |
| `--disk-path PATH` | No | project root | filesystem to check |
| `--min-disk-gib GIB` | No | `5.0` | free-disk warning threshold |
| `--duration SECONDS` | No | `0.0` | `0` means run until interrupted |

### 7.2 Example

```powershell
python scripts\monitor_gpu.py --interval 2 --duration 3600 `
  --out outputs\monitors\manual.csv
```

The CSV records GPU temperature, utilisation, memory, power, clock, RAM and free
disk. The monitor warns once when free disk falls below the configured minimum.

Do not write a monitor CSV into `docs/` unless you intend to commit it as
evidence; use `outputs/monitors/` for temporary runs.

---

## 8. `scripts/verify_phase1.py` - pipeline verification

### 8.1 Argument reference

| Argument | Required | Default | Meaning |
|---|---|---|---|
| `--sections LIST` | No | all | comma-separated section IDs, for example `S1,S6` |
| `--skip-memory` | No | off | skip direct GPU memory measurements |
| `--json-out PATH` | No | `docs/phase1_verification.json` | machine-readable report path |

### 8.2 Run all sections

```powershell
python scripts\verify_phase1.py
```

Sections:

| Section | Check |
|---|---|
| S0 | Environment and device state |
| S1 | Split manifest hash and deterministic reproduction |
| S2 | Label mapping |
| S3 | Transform shapes, dtypes, ranges, geometry, determinism |
| S4 | Dataset reader and grayscale handling |
| S5 | DataLoader batch integrity and reproducibility |
| S6 | All ten model configurations: parameters, heads, forward pass |
| S7 | Pretrained-weight selection |
| S8 | Frozen vs trainable parameters per level |
| S9 | Pretrained BatchNorm running statistics stay frozen |
| S10 | Optimizer construction, groups and learning rates |
| S11 | ReduceLROnPlateau configuration and behaviour |
| S12 | Direct GPU peak-memory measurement |
| S13 | Checkpoint save, load and exact resume equivalence |
| S14 | Configuration guard rails |
| S15 | Metric implementations against hand-computed values |
| S16 | Resume reuses the run directory and restores full state |
| S17 | Six official configurations; L3 is the full backbone |
| S18 | Thermal monitoring and clean exit |
| S19 | Metrics, evaluation outputs and predictions |

### 8.3 Run a subset without overwriting evidence

```powershell
python scripts\verify_phase1.py --sections S1,S6,S14 `
  --json-out outputs\checks\verify_subset.json
```

The default `--json-out` points at the committed evidence file
`docs/phase1_verification.json`. Use an `outputs/` path when you only want a
local check.

### 8.4 Skip GPU memory probes

```powershell
python scripts\verify_phase1.py --skip-memory
```

Use this on a machine without a CUDA device. Memory sections will not run.

---

## 9. Dashboard

### 9.1 Launch

```powershell
python -m streamlit run dashboard\app.py
```

Expected: Streamlit starts on `http://localhost:8501` and shows seven pages, in
this order:

1. Project Overview
2. Models
3. Test Evaluation
4. Model Comparison
5. Training dynamics
6. Performance & resources
7. Methodological notes

The dashboard reads recorded artefacts only. It does not import torch, does not
instantiate a model and does not read test images.

### 9.2 Dashboard dependencies

```powershell
python -m pip install -r dashboard\requirements.txt
```

The root `requirements.txt` already contains Streamlit 1.67.0 and the other
dashboard packages, so this step is optional in the project environment.

### 9.3 If the results pages report missing artefacts

`outputs/` is not committed. A fresh clone has no runs or evaluations. Copy the
recorded `outputs/` tree into the project, or use the Models page, which reads
committed JSON from `dashboard/assets/figures/` and works without `outputs/`.

---

## 10. Tests

### 10.1 Dashboard test suite

```powershell
python -m unittest discover -s dashboard\tests -v
```

Expected: **50 tests**, all passing.

| File | Tests | Focus |
|---|---:|---|
| `test_loaders.py` | 18 | artefact schemas, hashes, metric consistency |
| `test_metrics.py` | 10 | confusion matrix to metrics reconstruction |
| `test_readonly.py` | 6 | no torch import; protected trees unchanged |
| `test_views.py` | 16 | native rendering of the Models page and pages |

The read-only tests snapshot `outputs/`, `docs/`, `configs/` and `data/`, render
the dashboard, then compare the snapshots. A write would fail the test.

### 10.2 Pipeline verification

```powershell
python scripts\verify_phase1.py
```

This is the S0-S19 suite described in Section 8. It is not a unit-test runner;
it performs end-to-end checks against the real manifest, model factories and
checkpoint machinery.

---

## 11. Full reproduction sequence

This is the order used for the reported study. It assumes the dataset and
manifest already exist.

```powershell
cd D:\projet_dl
.\.venv\Scripts\Activate.ps1

# 1. Environment and data checks
python -c "import torch; print(torch.__version__, torch.cuda.is_available())"
(Get-FileHash data\splits\splits.csv -Algorithm SHA256).Hash.ToLower()

# 2. Dry run
python scripts/train.py --config configs/E1.yaml --dry-run

# 3. Train E1 separately
python scripts/train.py --config configs/E1.yaml

# 4. Train E2-E6 sequentially
python scripts\run_queue.py --start E2

# 5. Validation evaluation for every run
python scripts/evaluate.py --config configs/E1.yaml `
  --checkpoint outputs\runs\<E1_RUN>\checkpoints\best.pt --split val
# ... repeat for E2, E3, E4_L3, E5, E6_L3

# 6. One final test evaluation per model, only after the protocol is frozen
python scripts/evaluate.py --config configs/E1.yaml `
  --checkpoint outputs\runs\<E1_RUN>\checkpoints\best.pt `
  --split test --confirm-final-test
# ... repeat for the other five

# 7. Dashboard and tests
python -m unittest discover -s dashboard\tests -v
python -m streamlit run dashboard\app.py
```

Do not skip step 5. The test pass in step 6 is a one-time event.

---

## 12. Troubleshooting

| Symptom | Likely cause | Action |
|---|---|---|
| `torch.cuda.is_available()` is `False` | PyTorch wheel built for a newer CUDA than the driver | install the cu118 wheels; do not change the driver unless intended |
| `REFUSED: ... is not one of the six official experiments` | exploratory config without override | use an official config, or pass `--allow-nonofficial` and label the result non-official |
| `REFUSED: the official test set may only be evaluated once` | `--split test` without confirmation | evaluate validation first; pass `--confirm-final-test` only when the protocol is frozen |
| `REFUSED: the checkpoint was produced by a different config` | config hash mismatch | use the original config file; do not edit the YAML to match |
| `REFUSED: sidecar metadata missing` | `last.json` / `best.json` missing next to the checkpoint | restore the sidecar from the same run; do not invent it |
| Exit code `4` and `thermal_stop.json` | GPU reached the thermal threshold | let the machine cool, then resume from `checkpoints/last.pt` |
| `CUDA out of memory` | batch/resolution too large, or another GPU process | close other GPU applications; keep batch 64 at 128 px |
| Dashboard reports a missing artefact | `outputs/` absent in a fresh clone | copy the recorded `outputs/` tree; Models page still works |
| Dashboard integrity error | hash or metric mismatch | restore the original artefact; do not edit it |
| One epoch takes hours with normal temperature | transient loader/driver stall (observed once in E3) | check disk health and Windows event logs; do not kill a healthy run immediately |

---

## 13. Commands that must not be used casually

| Command | Why |
|---|---|
| `python scripts/train.py --config configs/E1.yaml --no-thermal-guard` | removes the 94 degC safety stop; not used for the official study |
| `python scripts/train.py --config configs/E1.yaml --allow-battery` | battery throughput is about 0.53x; the official study required AC |
| `python scripts/evaluate.py ... --split test` without confirmation | the script refuses by design; the test set is one-time |
| `python scripts/evaluate.py ... --split test --confirm-final-test` more than once | consumes the held-out estimate again and invalidates the protocol |
| `python scripts\verify_phase1.py` with the default `--json-out` after the study | overwrites `docs/phase1_verification.json`; use an `outputs/` path for a local check |

---

## 14. Where the commands write

| Command | Main output location |
|---|---|
| `train.py` (new run) | `outputs/runs/<RUN>/` |
| `train.py --resume` | the original `outputs/runs/<RUN>/` |
| `evaluate.py` | checkpoint directory, or `--output-dir` |
| `run_queue.py` | `outputs/runs/`, `outputs/queue/`, `outputs/monitors/` |
| `monitor_gpu.py` | `--out` path |
| `verify_phase1.py` | console, plus `--json-out` |
| dashboard | in-memory only; no writes to `outputs/`, `docs/`, `configs/` or `data/` |
| dashboard tests | temporary snapshots and `dashboard/.cache/` (ignored) |
