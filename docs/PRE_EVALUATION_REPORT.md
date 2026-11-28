# Final pre-evaluation report — six-model Food-101 comparison

**Status:** prepared, **not executed**. The official test split remains locked.
**Date:** 2026-11-18
**Scope:** E1, E2, E3, E4_L3, E5, E6_L3 — frozen official matrix (D-Q1).
**Authorisation required before any command in §6 is run.**

This report is read-only in effect: no training, fine-tuning, hyperparameter
experiment, source/config change, benchmark or test-set evaluation was performed.
The only test-split interaction was a **metadata-only readiness check** (manifest
rows counted and file existence tested for the 25,250 test entries; no image was
decoded and no model was run). No existing report or artefact was modified.

---

## 1. Frozen official configurations

Each experiment is defined by a YAML file in `configs/`, resolved through
`src/food101/config.py` (approved constants are enforced by `validate_config`,
which raises on any deviation). The resolved configuration and its hash are also
stored inside every run directory as `config_resolved.json`, so the executed
configuration is preserved independently of the YAML files.

### 1.1 Shared frozen values (all six)

| Item | Frozen value |
|---|---|
| Seed | 42 |
| Classes | 101 |
| Input size / eval resize | 128 px / resize-short 147, center-crop 128 |
| Batch size | 64 (grad accumulation 1) |
| Precision | FP32 (AMP disabled) |
| DataLoader | 4 workers, pin_memory, persistent_workers, prefetch 2, shuffle=False at eval |
| Optimizer | AdamW, weight decay 1e-4 |
| Learning rates | head 1e-3, backbone 1e-4 |
| Scheduler | ReduceLROnPlateau(factor 0.1, patience 3, min_lr 1e-6) |
| Loss | CrossEntropyLoss, label smoothing 0.0 |
| Early stopping | monitor `val_loss`, patience 8, `restore_best=True` |
| Dropout | 0.2 (backbone stochastic depth 0.0 for EfficientNetB0) |
| Train augmentation | RandomResizedCrop(scale 0.6–1.0, ratio 0.75–4/3), hflip 0.5, colour jitter b/c/s 0.2, hue 0.02 |
| Normalisation | ImageNet mean/std |
| Checkpoints kept | `best.pt`, `last.pt` |
| Split manifest | `data/splits/splits.csv` (68,175 / 7,575 / 25,250) |

### 1.2 Per-experiment frozen design

| Exp | Config file | Family | Init | Mode | Level | Epoch budget | Params |
|---|---|---|---|---|---:|---:|---:|
| E1 | `configs/E1.yaml` | custom CNN | scratch | scratch | L0 | 50 | 1,199,173 |
| E2 | `configs/E2.yaml` | MobileNetV2 | ImageNet V1 | scratch | L0 | 50 | 2,353,253 |
| E3 | `configs/E3.yaml` | MobileNetV2 | ImageNet V1 | frozen | L0 | 30 | 2,353,253 |
| E4_L3 | `configs/E4_L3.yaml` | MobileNetV2 | ImageNet V1 | finetune | L3 (full backbone) | 30 | 2,353,253 |
| E5 | `configs/E5.yaml` | EfficientNetB0 | ImageNet V1 | frozen | L0 | 30 | 4,136,929 |
| E6_L3 | `configs/E6_L3.yaml` | EfficientNetB0 | ImageNet V1 | finetune | L3 (full backbone) | 30 | 4,136,929 |

### 1.3 Configuration hashes — verified against the approved values

Recomputed today from the live YAML files via `load_config()`; each hash matches
`OFFICIAL_SIGNATURES`/the approved plan and the `config_resolved.json` recorded in
the run directory.

| Exp | Config hash (SHA-256) | Official flag | Budget check |
|---|---|---|---|
| E1 | `b441dc0579b967b7ce61247624dcd0cf1c0dcbb80967db9640854fdac090032a` | true | 50 = 50 |
| E2 | `b519db3e5a383b08548338cd378733d9dd64c387df21c5aa287bdaee6898e76f` | true | 50 = 50 |
| E3 | `63bf0c675b530d4a5ca78195cf3bc837638f637dea900cf7452895607dd469f3` | true | 30 = 30 |
| E4_L3 | `abb4744fc9d98bbe8794178e1afbc4c1e6d2d823a23ac0b37c3f8fdf7c8cf70a` | true | 30 = 30 |
| E5 | `1fcb6b1dfd70743592638e86f9708566bba1cbd6d3f8722110889b77f614e87c` | true | 30 = 30 |
| E6_L3 | `d6dc9adc2210e163e6acca9919f464e6ba2907e66cee261969f5f52dbb2771ae` | true | 30 = 30 |

These six hashes, together with the shared values in §1.1 and the run-directory
`config_resolved.json` copies, are the **frozen protocol** for the final
evaluation. No configuration will be edited before, during or after it.

---

## 2. Best checkpoints — exact paths and SHA-256

All `best.pt` files were re-hashed today (read-only) and loaded on CPU to confirm
identity. In every case `restore_best=True` selected the **minimum validation-loss
epoch**, not the final epoch.

| Exp | Selected checkpoint (absolute path) | Epoch | SHA-256 | Size |
|---|---|---:|---|---:|
| E1 | `D:\projet_dl\outputs\runs\E1_scratch_L0_20261117-223600_b441dc05\checkpoints\best.pt` | 46 | `c0d214d87d306680bf09333eb4b9bdecd8f00cd3afa6c9ded61352c95d73ad50` | 13.8 MB |
| E2 | `D:\projet_dl\outputs\runs\E2_scratch_L0_20261118-012258_b519db3e\checkpoints\best.pt` | 37 | `2bb4fabb131051e2028320b63648113768be791afff3843d5dfa62765c1c5f61` | 27.3 MB |
| E3 | `D:\projet_dl\outputs\runs\E3_frozen_L0_20261118-033459_63bf0c67\checkpoints\best.pt` | 27 | `fa06d35842beacc6eccb4922b385c3718ea3f0f8707f9173a761dc17856a8b6c` | 10.2 MB |
| E4_L3 | `D:\projet_dl\outputs\runs\E4_finetune_L3_20261118-073016_abb4744f\checkpoints\best.pt` | 11 | `5161f9c9d2ba5731c065a4b1feedd97b26165a3881b72aa2109808745500707f` | 27.3 MB |
| E5 | `D:\projet_dl\outputs\runs\E5_frozen_L0_20261118-082659_1fcb6b1d\checkpoints\best.pt` | 30 | `44265ea999809023e411cd93a2f04c826a048acd909d486b91b5856b27b7253a` | 17.1 MB |
| E6_L3 | `D:\projet_dl\outputs\runs\E6_finetune_L3_20261118-093917_d6dc9adc\checkpoints\best.pt` | 4 | `f6ec1fc47575fe43a907ff6a34a56d4705f127dcdd37f74f1551f1985b365ddb` | 47.8 MB |

`last.pt` hashes are recorded as an integrity baseline (they must remain
unchanged after evaluation):

| Exp | last.pt SHA-256 | Epoch |
|---|---|---:|
| E1 | `901ee8c17ebc17956f8fe557e7f433706092a81cf4cf6443c3a1bacc4fbbed5f` | 50 |
| E2 | `4a9744906f918774cf328f390fb17805d8a865763fd8190edcb3c297d66378d3` | 45 |
| E3 | `782a5b7dd566148c87afc2c607594ba4ac6581a7e3d6449477cb1c925c9f66a9` | 30 |
| E4_L3 | `4b959945400d80ae03b0c87956c52df63c88e82540890e2938b1edec16970a14` | 19 |
| E5 | `27afdc3c07a378e55060c40151bfde7e6b8579a72dd7903c690f01ef13ca15b7` | 30 |
| E6_L3 | `9c3e144cc2868feca76d94923ca12dd364659d2b60fd8a33ca108625b0fe3ab6` | 12 |

Model/checkpoint compatibility was verified for all six: the checkpoint
`state_dict` keys and tensor shapes match a freshly built model exactly, so
`evaluate.py` will load each checkpoint strictly.

### 2.1 Validation metrics at the selected checkpoints (reference only)

These are **validation** results. They are recorded here as reference and will be
reported in a separate column/table from test results. The 7,575-image validation
split is already consumed (used for early stopping); it is **not** a held-out
estimate for the final comparison.

| Exp | Selected epoch | Val loss | Val Top-1 | Val Top-5 | Val Macro-F1 |
|---|---:|---:|---:|---:|---:|
| E1 | 46 | 1.447699 | 0.635380 | 0.856370 | 0.632674 |
| E2 | 37 | 1.444243 | 0.643564 | 0.867195 | 0.641165 |
| E3 | 27 | 1.869577 | 0.535710 | 0.786139 | 0.528089 |
| E4_L3 | 11 | 1.356433 | 0.656766 | 0.872871 | 0.656333 |
| E5 | 30 | 1.641992 | 0.588911 | 0.823366 | 0.584653 |
| **E6_L3** | **4** | **1.181263** | **0.698086** | **0.896370** | **0.697771** |

**E6_L3, epoch 4 is the selected best-validation checkpoint.** For transparency:
E6 epoch 10 had a higher validation Top-1 (0.7302) but a worse validation loss
(1.2927) and is **not** the selected checkpoint; under the frozen methodology the
selection criterion is validation loss, and epoch 10 is a diagnostic observation
only. This will be stated in the final results.

---

## 3. Evaluation pipeline capability — one controlled phase

### 3.1 What `scripts/evaluate.py` does

1. Refuses `--split test` unless `--confirm-final-test` is passed (exit code 2).
2. Loads the frozen config (hash re-computed) and the checkpoint (read-only
   `torch.load` + `load_state_dict`).
3. Loads the split from the protected manifest, uses the deterministic eval
   transform (resize-short 147 → center-crop 128 → tensor → ImageNet normalise).
4. Runs a single no-grad pass (`model.eval()`, `shuffle=False`), computing
   cross-entropy loss, Top-1, Top-5, per-class confusion matrix and Macro-F1.
5. Writes results to `--output-dir` (default: checkpoint directory).

It is single-checkpoint by design. The **controlled phase is six sequential
invocations in one session**, each with its own output directory. This is
preferable to a combined script: one model cannot contaminate another's output,
and any failure stops the phase without touching the remaining models.

### 3.2 Readiness verified today

| Check | Result |
|---|---|
| Test rows in manifest | 25,250 |
| Test image files present on disk | 25,250 / 25,250 (0 missing) |
| Manifest hash | `3897ff22099fe5ec2af5dbaa47263574f2119727cb19029c4dd4b0517b288fe2` (unchanged) |
| Existing `eval_test.json` / `predictions_test.csv` anywhere in `outputs/` | none |
| Checkpoint ↔ model compatibility (all six) | keys and shapes match |
| Pretrained weights needed at build time | cached locally (no download) |
| Free disk | 47.84 GiB |
| Peak VRAM observed in training | 2,042 MiB (E6) of 4,096 MiB |
| Peak GPU temperature observed | 88 °C in-loop (94 °C guard) |

Expected phase duration: inference throughput during training was ≥ 300 img/s,
so a 25,250-image pass should take well under a minute of GPU time per model;
including model build and CSV writing, budget **≈ 1–2 min per model, ≈ 10 min
total, hard cap 45 min**. Output volume ≈ 20 MB for all six (predictions CSV
~3 MB each).

### 3.3 Outputs produced per model

For `EXP` in the six experiments, in `outputs\eval\test\<EXP>\`:

- `eval_test.json` — experiment block, `config_hash`, split, resolved checkpoint
  path, `checkpoint_epoch`, `global_step`, `best_val_loss`, metrics
  (`loss`, `top1`, `top5`, `macro_f1`, `n`, `secs`, `img_s`, per-class metrics),
  101×101 confusion matrix, class names, GPU peak memory, weights provenance, env.
- `eval_test.cm.npy` — confusion matrix as NumPy array.
- `predictions_test.csv` — 25,250 rows + header: `relpath, class, label,
  pred_label, pred_class, top1_prob, top5_classes, correct`.

The predictions CSV allows independent re-computation of Top-1, Top-5 and
Macro-F1 for verification.

---

## 4. Test evaluation will not modify training artefacts

**Code-level evidence**

- `scripts/evaluate.py` contains no checkpoint-write path. It calls
  `restore()`, which only `torch.load`s and copies weights into the model
  (`src/food101/training/checkpoint.py`); no optimizer/scheduler is passed, so
  even their state is not touched.
- All writes are `write_json(target)`, `np.save(target.with_suffix(".cm.npy"))`
  and `write_predictions(pred_path, ...)`, all confined to `--output-dir`.
- No training loop, no optimiser step, no RNG restore, no run-directory creation.

**Operational safeguards**

- The phase will use an explicit `--output-dir` for every model
  (`outputs\eval\test\<EXP>`), so **nothing is written inside any run
  directory** — not even an evaluation file.
- Before and after the phase, SHA-256 of all six `best.pt` and all six `last.pt`
  must be identical (values in §2).
- The manifest hash must remain unchanged.
- No file in `outputs/runs/**` may be created, deleted or modified; a directory
  listing/hash comparison before vs after will confirm this.
- Python may create or refresh `__pycache__` bytecode under `src/`. This does not
  touch configs, checkpoints, logs, metrics or reports; set
  `$env:PYTHONDONTWRITEBYTECODE="1"` to suppress it if a pristine tree is
  required.

---

## 5. Safeguards and stop conditions

**Before starting (all must pass)**

1. Explicit owner authorisation for the test phase is on record.
2. AC power connected (evaluation on battery is not permitted).
3. GPU temperature < 85 °C, no other GPU workload running.
4. Free disk ≥ 5 GiB (currently 47.84 GiB).
5. All six config hashes and all six checkpoint hashes match §1.3 / §2.
6. Manifest hash matches `3897ff22…288fe2`.
7. `outputs\eval\test\` does not already contain results for any model
   (prevents accidental double evaluation / overwrite).

**During the phase**

- Run models strictly sequentially, in the fixed order E1 → E2 → E3 → E4_L3 →
  E5 → E6_L3.
- One invocation per model; **no retry**. On any non-zero exit, stop the phase
  and report.
- Do not edit configs, source, checkpoints, logs or reports.
- Do not run any other GPU job concurrently.
- Watch temperature; abort on ≥ 94 °C (train guard threshold) or any OOM.

**After each model (must pass before the next starts)**

- Exit code 0.
- `eval_test.json` exists, `split == "test"`, `n == 25250`.
- `checkpoint_epoch` equals the expected epoch from §2 (46, 37, 27, 11, 30, 4).
- `config_hash` equals the expected hash from §1.3.
- No checkpoint hash or manifest hash change.

**After the phase**

- 6 output directories × 3 files present.
- All 12 checkpoint hashes unchanged; manifest unchanged; run directories
  unchanged.
- Results copied into the final comparison report; validation and test kept in
  separate tables.

---

## 6. Exact evaluation commands (NOT executed)

Run from `D:\projet_dl` in a single PowerShell session, sequentially. Each
command is one model; wait for it to finish before starting the next.

```powershell
$py = "D:\projet_dl\.venv\Scripts\python.exe"
$eval = "D:\projet_dl\scripts\evaluate.py"
$out = "D:\projet_dl\outputs\eval\test"
$env:PYTHONDONTWRITEBYTECODE = "1"

& $py $eval --config "D:\projet_dl\configs\E1.yaml" `
  --checkpoint "D:\projet_dl\outputs\runs\E1_scratch_L0_20261117-223600_b441dc05\checkpoints\best.pt" `
  --split test --confirm-final-test --output-dir "$out\E1"

& $py $eval --config "D:\projet_dl\configs\E2.yaml" `
  --checkpoint "D:\projet_dl\outputs\runs\E2_scratch_L0_20261118-012258_b519db3e\checkpoints\best.pt" `
  --split test --confirm-final-test --output-dir "$out\E2"

& $py $eval --config "D:\projet_dl\configs\E3.yaml" `
  --checkpoint "D:\projet_dl\outputs\runs\E3_frozen_L0_20261118-033459_63bf0c67\checkpoints\best.pt" `
  --split test --confirm-final-test --output-dir "$out\E3"

& $py $eval --config "D:\projet_dl\configs\E4_L3.yaml" `
  --checkpoint "D:\projet_dl\outputs\runs\E4_finetune_L3_20261118-073016_abb4744f\checkpoints\best.pt" `
  --split test --confirm-final-test --output-dir "$out\E4_L3"

& $py $eval --config "D:\projet_dl\configs\E5.yaml" `
  --checkpoint "D:\projet_dl\outputs\runs\E5_frozen_L0_20261118-082659_1fcb6b1d\checkpoints\best.pt" `
  --split test --confirm-final-test --output-dir "$out\E5"

& $py $eval --config "D:\projet_dl\configs\E6_L3.yaml" `
  --checkpoint "D:\projet_dl\outputs\runs\E6_finetune_L3_20261118-093917_d6dc9adc\checkpoints\best.pt" `
  --split test --confirm-final-test --output-dir "$out\E6_L3"
```

**Expected stdout per model** (example E1; values for the other five will differ):

```
E1 [e1/scratch/L0] init=scratch 128px bs=64 fp32  checkpoint epoch 46  global_step 49036  best val loss 1.447699
predictions: D:\projet_dl\outputs\eval\test\E1\predictions_test.csv  (25250 rows)
split=test n=25250 loss=0.xxxx top1=0.xxxx top5=0.xxxx macroF1=0.xxxx
written: D:\projet_dl\outputs\eval\test\E1\eval_test.json
```

The printed `checkpoint epoch`, `global_step` and `best val loss` are the
identity check against §2. Any mismatch means the wrong checkpoint — stop.

---

## 7. Reporting format for the final comparison

**Validation (reference, already consumed for selection) and test (held-out,
single use) will be reported in separate tables.** No test result will be used to
select or adjust a model; selection is already frozen.

Validation table: as in §2.1.

Test table (to be filled after the authorised phase):

| Exp | Test loss | Test Top-1 | Test Top-5 | Test Macro-F1 |
|---|---:|---:|---:|---:|
| E1 | — | — | — | — |
| E2 | — | — | — | — |
| E3 | — | — | — | — |
| E4_L3 | — | — | — | — |
| E5 | — | — | — | — |
| E6_L3 (selected best-val checkpoint: epoch 4) | — | — | — | — |

Notes to include in the final report:

- E6_L3 epoch 4 (val loss 1.181263) is the selected best-validation checkpoint.
- E6 epoch 10's higher validation Top-1 (0.7302) is a diagnostic observation only.
- Test metrics are reported once, from the frozen checkpoints, with no tuning
  afterwards.
- All six models are reported, including the weaker ones (E3, E5), for a
  complete and non-cherry-picked comparison.

---

## 8. Lock status and authorisation gate

| Item | Status |
|---|---|
| Official test split | **LOCKED** — not evaluated |
| Manifest hash | `3897ff22…288fe2` — unchanged |
| Test predictions / metrics on disk | none |
| Training / fine-tuning / HPO | not authorised, not performed |
| Config changes | none |
| Checkpoint / artefact changes | none |
| Final model selection | frozen: E6_L3 epoch 4 (best validation loss) |
| Evaluation commands | prepared in §6, **not run** |

**Awaiting explicit authorisation to run the six commands in §6 as a single
controlled test phase.** No command will be executed, no test image decoded and
no result file created before that authorisation.
