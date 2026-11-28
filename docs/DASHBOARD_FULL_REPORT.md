# Food-101 Experiment Study — End-to-End Project Report

This document compiles, in chronological order, every report produced during the Food-101 study: the scientific audit, the E6 review, the pre-evaluation and final evaluation of the six models on the test set, the dashboard dependency installation, the dashboard implementation plan and report, and the dashboard refinement to the course requirements. It is a read-only compilation; no experiment, metric or artefact was regenerated or modified to produce it.

## Table of contents

- Part 1 — Scientific audit of the data and experiments
- Part 2 — E6 (EfficientNetB0 fine-tuned) scientific review
- Part 3 — Pre-evaluation report (before the single test pass)
- Part 4 — Final evaluation report (authoritative test results)
- Part 5 — Dashboard dependency installation
- Part 6 — Dashboard implementation plan
- Part 7 — Dashboard implementation report
- Part 8 — Dashboard refinement report (course requirements)
- Appendix A — Experiment summary table
- Appendix B — Test metrics (authoritative)
- Appendix C — File inventory of the dashboard
- Appendix D — Test suite inventory


---

# Part 1 — Scientific audit of the data and experiments

_Source: docs/SCIENTIFIC_AUDIT_REPORT.md_

# Scientific audit — Food-101 six-model matrix (E1–E6)

**Type:** read-only audit. No training, configuration, source code or result file was modified, created or deleted by this audit (the only new files are this report and its data companion `docs/SCIENTIFIC_AUDIT_DATA.json`). The official test split was not opened or evaluated.

**Audit date:** 2026-11-18
**Scope:** E1 (Custom CNN scratch), E2 (MobileNetV2 scratch), E3 (MobileNetV2 frozen), E4_L3 (MobileNetV2 fine-tune, full backbone), E5 (EfficientNetB0 frozen), E6_L3 (EfficientNetB0 fine-tune, full backbone).

---

## 1. Integrity verification — run directories, checkpoints, hashes

All six official run directories exist and contain the full artefact set
(`config_resolved.json`, `env.json`, `model.json`, `run_settings.json`,
`metrics.csv`, `train.log`, `summary.json`, `checkpoints/best.pt`,
`checkpoints/last.pt`, `checkpoints/best.json`, `checkpoints/last.json`).
Every experiment's configuration hash matches the approved official hash, the
`official` flag is `True`, and the resolved epoch budget matches the approved
plan (E1/E2 = 50, E3–E6 = 30).

| Exp | Run directory (suffix) | Config hash | Official | Epoch budget (approved → resolved) | Artefacts complete |
|---|---|---|---|---|---|
| E1 | `E1_scratch_L0_20261117-223600_b441dc05` | `b441dc05…` | yes | 50 → 50 | yes |
| E2 | `E2_scratch_L0_20261118-012258_b519db3e` | `b519db3e…` | yes | 50 → 50 | yes |
| E3 | `E3_frozen_L0_20261118-033459_63bf0c67` | `63bf0c67…` | yes | 30 → 30 | yes |
| E4_L3 | `E4_finetune_L3_20261118-073016_abb4744f` | `abb4744f…` | yes | 30 → 30 | yes |
| E5 | `E5_frozen_L0_20261118-082659_1fcb6b1d` | `1fcb6b1d…` | yes | 30 → 30 | yes |
| E6_L3 | `E6_finetune_L3_20261118-093917_d6dc9adc` | `d6dc9adc…` | yes | 30 → 30 | yes |

Checkpoint integrity (SHA-256, non-destructive `torch.load` on CPU):

| Exp | best.pt epoch / best_val_loss | last.pt epoch | best.pt == reported best epoch? |
|---|---|---|---|
| E1 | 46 / 1.447699 | 50 | yes |
| E2 | 37 / 1.444243 | 45 | yes |
| E3 | 27 / 1.869577 | 30 | yes |
| E4_L3 | 11 / 1.356433 | 19 | yes |
| E5 | 30 / 1.641992 | 30 | yes |
| E6_L3 | 4 / 1.181263 | 12 | yes |

`restore_best=True` worked in every case: `best.pt` always carries the epoch of the
minimum validation loss, never the final epoch. Global step counters are strictly
monotonic in every `metrics.csv` (no duplicated or missing epochs). No
`NaN`/`Inf` values appear in any metric. No run contains a `thermal_stop.json`
or `resume_events.jsonl` — no thermal stop and no resume occurred in any run.

## 2. Reported metrics correspond to best validation checkpoints

Confirmed for all six. `summary.json` `best_val_loss` equals the minimum
`val_loss` in `metrics.csv`, and the checkpoint metadata (`epoch`,
`best_val_loss`) agrees with it to six decimals. The final-epoch row is
correctly *not* the reported best. This is the intended behaviour of
`restore_best=True` and is verified by direct checkpoint inspection.

## 3. Training/validation curves

| Exp | Train loss (ep1 → best ep) | Val loss (ep1 → best → final) | Train top-1 (final) | Val top-1 (best / final) | Train–val top-1 gap (final) |
|---|---|---|---|---|---|
| E1 | 4.04 → 1.06 | 3.62 → 1.4477 (ep46) → 1.4538 | 0.7078 | 0.6354 / 0.6325 | 0.0753 |
| E2 | 4.04 → 0.72 | 3.62 → 1.4442 (ep37) → 1.4493 | 0.7935 | 0.6436 / 0.6461 | 0.1474 |
| E3 | 2.59 → 1.84 | 2.16 → 1.8696 (ep27) → 1.8775 | 0.5295 | 0.5357 / 0.5314 | −0.0019 |
| E4_L3 | 2.79 → 0.32 | 2.74 → 1.3564 (ep11) → 1.4592 | 0.9004 | 0.6568 / 0.6974 | 0.2030 |
| E5 | 1.9 → 1.37 | 2.08 → 1.6420 (ep30) → 1.6420 | 0.6332 | 0.5889 / 0.5889 | 0.0443 |
| E6_L3 | 1.6 → 0.19 | 2.74 → 1.1813 (ep4) → 1.3293 | 0.9429 | 0.6981 / 0.7253 | 0.2176 |

Observations:
- **E1, E2**: smooth monotonic improvement, then plateau and mild degradation after the best epoch. Validation loss and top-1 move together.
- **E3, E5** (frozen backbones): validation tracks training closely (gap ≈ 0 / 0.04). No overfitting signature. E5 is still improving at epoch 30 (best = final epoch), i.e. it did not plateau within its 30-epoch budget.
- **E4, E6** (fine-tuning): training loss falls well below validation loss after the best epoch; validation loss rises while training loss keeps falling — clear overfitting. E6 is the extreme case (best epoch 4).

## 4. Early-stopping behaviour

| Exp | Budget | Epochs run | Best epoch | Patience limit | Stopped early? | Trigger reason |
|---|---|---|---|---|---|---|
| E1 | 50 | 50 | 46 | 8 | no | ran full budget (max patience reached 5) |
| E2 | 50 | 45 | 37 | 8 | yes | 8 epochs without val-loss improvement (ep 37 → 45) |
| E3 | 30 | 30 | 27 | 8 | no | max patience only 4 |
| E4_L3 | 30 | 19 | 11 | 8 | yes | 8 epochs without improvement (ep 11 → 19) |
| E5 | 30 | 30 | 30 | 8 | no | max patience only 4; best = final epoch |
| E6_L3 | 30 | 12 | 4 | 8 | yes | 8 epochs without improvement (ep 4 → 12) |

Early stopping (monitor = val_loss, patience 8, restore best) behaved exactly as
specified in all three stopped runs. Learning-rate reductions (ReduceLROnPlateau,
factor 0.1, patience 3) occurred at:
- E1: ep 25 (1e-3→1e-4), ep 38 (1e-4→1e-5), ep 50 (1e-5→1e-6)
- E2: ep 36, 41, 45
- E4_L3: ep 15 (1e-3→1e-4), ep 19 (1e-4→1e-5)
- E6_L3: ep 8 (1e-3→1e-4), ep 12 (1e-4→1e-5)
- E3: ep 8 only; E5: ep 11 and 23.

Note a subtle but expected effect: in E6, val top-1 kept rising (0.698 → 0.730 by
epoch 10) while val loss worsened — the network became over-confident on wrong
predictions, so top-1 can improve even as calibration/loss degrade. This is why
monitoring `val_loss` (not top-1) for early stopping is the approved choice.

## 5. Overfitting, stability and abnormal training

**Overfitting assessment (train top-1 − val top-1 at the final epoch):**
- E3: −0.002 (none — frozen backbone, head only)
- E5: 0.044 (mild, acceptable)
- E1: 0.075 (mild)
- E2: 0.147 (moderate)
- E4_L3: 0.203 (significant)
- E6_L3: 0.218 (significant)

Fine-tuning runs (E4, E6) overfit markedly after their best epoch; frozen runs
(E3, E5) do not. This is expected for full-backbone fine-tuning on a 101-class
dataset and is exactly what `restore_best` protects against.

**Abnormalities found:**
1. **E3 epoch 23 took ~2.8 h** (10,035 s, ~6.8 img/s) versus the normal ~2.2 min.
   GPU stayed ≤ 82 °C throughout (monitor peak 82 °C), no thermal stop, no OOM,
   no traceback. Training recovered in epoch 24 and completed all 30 epochs.
   Cause unknown (likely a transient data-loader stall or driver hiccup). No data
   loss; checkpoint integrity verified. **Flagged for awareness, not a failure.**
2. **E4 orchestrator false-stop** (my tooling, not training): the queue reported
   "summary.json missing" although E4 exited 0 with a complete summary and
   checkpoints. Root cause: a run-directory glob mismatch (`E4_L3_*` vs the
   actual `E4_finetune_L3_*`). Fixed in `scripts/run_queue.py` (now uses the
   pre-run directory set). E4's artefacts verified intact; no data affected.
3. **E6 stopped at epoch 12** with best epoch 4. This is a legitimately early
   stop (patience 8) but the model peaked very early. Worth reviewing before
   final test evaluation (see §8). No rule was violated.

**Stability (all six):** no `NaN`/`Inf`, no tracebacks, no `ERROR`, no thermal
stops, no resumes, monotonic global-step counters, consistent checkpoint sizes,
GPU peak temperatures 82–88 °C (all below the 94 °C threshold), VRAM within
approved budgets (max 2,042 MiB on E6, under 4,096 MiB).

## 6. Official test split — never accessed

- `docs/splits.csv` and `data/splits/splits.csv` hash identically:
  `3897ff22099fe5ec2af5dbaa47263574f2119727cb19029c4dd4b0517b288fe2`
  (101,000 rows: 68,175 train / 7,575 val / 25,250 test).
- No `predictions_test.csv` or `eval_test.json` exists anywhere under `outputs/`.
- The token "test" appears **zero times** in every training log (E1–E6).
- No run invoked `evaluate.py` on the test split. Final test evaluation remains
  locked behind `--confirm-final-test`.

## 7. Run directories, configuration hashes and actual durations

| Exp | Run directory | Config hash | Epochs (run / budget) | Early stop | Training duration (sum of epoch_secs) | Wall-clock (from queue log) |
|---|---|---|---|---|---|---|
| E1 | `E1_scratch_L0_20261117-223600_b441dc05` | `b441dc05…` | 50 / 50 | no | 8,741.6 s (2 h 25 m) | ~2 h 43 m (22:36 → 01:01:30) |
| E2 | `E2_scratch_L0_20261118-012258_b519db3e` | `b519db3e…` | 45 / 50 | yes (ep 37) | 7,897.7 s (2 h 11 m) | 2 h 12 m 01 s |
| E3 | `E3_frozen_L0_20261118-033459_63bf0c67` | `63bf0c67…` | 30 / 30 | no | 14,105.3 s (3 h 55 m) | 3 h 55 m 16 s |
| E4_L3 | `E4_finetune_L3_20261118-073016_abb4744f` | `abb4744f…` | 19 / 30 | yes (ep 11) | 3,331.1 s (55 m) | 55 m 46 s |
| E5 | `E5_frozen_L0_20261118-082659_1fcb6b1d` | `1fcb6b1d…` | 30 / 30 | no | 4,321.1 s (1 h 12 m) | 1 h 12 m 19 s |
| E6_L3 | `E6_finetune_L3_20261118-093917_d6dc9adc` | `d6dc9adc…` | 12 / 30 | yes (ep 4) | 2,624.1 s (43 m) | 43 m 58 s |
| **Queue total** | | | | | 32,279.3 s (8 h 58 m) | 9 h 0 m 22 s |

Peak GPU temperature across the whole matrix: 89 °C (E1 monitor) / 88 °C (E1 in-loop);
queue peak 87 °C (E2, E4, E6). Peak VRAM reserved: 2,042 MiB (E6). Peak system RAM:
12.99 GiB (E3 monitor). Minimum free disk during the queue: 47.84 GiB (E6).

## 8. E1 status — preliminary vs. official

The run at `E1_scratch_L0_20261117-223600_b441dc05` was launched on 2026-11-17 22:36
and completed all 50 epochs (exit code 0, `summary.json` present, `stopped_early: false`).

- It used the **official** configuration (`b441dc05…`), the full approved splits
  (68,175 / 7,575), the 50-epoch budget, seed 42, FP32, and the thermal guard
  (max 88 °C, no thermal stop).
- It is **protocol-identical** to a real E1. The only difference is historical
  labelling ("preliminary") and that RAM/disk per-epoch columns were added
  mid-run (epochs ~34–50 are covered by `monitor_system.csv`, 1,265 samples).
- Its results are consistent with the matrix (best val loss 1.4477, top-1 0.6354).

**Audit conclusion:** the completed 50-epoch run should be treated as the **official
E1 baseline**. No re-run is required. If a perfectly uniform artefact set (RAM/disk
columns in every epoch of `metrics.csv`) is desired, an E1 re-run would cost ~2.5 h,
but it is not scientifically necessary.

## 9. Issues discovered

1. **E3 epoch 23 stall** (~2.8 h, ~6.8 img/s) — cause unknown; no safety trigger;
   recovered. (§5, item 1)
2. **E4 orchestrator false-stop** — tooling bug, not a training failure; fixed.
   (§5, item 2)
3. **E6 peaked at epoch 4** and stopped at epoch 12. Scientifically valid under the
   approved early-stopping rule, but the model overfit rapidly. **Recommend review
   before final test evaluation** (see §10).
4. **E5 never plateaued** (best = final epoch 30) — it used its full budget without
   converging; acceptable under the approved 30-epoch cap for frozen models.
5. **E3 val-loss vs top-1 optimum mismatch** (val loss min ep 27, val top-1 max ep 21)
   and **E4/E6** (val top-1 kept rising after val loss plateaued) — expected
   consequence of optimising val loss; not a defect.

No NaN/Inf, no OOM, no thermal stop, no resume, no checkpoint corruption, no
test-set access.

## 10. Recommended next step (not executed)

Do **not** run final test evaluation yet. Recommended sequence:

1. **Review E6** (best epoch 4, 12 epochs total, severe overfitting). Decide whether
   to accept it as-is (approved rules were followed) or investigate the learning
   rate / fine-tuning schedule. No change without authorisation.
2. Freeze all six configurations and record final config hashes (already match
   `OFFICIAL_SIGNATURES`).
3. Only then, run final test evaluation **once**, with `--confirm-final-test`,
   on the locked test split (25,250 images), for the selected model(s).
4. Dashboard / reporting work can proceed in parallel; it does not affect results.

**Current best validation model: E6_L3** (val loss 1.1813, top-1 0.6981, top-5 0.8964,
macro-F1 0.6978) — but final model selection and test evaluation are **not** authorised
by this audit. Await explicit instruction.


---

# Part 2 — E6 (EfficientNetB0 fine-tuned) scientific review

_Source: docs/E6_SCIENTIFIC_REVIEW.md_

# Focused scientific review — E6_L3 (EfficientNetB0 fine-tune, full backbone)

**Type:** read-only inspection. No training, fine-tuning, benchmarking, configuration
or source-code change, and no access to the official test split. No existing
report or artefact was modified.

**Date:** 2026-11-18
**Run directory:** `outputs/runs/E6_finetune_L3_20261118-093917_d6dc9adc`
**Config hash:** `d6dc9adc2210e163e6acca9919f464e6ba2907e66cee261969f5f52dbb2771ae`
**Budget:** 30 epochs (approved); ran 12 (early stop). Backbone: `features[0:9]`
(4,007,548 params), head 129,381 params. Two AdamW groups: backbone 1e-4,
head 1e-3. Precision FP32, batch 64, 128 px, seed 42.

---

## 1. All 12 epochs (training and validation curves)

| Ep | train loss | train top1 | val loss | val top1 | val top5 | macro-F1 | lr_head | epoch s | pat | T°C |
|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 1 | 1.8529 | 0.5321 | 1.3605 | 0.6473 | 0.8676 | 0.6426 | 0.001 | 258.5 | 0 | 84 |
| 2 | 1.2486 | 0.6689 | 1.2209 | 0.6824 | 0.8916 | 0.6841 | 0.001 | 215.3 | 0 | 85 |
| 3 | 1.0227 | 0.7200 | 1.2309 | 0.6815 | 0.8877 | 0.6798 | 0.001 | 217.4 | 1 | 85 |
| 4 | 0.8594 | 0.7600 | **1.1813** | 0.6981 | 0.8964 | 0.6978 | 0.001 | 215.8 | 0 | 87 |
| 5 | 0.7255 | 0.7911 | 1.2015 | 0.6991 | 0.8970 | 0.6971 | 0.001 | 215.2 | 1 | 87 |
| 6 | 0.6213 | 0.8170 | 1.2382 | 0.6949 | 0.8935 | 0.6950 | 0.001 | 215.0 | 2 | 87 |
| 7 | 0.5341 | 0.8414 | 1.2177 | 0.7065 | 0.9030 | 0.7055 | 0.001 | 214.7 | 3 | 87 |
| 8 | 0.4573 | 0.8606 | 1.2658 | 0.7026 | 0.8993 | 0.7021 | 0.0001 | 214.6 | 4 | 87 |
| 9 | 0.2571 | 0.9218 | 1.2589 | 0.7257 | 0.9097 | 0.7259 | 0.0001 | 214.7 | 5 | 87 |
| 10 | 0.2174 | 0.9330 | 1.2927 | 0.7302 | 0.9105 | 0.7289 | 0.0001 | 214.3 | 6 | 87 |
| 11 | 0.2021 | 0.9364 | 1.2954 | 0.7283 | 0.9101 | 0.7276 | 0.0001 | 214.3 | 7 | 87 |
| 12 | 0.1869 | 0.9429 | 1.3293 | 0.7253 | 0.9110 | 0.7251 | 0.00001 | 214.4 | 8 | 87 |

**Observation (epoch 1 → 4):** rapid improvement. Validation loss falls from 1.3605 to
1.1813 (−13.2%), val top-1 from 0.6473 to 0.6981, top-5 0.8676 → 0.8964,
macro-F1 0.6426 → 0.6978. Training top-1 reaches 0.7600. The first two epochs
account for most of the gain (1.3605 → 1.2209 → 1.1813).

**Observation (epoch 4 → 12):** validation loss rises monotonically
1.1813 → 1.3293 (+0.1480, +12.5%), while training loss falls 0.8594 → 0.1869
(−78%) and training top-1 rises 0.7600 → 0.9429. Validation top-1 still creeps
up to 0.7302 (epoch 10) before easing to 0.7253 (epoch 12); val top-5 peaks at
0.9110 (epoch 12). Macro-F1 peaks at 0.7289 (epoch 10).

## 2. What happened after the best epoch (epoch 4)

- Epoch 5: val loss 1.2015 (first increase), val top-1 0.6991 (essentially flat).
- Epochs 6–7: val loss 1.2382 → 1.2177 (oscillating, no new best), val top-1
  0.6949 → 0.7065.
- Epoch 8: first LR reduction (0.001 → 0.0001). Val loss 1.2658, val top-1 0.7026.
  No recovery.
- Epochs 9–11: val loss 1.2589 → 1.2954, val top-1 0.7257 → 0.7283 (top-1
  still rising despite worsening loss).
- Epoch 12: second LR reduction (0.0001 → 0.00001). Val loss 1.3293 (worst so
  far), val top-1 0.7253. Early stopping triggers (patience 8 exhausted).

The LR reductions at epochs 8 and 12 did not recover validation performance; val
loss never returned below 1.1813.

## 3. Epoch 4 vs epoch 12 comparison

| Metric | Epoch 4 (best) | Epoch 12 (final) | Change |
|---|---:|---:|---:|
| train loss | 0.8594 | 0.1869 | −78.3% |
| train top-1 | 0.7600 | 0.9429 | +0.1829 |
| val loss | 1.1813 | 1.3293 | +0.1480 (+12.5%) |
| val top-1 | 0.6981 | 0.7253 | +0.0272 (+3.9%) |
| val top-5 | 0.8964 | 0.9110 | +0.0146 |
| macro-F1 | 0.6978 | 0.7251 | +0.0273 |
| lr_head | 0.001 | 0.00001 | ×1/100 |
| train–val top-1 gap | 0.0619 | 0.2176 | +0.1557 |

## 4. Overfitting — observations vs. hypotheses

**Observations (directly from the data):**
- Validation loss increases monotonically from epoch 4 to epoch 12.
- Training loss decreases monotonically and training top-1 rises to 0.9429.
- The train–validation top-1 gap grows from 0.0619 to 0.2176.
- Validation top-1 and macro-F1 continue to rise slightly (0.6981 → 0.7302 peak)
  while validation loss worsens — a divergence between ranking accuracy and
  calibrated loss.
- Early stopping (monitor = val_loss, patience 8) triggers at epoch 12.

**Hypotheses (interpretations, not directly observed):**
- *H1 — Memorisation.* The model increasingly memorises training-set specifics
  after epoch 4, improving training metrics while degrading generalisation
  (rising val loss). Supported by the widening train–val gap and falling
  training loss.
- *H2 — Over-confidence / poor calibration.* The rising val top-1 alongside
  rising val loss suggests the model becomes over-confident on wrong
  predictions (high softmax on incorrect classes), which top-1 masks but
  cross-entropy captures. This is consistent with the observed divergence.
- *H3 — Learning rate too high for full-backbone fine-tuning.* The initial
  1e-3 (head) / 1e-4 (backbone) may be aggressive for EfficientNetB0's 4.0 M
  backbone parameters; the LR reductions at epochs 8 and 12 were reactive and
  did not recover val loss. A lower initial LR might have produced a more
  stable trajectory. This is a hypothesis — it was not tested.
- *H4 — Capacity vs. data.* EfficientNetB0 (4.0 M backbone params) has nearly
  twice MobileNetV2's backbone (2.2 M) and overfit faster (best epoch 4 vs
  E4's best epoch 11). Capacity alone does not explain it (E4 also overfit),
  but it is consistent with H3.

**Conclusion (observation):** the evidence supports overfitting from epoch 4
onward. The hypotheses above are plausible explanations but were not
experimentally isolated.

## 5. Learning-rate history and early-stopping events

- Epochs 1–7: lr_head = 0.001 (no reduction; val loss oscillating 1.18–1.27).
- Epoch 8: ReduceLROnPlateau reduces 0.001 → 0.0001 (3 epochs without val-loss
  improvement after epoch 4/5).
- Epochs 9–11: lr = 0.0001; val loss 1.2589 → 1.2954; no recovery.
- Epoch 12: second reduction 0.0001 → 0.00001; val loss 1.3293 (worst). Early
  stopping triggers (patience 8 exhausted from best epoch 4). `best.pt` = epoch 4.
- No LR reduction recovered validation performance; the damage was done by
  epoch 4–5.

## 6. Comparison with E4_L3 (best checkpoints and validation metrics)

| Metric (best checkpoint) | E6_L3 (ep 4) | E4_L3 (ep 11) | Difference |
|---|---:|---:|---:|
| Val loss | 1.1813 | 1.3564 | −0.1751 (E6 better) |
| Val top-1 | 0.6981 | 0.6568 | +0.0413 (E6 better) |
| Val top-5 | 0.8964 | 0.8729 | +0.0235 (E6 better) |
| Macro-F1 | 0.6978 | 0.6563 | +0.0415 (E6 better) |
| Train top-1 (at best) | 0.7600 | 0.7611 | ≈ 0 |
| Train–val gap (at best) | 0.0619 | 0.1043 | E6 better (less overfit at best) |
| Epochs to best | 4 | 11 | E6 faster |
| Peak temp | 87 °C | 87 °C | equal |
| Peak VRAM reserved | 2,042 MiB | 1,812 MiB | E6 +230 MiB |

**Observation:** E6's best checkpoint outperforms E4's best checkpoint on every
validation metric, with a smaller train–val gap and fewer epochs to convergence.
E6 also has a larger backbone (4.0 M vs 2.2 M params) and higher VRAM (2,042 vs
1,812 MiB), both within the approved budgets.

**Caveat:** E6's advantage is at the best checkpoint only. At the final epoch,
E6's val loss (1.3293) is still better than E4's final (1.4592), but both
degraded. E6's final top-1 (0.7253) exceeds E4's final (0.6974), but E6's
final gap (0.2176) exceeds E4's (0.2030).

## 7. Train–validation gap clarification

The **21.8% gap (0.2176)** reported in the audit is calculated at the **final
epoch (epoch 12)**, not at the best checkpoint. This distinction matters:

| Epoch | Train top-1 | Val top-1 | Gap |
|---|---:|---:|---:|
| 4 (best checkpoint) | 0.7600 | 0.6981 | **0.0619** |
| 12 (final / early-stop) | 0.9429 | 0.7253 | **0.2176** |

At the best checkpoint (epoch 4), the gap is a modest 6.2%, comparable to or
better than E1 (7.5%), E2 (14.7%) and E4 (10.4%). The large 21.8% gap is a
consequence of the post-best overfitting (epochs 5–12), which is discarded by
`restore_best=True`. The reported model (epoch-4 checkpoint) has a reasonable gap.

## 8. Is E6's best checkpoint a scientifically reasonable candidate?

**Yes, with explicit caveats.**

Supporting evidence:
- Lowest validation loss of all six experiments (1.1813), best top-1 (0.6981),
  top-5 (0.8964) and macro-F1 (0.6978) at the best checkpoint.
- Smallest train–val gap among fine-tuned models at the best checkpoint (0.0619).
- Converged in only 4 epochs on a pretrained EfficientNetB0 — efficient use of
  the backbone's ImageNet features.
- No thermal, OOM, or instability events; GPU peak 87 °C, VRAM 2,042 MiB
  (within budget).
- `best.pt` verified: epoch 4, best_val_loss 1.181263, SHA-256
  `f6ec1fc47575fe43a907ff6a34a56d4705f127dcdd37f74f1551f1985b365ddb`.

Caveats:
- The model peaked at epoch 4 and degraded for 8 subsequent epochs. This
  indicates the fine-tuning trajectory is **fragile**: a slightly different
  seed, learning rate or epoch count could shift the optimum. The result is
  sensitive to hyperparameters.
- The val-loss optimum (epoch 4) and val-top-1 optimum (epoch 10) disagree,
  meaning "best model" depends on the chosen metric. The approved monitor is
  val_loss, so epoch 4 is the designated best, but this discrepancy should be
  documented.
- The 21.8% final-epoch gap, while discarded, shows the model's capacity to
  overfit is high. A lower initial learning rate or additional regularisation
  might have produced a more stable fine-tuned model, but testing this requires
  a new authorised experiment.
- EfficientNetB0's larger capacity (vs MobileNetV2) likely contributes to the
  rapid overfitting; this is a capacity-vs-data trade-off, not a defect.

**Conclusion:** E6's epoch-4 checkpoint is the strongest validation performer in
the matrix and a scientifically defensible candidate, provided the rapid
overfitting is documented and not overstated. It is **not** the only
reasonable candidate (E4's best checkpoint is more stable but weaker; E1/E2 are
strong baselines).

## Recommendation

1. **Do not run final test evaluation yet.**
2. Decide on E6: either (a) accept the epoch-4 checkpoint as-is under the
   approved methodology (best val loss), or (b) authorise a follow-up experiment
   with a lower learning rate / stronger regularisation to test whether a more
   stable fine-tuned EfficientNetB0 can be obtained. Option (b) would add
   ~3–4 h and is not required for the comparison.
3. If accepting E6 as-is, proceed to final test evaluation **once**, with
   `--confirm-final-test`, on the locked test split, for the selected model(s).
4. Report both val-loss-best (epoch 4) and val-top-1-best (epoch 10) metrics in
   the final comparison to avoid cherry-picking.

Awaiting your explicit authorisation. No test evaluation or further training
has been started.


---

# Part 3 — Pre-evaluation report (before the single test pass)

_Source: docs/PRE_EVALUATION_REPORT.md_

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


---

# Part 4 — Final evaluation report (authoritative test results)

_Source: docs/FINAL_EVALUATION_REPORT.md_

# Final test evaluation report — six-model Food-101 comparison

**Status:** completed — single authorised pass, all six models evaluated on the
official test split, no retries, no incidents.
**Date:** 2026-11-18, 14:06:52 → 14:16:38 (wall clock 9 min 46 s).
**Authorisation:** explicit owner approval of `docs/PRE_EVALUATION_REPORT.md` §6.
**Scope:** E1, E2, E3, E4_L3, E5, E6_L3 at their recorded best-validation
checkpoints, with frozen configurations.

No training, resuming, fine-tuning, hyperparameter search or configuration change
was performed. The test split was evaluated exactly once. Dashboard development
and further experiments were not started.

---

## 1. Execution summary

Pre-flight passed on every condition: AC power connected, GPU 48 °C, 47.84 GiB
free disk, manifest hash unchanged, six config hashes and six checkpoint hashes
verified, output directories empty.

| # | Exp | Exit | n | Checkpoint epoch | Inference time | Throughput | Gate |
|---:|---|---:|---:|---:|---:|---:|---|
| 1 | E1 | 0 | 25,250 | 46 | 113.1 s | 223 img/s | PASS |
| 2 | E2 | 0 | 25,250 | 37 | 62.9 s | 402 img/s | PASS |
| 3 | E3 | 0 | 25,250 | 27 | 63.9 s | 395 img/s | PASS |
| 4 | E4_L3 | 0 | 25,250 | 11 | 64.9 s | 389 img/s | PASS |
| 5 | E5 | 0 | 25,250 | 30 | 65.0 s | 389 img/s | PASS |
| 6 | E6_L3 | 0 | 25,250 | 4 | 64.0 s | 395 img/s | PASS |

E1's longer first pass (113 s vs ~64 s) is GPU/loader warm-up on the first
invocation, not a data or model difference.

Post-phase state: GPU 63 °C, 47.82 GiB free disk, no thermal stop, no OOM, no
nonzero exit, no retry. Peak reserved GPU memory reported by the runs was
220 MiB (E1) to 446 MiB (E5).

Each model's stdout/stderr is preserved as `eval_stdout.log` in its output
directory.

---

## 2. Test results (primary comparison)

Official test split, 25,250 images, one pass per model, deterministic eval
transform (resize-short 147 → center-crop 128), FP32, batch 64, `shuffle=False`.

| Rank | Exp | Test loss | Test Top-1 | Test Top-5 | Test Macro-F1 |
|---:|---|---:|---:|---:|---:|
| 1 | **E6_L3** | **0.917208** | **0.751881** | **0.928752** | **0.751653** |
| 2 | E4_L3 | 1.087235 | 0.708594 | 0.912436 | 0.708212 |
| 3 | E2 | 1.145279 | 0.695485 | 0.905109 | 0.694086 |
| 4 | E1 | 1.151234 | 0.694416 | 0.900436 | 0.692479 |
| 5 | E5 | 1.379807 | 0.633941 | 0.867960 | 0.630789 |
| 6 | E3 | 1.586038 | 0.586178 | 0.834376 | 0.579422 |

The ranking is identical on all four metrics: **E6_L3 > E4_L3 > E2 > E1 > E5 > E3**.

- **E6_L3** leads by +4.33 pp Top-1, +1.63 pp Top-5, +4.34 pp Macro-F1 and
  −0.170 loss over the runner-up E4_L3.
- **E1 vs E2** differ by only 0.11 pp Top-1 (0.6944 vs 0.6955) and 0.16 pp
  Macro-F1 — within sampling noise.
- Macro-F1 tracks Top-1 closely for every model (≤ 0.66 pp below), indicating
  balanced per-class performance rather than a few dominant classes.

**Approximate 95% confidence interval for Top-1** (binomial, n = 25,250) is
±0.0053 to ±0.0061. Differences smaller than ~1.1 pp should not be treated as
meaningful from Top-1 alone. The E6→E4 gap (4.3 pp) and the E4→E5 gap (7.5 pp)
are well outside this band; E1/E2 are statistically indistinguishable.

---

## 3. Validation results (separate, reference only)

These values were used for checkpoint selection and early stopping and are **not**
a held-out final estimate. They are reported separately from test and were not
recomputed after test evaluation.

| Exp | Selected epoch | Val loss | Val Top-1 | Val Top-5 | Val Macro-F1 |
|---|---:|---:|---:|---:|---:|
| E1 | 46 | 1.447699 | 0.635380 | 0.856370 | 0.632674 |
| E2 | 37 | 1.444243 | 0.643564 | 0.867195 | 0.641165 |
| E3 | 27 | 1.869577 | 0.535710 | 0.786139 | 0.528089 |
| E4_L3 | 11 | 1.356433 | 0.656766 | 0.872871 | 0.656333 |
| E5 | 30 | 1.641992 | 0.588911 | 0.823366 | 0.584653 |
| **E6_L3** | **4** | **1.181263** | **0.698086** | **0.896370** | **0.697771** |

**E6_L3 epoch 4 is the selected best-validation checkpoint.** E6 epoch 10 had a
higher validation Top-1 (0.7302) but a worse validation loss (1.2927); under the
frozen selection rule (minimum validation loss) epoch 10 is a **diagnostic
observation only**, not the selected checkpoint. The test result in §2 is from
epoch 4.

---

## 4. Test vs validation

| Exp | Δ loss | Δ Top-1 (pp) | Δ Top-5 (pp) | Δ Macro-F1 (pp) |
|---|---:|---:|---:|---:|
| E1 | −0.2965 | +5.90 | +4.41 | +5.98 |
| E2 | −0.2990 | +5.19 | +3.79 | +5.29 |
| E3 | −0.2835 | +5.05 | +4.82 | +5.13 |
| E4_L3 | −0.2692 | +5.18 | +3.96 | +5.19 |
| E5 | −0.2622 | +4.50 | +4.46 | +4.61 |
| E6_L3 | −0.2641 | +5.38 | +3.24 | +5.39 |

Every model scores 4.5–6.0 pp higher on test than on validation, with lower test
loss. The shift is systematic across all six models rather than model-specific.

**Verified split composition:** the 7,575-image validation set is a disjoint
stratified holdout from the official Food-101 **train** split (all 7,575 rows
appear in `meta/train.txt`, none in `meta/test.txt`); the 25,250-image test set is
exactly the official test split (all rows in `meta/test.txt`, none in
`train.txt`). There is zero overlap between train, validation and test.

**Hypothesis (not established here):** Food-101's training images are known to
contain more label noise than its test images. If so, a validation set drawn from
train would be intrinsically harder than the official test set, producing the
observed uniform positive shift. This does not affect the comparison: all six
models were evaluated with the same manifest, transform, checkpoint-selection
rule and single test pass. No post-test tuning was performed.

---

## 5. Integrity verification (before = after)

### 5.1 Configurations

All six resolved configuration hashes were identical before and after the phase,
and each `eval_test.json` records the same hash that was used at training time.

| Exp | Config hash | Before | After |
|---|---|---|---|
| E1 | `b441dc05…090032a` | ok | ok |
| E2 | `b519db3e…98e76f` | ok | ok |
| E3 | `63bf0c67…7dd469f3` | ok | ok |
| E4_L3 | `abb4744f…c8cf70a` | ok | ok |
| E5 | `1fcb6b1d…614e87c` | ok | ok |
| E6_L3 | `d6dc9adc…b2771ae` | ok | ok |

### 5.2 Checkpoints (SHA-256 recorded before and after)

| Exp | best.pt SHA-256 (unchanged) | last.pt SHA-256 (unchanged) |
|---|---|---|
| E1 | `c0d214d87d306680bf09333eb4b9bdecd8f00cd3afa6c9ded61352c95d73ad50` | `901ee8c17ebc17956f8fe557e7f433706092a81cf4cf6443c3a1bacc4fbbed5f` |
| E2 | `2bb4fabb131051e2028320b63648113768be791afff3843d5dfa62765c1c5f61` | `4a9744906f918774cf328f390fb17805d8a865763fd8190edcb3c297d66378d3` |
| E3 | `fa06d35842beacc6eccb4922b385c3718ea3f0f8707f9173a761dc17856a8b6c` | `782a5b7dd566148c87afc2c607594ba4ac6581a7e3d6449477cb1c925c9f66a9` |
| E4_L3 | `5161f9c9d2ba5731c065a4b1feedd97b26165a3881b72aa2109808745500707f` | `4b959945400d80ae03b0c87956c52df63c88e82540890e2938b1edec16970a14` |
| E5 | `44265ea999809023e411cd93a2f04c826a048acd909d486b91b5856b27b7253a` | `27afdc3c07a378e55060c40151bfde7e6b8579a72dd7903c690f01ef13ca15b7` |
| E6_L3 | `f6ec1fc47575fe43a907ff6a34a56d4705f127dcdd37f74f1551f1985b365ddb` | `9c3e144cc2868feca76d94923ca12dd364659d2b60fd8a33ca108625b0fe3ab6` |

### 5.3 Run directories and manifest

- Full recursive size + mtime snapshots of all six run directories were taken
  before the phase: **no file was added, removed or modified** in any of them
  (11–12 files each, byte-for-byte unchanged).
- Split manifest hash: `3897ff22099fe5ec2af5dbaa47263574f2119727cb19029c4dd4b0517b288fe2`
  before and after — unchanged.
- All evaluation writes were confined to `outputs\eval\test\<EXP>`.
- Per-model integrity records are stored next to the results as
  `integrity_before.json` and `integrity_after.json`.

### 5.4 Independent metric verification

Macro-F1 was recomputed from each `predictions_test.csv` (25,250 rows,
`label` vs `pred_label`, 101 classes) and matches `eval_test.json` exactly in all
six cases (agreement < 1e-9). Row counts are 25,250 for every model.

### 5.5 Readiness-check disclosure (as previously reported)

Before authorisation, readiness was verified with a **metadata-only** check:
manifest rows were counted and file existence was tested for all 25,250 test
entries. No image was decoded, no model was run and no output was produced in
that step. During the authorised phase, the test images were decoded exactly once
per model, as the intended evaluation.

---

## 6. Output inventory

```
D:\projet_dl\outputs\eval\test\<EXP>\
    eval_test.json          aggregate + per-class metrics, 101x101 confusion matrix,
                            config hash, checkpoint path/epoch, env, memory
    eval_test.cm.npy        confusion matrix (NumPy)
    predictions_test.csv    25,250 rows: relpath, class, label, pred_label,
                            pred_class, top1_prob, top5_classes, correct
    eval_stdout.log         preserved stdout/stderr of the run
    integrity_before.json   pre-run config/checkpoint/manifest hashes + run snapshot
    integrity_after.json    post-run hashes, metrics, immutability check
```

Total output ≈ 21 MB across the six directories. No other location was written.

---

## 7. Selected checkpoint and reporting statement

**E6_L3, epoch 4** (EfficientNetB0, full-backbone fine-tune) is the selected
best-validation checkpoint: validation loss 1.181263, Top-1 0.698086, Top-5
0.896370, Macro-F1 0.697771. Its test result is loss 0.917208, Top-1 0.751881,
Top-5 0.928752, Macro-F1 0.751653.

The higher validation Top-1 at E6 epoch 10 (0.7302) remains a documented
diagnostic observation only; epoch 10 was not selected and was not evaluated on
test.

Validation and test metrics are kept in separate tables (§2 and §3). No test
result was used to select, adjust or re-rank a model — the selection was frozen
before the test pass.

---

## 8. Incidents, deviations and limitations

- **Incidents:** none. No failed gate, no nonzero exit, no retry, no thermal
  event, no OOM, no abnormal PC behaviour.
- **Deviation:** none from the authorised §6 commands. Outputs went only to
  `outputs\eval\test\<EXP>`.
- **Limitation:** GPU temperature was sampled before and after the phase (48 °C →
  63 °C) rather than logged continuously; the 25,250-image passes are short and
  light (≤ 446 MiB reserved), and no thermal signal appeared.
- **Limitation:** E1/E2 are statistically indistinguishable on Top-1; their
  ordering (E2 ahead of E1 by 0.11 pp) should not be over-interpreted.
- **Scope:** single seed (42) per experiment; no repeated runs, so no
  seed-variance estimate is available.

---

## 9. Phase verdict and lock state

| Item | Status |
|---|---|
| Authorised test phase | completed, all six models |
| Test split access | exactly one pass per model; now consumed |
| Re-running test evaluation | **not authorised** — would compromise the single-use protocol |
| Training / fine-tuning / HPO | not authorised, not performed |
| Configuration / checkpoint / split changes | none |
| Validation and test reporting | strictly separated |
| Dashboard development | not started |

**Recommendation:** treat the §2 table as the final held-out comparison, with
E6_L3 (epoch 4) as the best-performing model and E4_L3 second. Further work
(reporting, dashboard, or new experiments) requires separate authorisation; the
test set must not be re-evaluated for model selection or tuning.


---

# Part 5 — Dashboard dependency installation

_Source: docs/DASHBOARD_DEPENDENCY_INSTALL_REPORT.md_

# Dashboard dependency installation report

**Date:** 2026-11-18
**Scope:** Step 1 only - install the three approved dashboard packages into the
existing project venv.
**Interpreter:** `D:\projet_dl\.venv\Scripts\python.exe` (Python 3.12.0).
**System Python:** not used.
**Dashboard implementation:** not started.

---

## 1. Approved target

Option B was approved to preserve the audited environment:

```
streamlit==1.67.0
plotly==6.9.0
pandas==3.0.3
```

Streamlit 1.67.0 declares `pillow<14,>=9.2.0`, so the existing Pillow 13.0.0 is
kept. Streamlit 1.59.2 would have required a Pillow downgrade to 12.3.0 and was
therefore rejected.

## 2. Pre-installation resolver check

A final dry run was executed immediately before installation:

```powershell
.\.venv\Scripts\python.exe -m pip install --dry-run `
  --upgrade-strategy only-if-needed `
  --report <temp>\pip_dryrun_final.json `
  "streamlit==1.67.0" "plotly==6.9.0" "pandas==3.0.3"
```

Result:

| Check | Result |
|---|---|
| Existing packages proposed for change | **none** |
| New packages proposed | 29 |
| torch / torchvision / numpy / pillow in install list | none |
| Planned command accepted | yes |

## 3. Installation command

```powershell
.\.venv\Scripts\python.exe -m pip install --upgrade-strategy only-if-needed `
  "streamlit==1.67.0" "plotly==6.9.0" "pandas==3.0.3"
```

Outcome: `Successfully installed` 29 new packages; no uninstall, downgrade or
upgrade of any existing package.

## 4. Before/after inventory comparison

| Metric | Before | After |
|---|---:|---:|
| Installed distributions | 16 | 45 |
| Existing packages changed | - | **0** |
| Existing packages missing | - | **0** |
| New packages added | - | 29 |
| `pip check` | clean | **clean** |

The full before/after diff was computed from two `pip freeze` captures. All 16
pre-existing distributions retained their exact recorded versions.

### 4.1 Pre-existing packages (all unchanged)

```
filelock==4.2.4
fsspec==2026.9.0
Jinja2==3.1.6
MarkupSafe==3.0.3
mpmath==1.3.0
networkx==3.7
numpy==2.5.4
packaging==26.3
pillow==13.0.0
PyYAML==6.0.2
setuptools==78.1.0
sympy==1.14.0
torch==2.7.1+cu118
torchvision==0.22.1+cu118
typing_extensions==4.16.0
wheel==0.48.0
```

### 4.2 New packages (29)

```
altair==6.3.0
anyio==4.16.0
attrs==26.1.0
certifi==2026.10.23
charset-normalizer==3.5.2
click==8.5.1
h11==0.16.0
idna==3.20
itsdangerous==2.2.0
jsonschema==4.26.0
jsonschema-specifications==2025.9.1
narwhals==2.29.0
pandas==3.0.3
plotly==6.9.0
protobuf==7.36.2
pyarrow==26.0.1
pydeck==0.9.3
python-dateutil==4.0.0
python-multipart==0.0.34
referencing==0.37.0
requests==2.34.2
rpds-py==2026.9.1
starlette==1.10.0
streamlit==1.67.0
tzdata==2026.6
urllib3==2.8.0
uvicorn==0.54.0
watchdog==7.1.0
websockets==17.4
```

## 5. Post-installation verification

| Requirement | Result |
|---|---|
| `pip check` | **No broken requirements found** |
| Streamlit | **1.67.0** |
| Plotly | **6.9.0** |
| Pandas | **3.0.3** |
| Pillow | **13.0.0** (unchanged) |
| NumPy | **2.5.4** (unchanged) |
| PyTorch | **2.7.1+cu118** (unchanged) |
| Torchvision | **0.22.1+cu118** (unchanged) |
| CUDA available | **True** (`torch.version.cuda = 11.8`) |
| GPU detected | **NVIDIA GeForce GTX 1650** |
| Streamlit CLI | **1.67.0** (`python -m streamlit --version`) |
| All 16 previous packages exact | **True** |

Additional smoke checks:

- `import streamlit`, `plotly`, `pandas`, `numpy`, `torch`, `torchvision` all
  succeed on the venv interpreter.
- Existing project modules import normally: `food101.config`, `food101.data`,
  `food101.models`, `food101.evaluation.metrics`.
- `load_config("configs/E6_L3.yaml")` returns hash `d6dc9adc2210...` with
  `official = True`, matching the approved configuration.

## 6. Full post-installation inventory (45 distributions)

```
altair==6.3.0
anyio==4.16.0
attrs==26.1.0
certifi==2026.10.23
charset-normalizer==3.5.2
click==8.5.1
filelock==4.2.4
fsspec==2026.9.0
h11==0.16.0
idna==3.20
itsdangerous==2.2.0
Jinja2==3.1.6
jsonschema==4.26.0
jsonschema-specifications==2025.9.1
MarkupSafe==3.0.3
mpmath==1.3.0
narwhals==2.29.0
networkx==3.7
numpy==2.5.4
packaging==26.3
pandas==3.0.3
pillow==13.0.0
plotly==6.9.0
protobuf==7.36.2
pyarrow==26.0.1
pydeck==0.9.3
python-dateutil==4.0.0
python-multipart==0.0.34
PyYAML==6.0.2
referencing==0.37.0
requests==2.34.2
rpds-py==2026.9.1
setuptools==78.1.0
starlette==1.10.0
streamlit==1.67.0
sympy==1.14.0
torch==2.7.1+cu118
torchvision==0.22.1+cu118
typing_extensions==4.16.0
tzdata==2026.6
urllib3==2.8.0
uvicorn==0.54.0
watchdog==7.1.0
websockets==17.4
wheel==0.48.0
```

## 7. Project artefacts

No project source code, configuration, checkpoint, split, evaluation output or
official report was modified during Step 1. The only repository change is this
new report file.

## 8. Status

Step 1 passed every condition. Dashboard implementation has **not** started.
Awaiting the next instruction.


---

# Part 6 — Dashboard implementation plan

_Source: docs/DASHBOARD_IMPLEMENTATION_PLAN.md_

# Dashboard Implementation Plan (Phase 2)

**Status:** audit complete, plan proposed, **no implementation started**.
**Date:** 2026-11-18
**Scope:** read-only visualisation of the frozen six-experiment Food-101 matrix.
**Authorisation:** this document is for review. Dashboard code will be written only
after explicit approval, and dependencies will be installed only after separate
explicit approval.

During this audit nothing was trained, evaluated, modified or installed. The only
file created is this plan. All reads were of existing artefacts.

---

## 1. Audit summary

| Question | Answer |
|---|---|
| Experiment artefacts complete? | Yes, all six official runs have summary, metrics, config, logs, checkpoints. |
| Training/validation curves available? | Yes, per epoch in `metrics.csv` / `summary.json`. |
| Test metrics available? | Yes, one JSON per model under `outputs/eval/test/<EXP>/`. |
| Per-class test metrics available? | Yes, 101-element precision/recall/F1/support arrays plus 101x101 confusion matrix. |
| Test predictions available? | Yes, 25,250-row CSV per model (top-1 + top-5 only). |
| Resource measurements available? | Yes per epoch for GPU/VRAM/throughput; RAM/disk for E2-E6, partial for E1. |
| Streamlit / Plotly / Pandas in project venv? | **No - all three missing.** Present in the system Python, not in `.venv`. |
| Any test re-evaluation needed? | **No.** Every required test visual can be built from stored artefacts. |

The dashboard therefore needs **no PyTorch import and no model instantiation**.
That is a design constraint, not an implementation detail: it guarantees the
dashboard cannot rerun inference by accident.

---

## 2. Environment and dependency audit

Project interpreter: `D:\projet_dl\.venv\Scripts\python.exe` (Python 3.12.0, 64-bit).
The venv was created with `include-system-site-packages = false`.

| Package | In `.venv` | Version | Needed by dashboard |
|---|---|---|---|
| numpy | yes | 2.5.4 | yes (confusion matrix) |
| Pillow | yes | 13.0.0 | no |
| torch | yes | 2.7.1+cu118 | **no - must not be imported** |
| torchvision | yes | 0.22.1+cu118 | **no** |
| streamlit | **no** | - | yes (UI) |
| plotly | **no** | - | yes (charts) |
| pandas | **no** | - | yes (tables) |
| pytest | no | - | no (stdlib `unittest` will be used) |
| PyYAML | yes | installed | optional only |

System Python (`C:\Users\user\AppData\Local\Programs\Python\Python312\python.exe`),
which is **not** the project environment, happens to have:

| Package | System version |
|---|---|
| streamlit | 1.59.2 |
| plotly | 6.9.0 |
| pandas | 3.0.3 |
| numpy | 2.4.2 |

**Recommendation:** install the three missing packages into the project venv so the
dashboard shares the audited environment. Using the system Python would split the
project across two environments with different numpy/torch stacks and is not
recommended. Nothing will be installed until approved.

Proposed command (after approval; `--upgrade-strategy only-if-needed` avoids
touching existing packages):

```powershell
D:\projet_dl\.venv\Scripts\python.exe -m pip install --upgrade-strategy only-if-needed `
  "streamlit==1.59.2" "plotly==6.9.0" "pandas==3.0.3"
```

Pinning to the versions already demonstrated on this machine reduces risk. If pip
reports a dependency conflict with numpy 2.5.4, the install stops and is reported;
no silent upgrade of torch/numpy will be accepted.

---

## 3. Relevant project structure (audited)

```
D:\projet_dl\
├── configs\                       E1.yaml ... E6_L3.yaml (frozen)
├── data\splits\splits.csv         protected manifest, 101,000 rows
├── docs\                          official reports + audit evidence
├── outputs\
│   ├── runs\<RUN>\                one directory per training run
│   │   ├── config_resolved.json
│   │   ├── env.json
│   │   ├── model.json
│   │   ├── run_settings.json
│   │   ├── metrics.csv
│   │   ├── train.log
│   │   ├── summary.json
│   │   ├── monitor_system.csv     (E1 only)
│   │   └── checkpoints\best.pt, last.pt, best.json, last.json
│   ├── monitors\<EXP>_monitor.csv (E2-E6, 2 s samples)
│   ├── queue\queue.log            start/finish timestamps
│   └── eval\test\<EXP>\
│       ├── eval_test.json
│       ├── eval_test.cm.npy
│       ├── predictions_test.csv
│       ├── eval_stdout.log
│       └── integrity_before/after.json
├── scripts\                       train/evaluate/queue/monitor/verify
└── src\food101\                   library code
```

The official six run directories (older exploratory runs also exist and are
ignored by the dashboard registry):

| Exp | Run directory |
|---|---|
| E1 | `E1_scratch_L0_20261117-223600_b441dc05` |
| E2 | `E2_scratch_L0_20261118-012258_b519db3e` |
| E3 | `E3_frozen_L0_20261118-033459_63bf0c67` |
| E4_L3 | `E4_finetune_L3_20261118-073016_abb4744f` |
| E5 | `E5_frozen_L0_20261118-082659_1fcb6b1d` |
| E6_L3 | `E6_finetune_L3_20261118-093917_d6dc9adc` |

---

## 4. Artefact inventory: exact paths and formats

### 4.1 Per-epoch training metrics

`outputs\runs\<RUN>\metrics.csv` - one row per completed epoch.

Columns (all six): `epoch, global_step, train_loss, train_top1, train_secs,
train_img_s, val_loss, val_top1, val_top5, val_macro_f1, val_secs, epoch_secs,
lr_head, lr_backbone, best_val_loss, improved, epochs_without_improvement,
peak_alloc_mib, peak_reserved_mib, gpu_max_temp_c, gpu_check_samples`.

Optional columns: `ram_used_gib, ram_total_gib, disk_free_gib` (E2-E6 only).
`lr_backbone` is populated only for two-group fine-tuning runs (E4_L3, E6_L3);
it is empty for single-group runs. E1 has 50 rows, E2 45, E3 30, E4_L3 19,
E5 30, E6_L3 12.

### 4.2 Run summary

`outputs\runs\<RUN>\summary.json`

Keys: `best_val_loss, epochs_run, global_step, stopped_early, history, thermal`.
`history` repeats every `metrics.csv` row. `thermal` holds `threshold_c`,
`max_temperature_c`, `samples`, `last` (timestamp and GPU state). This is the
authoritative source for early stopping and duration calculations.

`outputs\runs\<RUN>\checkpoints\best.json` - `epoch`, `global_step`,
`best_val_loss`, `experiment`, `config_hash`, `history`, `extra`. Used to confirm
that the selected epoch is the minimum-validation-loss epoch.

### 4.3 Frozen configuration and model metadata

- `config_resolved.json` - resolved config plus `_source` and `_hash`.
- `model.json` - parameter counts: `total`, `trainable`, `frozen`,
  `backbone_total`, `backbone_trainable`, `head_total`, `head_trainable`, `level`.
- `env.json` - Python/torch/CUDA/GPU metadata recorded at training time.
- `run_settings.json` - `smoke`, `epochs_override`, `resumed`, thermal settings.

### 4.4 Final test evaluation (authoritative, single pass)

`outputs\eval\test\<EXP>\eval_test.json` (~116 KB each).

Keys: `experiment, config_hash, split, checkpoint, checkpoint_epoch, global_step,
best_val_loss, metrics, confusion_matrix, class_names, memory, weights, env`.

`metrics` contains: `loss, top1, top5, n, secs, img_s, macro_f1, macro_precision,
macro_recall, per_class_precision[101], per_class_recall[101],
per_class_f1[101], per_class_support[101]`.

Confusion matrix is 101x101 row-major with true class as row, predicted class as
column; every matrix sums to 25,250. `eval_test.cm.npy` stores the same matrix as
int64. `class_names` order is identical to the manifest label order (verified for
all six).

`predictions_test.csv` - 25,250 rows plus header: `relpath, class, label,
pred_label, pred_class, top1_prob, top5_classes, correct`. Top-5 classes are a
pipe-separated string; there are no full 101-way probabilities.

### 4.5 Resource monitoring

- `outputs\runs\E1_scratch_L0_20261117-223600_b441dc05\monitor_system.csv`:
  1,542 samples, 2026-11-18T00:20:43 to 01:18:35 (late part of the run only).
- `outputs\monitors\<EXP>_monitor.csv` for E2-E6: 2 s sampling, 1,270-3,810
  samples each, covering the whole run.
- Columns: `timestamp, elapsed_s, temperature_c, utilization_pct,
  memory_used_mib, memory_total_mib, power_w, clock_mhz, above_threshold,
  ram_used_gib, ram_total_gib, disk_free_gib`.

### 4.6 Timing

`outputs\queue\queue.log` contains per-experiment `STARTING` and
`finished with exit code` timestamps for E2-E6. E1 predates the queue; its wall
clock is derived from the run-directory timestamp and the last thermal sample.
E4's `queue_status.json` entry is incomplete (known false-stop tooling bug), but
its run artefacts and the queue log finish line are complete.

### 4.7 Dataset facts

- `data\splits\splits.csv` - split, class, label, relpath; 68,175 train /
  7,575 val / 25,250 test; 675 / 75 / 250 per class.
- `D:\datasets\food-101\meta\train.txt` (75,750) and `test.txt` (25,250).
- `docs\dataset_dimensions.csv` - 101,000 rows with width, height, format, mode,
  bytes (clean CSV; suitable for an optional resolution profile).
- `docs\dataset_samples.png` - static sample grid (optional overview visual).

`docs\dataset_stats.txt` contains encoding artefacts in places; it will **not** be
parsed for UI text. Its facts are either recomputed from the manifest/meta files or
stated once with an explicit source citation.

---

## 5. Feature feasibility matrix

Legend: **Available** = direct from artefacts; **Derived** = computed from stored
artefacts without new inference; **Partial** = some experiments/fields missing;
**Unavailable** = no artefact, will be documented not fabricated.

### Page 1 - Project overview

| Feature | Status | Source |
|---|---|---|
| Dataset overview, classes, images | Available | manifest + meta lists |
| Split sizes and per-class balance | Available | manifest |
| Three architectures | Available | `model.json`, `config_resolved.json` |
| Six experimental configurations | Available | `config_resolved.json` |
| Best model and test metrics | Available | `eval_test.json` (E6_L3) |
| Methodology summary | Available | curated text from official reports |
| Dataset sample grid | Available | `docs/dataset_samples.png` (optional) |
| Resolution profile | Available | `docs/dataset_dimensions.csv` (optional, cached) |

### Page 2 - Training analysis

| Feature | Status | Source |
|---|---|---|
| Training / validation loss | Available | `metrics.csv` |
| Training / validation Top-1 | Available | `metrics.csv` |
| Learning rate (head) | Available | `metrics.csv: lr_head` |
| Learning rate (backbone) | Partial | E4_L3, E6_L3 only |
| Multi-experiment selection | UI feature | - |
| Best checkpoint vs final epoch | Available | `summary.json`, `best.json`, `metrics.csv` |

### Page 3 - Model comparison

| Feature | Status | Source |
|---|---|---|
| Validation loss / Top-1 / Top-5 / Macro-F1 | Available | `metrics.csv` at best epoch |
| Test loss / Top-1 / Top-5 / Macro-F1 | Available | `eval_test.json` |
| Separate validation and test sections | UI feature | - |

### Page 4 - Evaluation analysis

| Feature | Status | Source |
|---|---|---|
| Confusion matrix | Available | `eval_test.json`, `eval_test.cm.npy` |
| Per-class precision / recall / F1 / support | Available | `eval_test.json` arrays |
| Classification report table | Derived | per-class arrays (no images read) |
| Top-1 / Top-5 summary | Available | `eval_test.json` |
| Confidence distribution / calibration by decile | Derived | `predictions_test.csv` (optional) |
| Top confusions | Derived | confusion matrix |
| ROC / PR curves, full-probability calibration | **Unavailable** | only top-5 probs stored |
| Validation per-class metrics / confusion matrix | **Unavailable** | not saved during training |

### Page 5 - Training performance and resources

| Feature | Status | Source |
|---|---|---|
| Training duration | Available | sum of `epoch_secs` |
| Wall-clock duration | Derived | queue log timestamps; E1 derived |
| Epoch duration | Available | `epoch_secs` |
| GPU temperature per epoch | Available | `gpu_max_temp_c` |
| GPU utilisation | Partial | monitors (E2-E6 full, E1 late only) |
| VRAM allocated / reserved | Available | `peak_alloc_mib`, `peak_reserved_mib` |
| RAM used / total | Partial | E2-E6; E1 not in metrics |
| Disk free | Partial | E2-E6; E1 not in metrics |
| Throughput | Available | `train_img_s` |
| Early stopping details | Available | `summary.json`, `epochs_without_improvement` |
| Power draw / clock | Partial | monitor files (E1 late only) |

---

## 6. Missing artefacts and limitations (explicit)

1. **No Streamlit, Plotly or Pandas in the project venv.** Implementation is
   blocked until approved installation.
2. **No validation predictions or validation confusion matrix.** Training only
   stored aggregate validation metrics per epoch. Per-class validation analysis is
   impossible without re-running validation, which is out of scope.
3. **No full test probability vectors.** `predictions_test.csv` stores top-1
   confidence and the top-5 class names only. ROC, PR curves, full softmax
   calibration and entropy analysis cannot be produced.
4. **E1 resource gap.** `metrics.csv` and `summary.json` for E1 lack RAM and disk
   columns; its high-frequency monitor covers only 00:20:43-01:18:35 of a
   2 h 25 m run. Full-run RAM/disk/util for E1 will be shown as "not recorded",
   never estimated.
5. **Wall clock is not a stored field.** It is derived from queue-log timestamps
   (E2-E6) or run start plus last thermal sample (E1). The dashboard will label it
   "derived" and show measured training time separately.
6. **E3 has a 10,044 s epoch (epoch 23).** Mean epoch time is skewed; the UI will
   show median and maximum with an annotation rather than hiding the outlier.
7. **E4 queue_status entry is incomplete** because of the documented orchestrator
   false-stop. The run itself is complete; the dashboard reads the run artefacts and
   the queue log, not that partial status entry.
8. **No per-step time series with timestamps.** `train.log` has step losses but no
   timestamps; per-epoch data is the reliable time axis.
9. **No test-image access.** The dashboard will not read image files at all; a
   prediction demo is explicitly out of scope.
10. **No v2 cache of dataset dimensions in memory.** The 101k-row dimensions CSV
    will be read only if the optional resolution profile is enabled, and cached by
    file key.

---

## 7. Existing reusable utilities

| Utility | Path | Reuse decision |
|---|---|---|
| `metrics_from_confusion()` | `src\food101\evaluation\metrics.py` | **Reuse in tests** to recompute stored metrics from the confusion matrix (numpy only, no torch). |
| `load_manifest()` | `src\food101\data\splits.py` | Logic is reusable, but importing `food101.data` pulls torch. The dashboard will use a small stdlib CSV reader with the same semantics to keep torch out of the process. |
| `load_config()` | `src\food101\config.py` | Not used at page load; the recorded `config_resolved.json` is the frozen source. A test may call it once to confirm on-disk YAML hashes still match. |
| `integrity_before.json` / `integrity_after.json` | `outputs\eval\test\<EXP>\` | Reuse as recorded checkpoint/config/test baselines in the integrity panel and tests. |
| Verification contracts S16/S19 | `scripts\verify_phase1.py` | Reference for required metrics columns and prediction columns. |
| `docs\FINAL_EVALUATION_REPORT.md` | `docs\` | Authoritative narrative and test values cross-checked by tests. Not parsed at runtime. |

---

## 8. Proposed dashboard architecture

Separate top-level directory, no changes to `src/`, `scripts/`, `configs/`,
`data/`, `outputs/` or existing `docs/` reports.

```
dashboard\
├── app.py                     entry point, page config, navigation, global header
├── __init__.py
├── config.py                  project root, paths, experiment registry, design tokens
├── requirements.txt           3 runtime dependencies (pinned)
├── README.md                  usage + read-only guarantees
├── .gitignore                 ignores .cache/ and __pycache__/
├── data\
│   ├── __init__.py
│   ├── loader.py              read-only loaders, validation, caching
│   ├── models.py              dataclasses (RunBundle, TestBundle, DatasetOverview)
│   └── integrity.py           optional hash comparison against recorded baselines
├── components\
│   ├── __init__.py
│   ├── charts.py              Plotly figure builders (pure functions)
│   ├── tables.py              table formatting and highlighting
│   └── layout.py              page header, metric cards, section descriptions, badges
├── views\
│   ├── overview.py            Page 1
│   ├── training.py            Page 2
│   ├── comparison.py          Page 3
│   ├── evaluation.py          Page 4
│   └── resources.py           Page 5
├── assets\
│   └── style.css              minimal typography/spacing polish
├── tools\
│   └── snapshot.py            protected-tree SHA-256 snapshot before/after
└── tests\
    ├── __init__.py
    ├── test_loaders.py
    ├── test_metrics.py
    └── test_readonly.py
```

### 8.1 Data flow

```
CSV / JSON / NPY artefacts (read-only)
        |
        v
data/loader.py  -- schema checks, invariants, typed errors
        |  (st.cache_data keyed by path + mtime + size)
        v
data/models.py  -- immutable RunBundle / TestBundle / DatasetOverview
        |
        +--> components/tables.py  --> st.dataframe
        +--> components/charts.py  --> Plotly figures
        +--> views/*.py            --> page layout
```

No module imports `torch`, `torchvision`, `food101.data`, `food101.models` or
`food101.training`. A test asserts that `torch` is absent from `sys.modules` after
the data layer is imported and exercised.

### 8.2 Read-only guarantees

- Every artefact is opened with read mode only (`open(..., "r")`, `csv.DictReader`,
  `json.load`, `numpy.load`, `pandas.read_csv`).
- No writes outside `dashboard\.cache\` (snapshot/hash scratch) and Python bytecode.
- Streamlit cache is in-memory; no result cache is written under `outputs\`.
- The dashboard never enumerates or decodes `D:\datasets\food-101\images`.
- Running the app does not change any mtime in the protected tree (verified by
  `tools/snapshot.py` before/after and by `tests/test_readonly.py`).

---

## 9. Page specifications

### Shared shell

- `st.set_page_config(page_title="Food-101 | Model Comparison", layout="wide")`.
- Sidebar: project mark, five navigation entries, read-only badge, data-snapshot
  caption (latest artefact mtime), optional data-health indicator.
- Each page: eyebrow label, title, one-sentence description, then content sections.
- Metric formatting: percentages to 2 decimals, loss to 4, durations as `h m s`.
- Consistent experiment colours across every page:
  E1 `#6366F1`, E2 `#0891B2`, E3 `#059669`, E4 `#D97706`, E5 `#DC2626`,
  E6_L3 `#7C3AED`. E6 is emphasised (thicker line, star marker) as the selected
  best-validation model.

### Page 1 - Project overview

1. Hero with project title and four KPI cards: 101 classes, 101,000 images,
   6 experiments, 1 selected model.
2. "Best model" panel: E6_L3, checkpoint epoch 4, test loss 0.9172, Top-1 75.19%,
   Top-5 92.88%, Macro-F1 75.17%, plus a one-line caveat that epoch 10 had higher
   validation Top-1 but worse validation loss and is not selected.
3. Dataset section: split table (train 68,175 / val 7,575 / test 25,250), total,
   per-class balance (675/75/250), official pool 75,750 vs held-out 25,250, and a
   single horizontal composition bar (no pie chart).
4. Architectures: three cards - Custom CNN (1,199,173 params), MobileNetV2
   (2,353,253), EfficientNetB0 (4,136,929) - with role and parameter counts read
   from `model.json`.
5. Six configurations table: init, mode, level, epoch budget, epochs run, best
   epoch, early stop, config hash prefix.
6. Methodology: four concise steps (frozen protocol, validation-loss early
   stopping with restore-best, single authorised test pass, macro-F1 reporting).
7. Optional sample grid image and resolution profile, both collapsed by default.

### Page 2 - Training analysis

- Multiselect for experiments (default: all six; E6 highlighted). Toggle
  "show best-checkpoint markers" and "shade post-best region".
- Loss chart: train (dashed, lighter) and validation (solid) per experiment.
  Star + vertical dashed line at the best-validation epoch; hollow marker at the
  final epoch.
- Top-1 chart: same encoding, train vs validation.
- Learning-rate chart: `lr_head` for all; `lr_backbone` dashed only where recorded
  (E4_L3, E6_L3), log-scaled y-axis.
- Per-experiment annotation strip: best epoch, best val loss, stopped early or
  full budget, patience reached.
- Table: epoch, train/val loss, train/val Top-1, val Top-5, Macro-F1, LR, epoch
  seconds, improved flag; best row highlighted and final row labelled.
- Explicit caption: the selected checkpoint is the minimum-validation-loss epoch,
  not the last epoch.

### Page 3 - Model comparison

- Section A "Validation (model selection)": table and two charts (val loss;
  val Top-1/Top-5/Macro-F1 grouped bars). Values taken at each model's best epoch.
- Section B "Test (held-out, single authorised pass)": table sorted by Macro-F1
  with rank, test loss, Top-1, Top-5, Macro-F1; charts mirroring section A.
- Delta panel: test minus validation for Top-1 and Macro-F1, labelled as a
  descriptive difference, with the fixed split-composition note.
- Footnote: E6_L3 epoch 4 is selected; epoch 10's 0.7302 validation Top-1 is
  diagnostic only. No test value influences selection.

### Page 4 - Evaluation analysis

- Experiment selector (default E6_L3).
- KPI row: test loss, Top-1, Top-5, Macro-F1, macro precision/recall, n = 25,250.
- Confusion matrix: row-normalised heatmap (recall view) with count view toggle.
  101 classes; ticks reduced to every 10th class, full class names on hover.
  Optional zoom: top-20 classes by support or by error count.
- Top confusions table: true class, predicted class, count, percentage of true
  class; top 15.
- Per-class table: class, support, precision, recall, F1, sorted/filterable;
  download current view as CSV (in-memory).
- Top/bottom 10 classes by F1 bar chart.
- Optional "confidence" tab: histogram of `top1_prob` split by correct/incorrect;
  accuracy by confidence decile. Derived solely from the stored predictions CSV.
- Limitation callout: no full probability matrix, so no ROC/PR/calibration curves;
  no validation per-class data exists.

### Page 5 - Training performance and resources

- Summary table per experiment: epochs run, measured training time (sum of epoch
  seconds), wall clock (derived, marked), median and max epoch time, mean
  throughput, peak temperature, peak VRAM, peak RAM, min disk, early-stop flag.
- Epoch-duration chart with the E3 epoch-23 stall annotated (not truncated).
- GPU temperature per epoch (all six) plus optional high-frequency monitor chart
  (E2-E6 full; E1 partial, labelled with coverage window).
- VRAM allocated/reserved per epoch; RAM per epoch where recorded; disk where
  recorded.
- Throughput chart (`train_img_s`).
- Early-stopping panel: monitor metric, patience, best epoch, stop epoch,
  epochs without improvement, thermal threshold and observed maximum.
- Provenance legend: **Measured** (metrics/monitor), **Derived** (sums, wall
  clock), **Not recorded** (E1 RAM/disk, GPU util before 00:20:43).

---

## 10. Design system

- Font stack: `"Inter", "Segoe UI", system-ui, sans-serif`; monospace only for
  hashes and file paths.
- Background `#F7F8FA`; cards `#FFFFFF`; border `#E5E7EB`; primary text `#111827`;
  secondary `#6B7280`; accent `#2563EB`.
- Plotly template `plotly_white` with custom layout: no chart title duplication
  (section headings carry the title), light grid `#EEF0F3`, unified hover,
  horizontal legend above the plot, mode bar hidden.
- Max content width ~1400 px, responsive `st.columns` with `use_container_width`.
- No pie charts, no 3D, no gradients, no decorative icons beyond navigation.
- Every chart has an axis label with units and a one-line "what this shows" note.
- Tables use `st.dataframe` with explicit column configs and number formats.

---

## 11. Data validation strategy

`data/loader.py` performs these checks before returning a bundle; failure raises
`DashboardDataError(path, reason)` and the page renders a clear error block.

**Run bundle**
1. Run directory exists and matches the registry entry.
2. `metrics.csv`, `summary.json`, `config_resolved.json`, `model.json` exist.
3. Required metric columns present; optional columns handled as nulls.
4. Rows non-empty; epochs strictly increasing from 1.
5. `epochs_run` equals row count; `best_val_loss` equals minimum `val_loss`.
6. Best epoch equals `checkpoints/best.json:epoch`.
7. `config_resolved.json:_hash` equals the expected approved hash.

**Test bundle**
1. `eval_test.json`, `eval_test.cm.npy`, `predictions_test.csv` exist.
2. `split == "test"`, `n == 25250`.
3. `checkpoint_epoch` equals the registered best epoch.
4. `config_hash` equals the run config hash.
5. `class_names` length 101 and order identical to the manifest.
6. Matrix shape 101x101, integer, sum 25,250, diagonal <= row sums.
7. Per-class arrays length 101; support sums to 25,250.
8. Recomputed Top-1 / macro-F1 from the matrix match stored values within 1e-9.
9. Predictions row count 25,250; `correct` recomputation matches Top-1.

**Dataset overview**
1. Manifest has 101,000 rows, 101 classes, splits train/val/test.
2. Per-class counts 675/75/250; no duplicate relpaths.
3. Official meta lists contain 75,750 / 25,250 entries.

Any mismatch is shown, never silently repaired.

---

## 12. Tests (stdlib `unittest`, no pytest needed)

`dashboard\tests\test_loaders.py`
- All six registry entries resolve to existing run and eval directories.
- Required files present; metric columns valid; epoch counts 50/45/30/19/30/12.
- Epoch monotonicity; `epochs_run` == row count.
- Best epoch == argmin(val_loss) == `best.json` epoch, for all six.
- E1 optional RAM/disk columns are absent without raising.
- `lr_backbone` is null for E1/E2/E3/E5 and populated for E4_L3/E6_L3.
- Missing-file and malformed-column cases raise `DashboardDataError`.

`dashboard\tests\test_metrics.py`
- Stored Top-1 and macro-F1 recomputed from the 101x101 matrix with
  `food101.evaluation.metrics.metrics_from_confusion` agree within 1e-9.
- Stored Top-1 and macro-F1 recomputed from `predictions_test.csv` agree.
- Per-class support sums to 25,250; matrix sum is 25,250.
- Test metrics equal the values recorded in `integrity_after.json`.
- Test metrics equal the authoritative table in `FINAL_EVALUATION_REPORT.md`
  (six values, explicit assertion).
- Validation best-epoch metrics equal `summary.json` history at the best epoch.

`dashboard\tests\test_readonly.py`
- SHA-256 snapshot of the protected tree is identical before and after importing
  the data layer and loading every artefact.
- No file is created, deleted or modified under `outputs\`, `docs\`, `configs\`
  or `data\`.
- `torch` is not present in `sys.modules` after data-layer use.
- The dashboard registry contains exactly six experiments and no extra run.

Run command:

```powershell
D:\projet_dl\.venv\Scripts\python.exe -m unittest discover -s dashboard\tests -v
```

---

## 13. Read-only verification protocol

1. `python dashboard\tools\snapshot.py --out dashboard\.cache\before.json`
   hashes every file under `outputs\`, `docs\`, `configs\` and `data\`.
2. Run the tests and the Streamlit smoke test (headless, localhost health check).
3. `python dashboard\tools\snapshot.py --out dashboard\.cache\after.json`.
4. Compare snapshots; any added/removed/changed file outside
   `dashboard\.cache\` is a hard failure.
5. Record the comparison, dependency versions, test output and page smoke results
   in `docs\DASHBOARD_VERIFICATION_REPORT.md`.

The snapshot tool itself only reads the protected tree and writes its JSON inside
`dashboard\.cache\` (excluded by `dashboard\.gitignore`).

---

## 14. Implementation phases (after approval)

| Phase | Work | Verification |
|---|---|---|
| A | Scaffold `dashboard\`, registry, dataclasses, read-only loaders, validation | loader tests green |
| B | Add `components\` (layout, tables, charts) and shared design tokens | import/unit smoke |
| C | Implement Pages 1-3 | manual page review + metric cross-checks |
| D | Implement Pages 4-5 with limitation callouts | CM/metric consistency tests |
| E | Read-only snapshot, unittest suite, Streamlit headless smoke test | full suite + snapshot diff |
| F | Write README, dependency record, `DASHBOARD_VERIFICATION_REPORT.md` | final review |

Estimated effort: 1-2 working days, matching the Phase 0 dashboard feasibility
estimate. No GPU work is involved.

---

## 15. Proposed launch commands (after implementation)

```powershell
cd D:\projet_dl
.\.venv\Scripts\python.exe -m streamlit run dashboard\app.py
```

Optional deterministic/headless smoke check:

```powershell
.\.venv\Scripts\python.exe -m streamlit run dashboard\app.py `
  --server.headless true --server.port 8501
# health endpoint: http://localhost:8501/_stcore/health
```

No test image is served and no model is loaded by these commands.

---

## 16. Risks and mitigations

| Risk | Mitigation |
|---|---|
| Pandas/Streamlit conflicts with numpy 2.5.4 | Pin versions already validated on the machine; abort install on conflict rather than upgrading torch/numpy. |
| Accidental test-set access | No dataset paths in dashboard code; no torch import; no inference page; read-only snapshot test. |
| Streamlit writes into the repo | Only `dashboard\.cache\` is writable; snapshot test catches anything else. |
| 101x101 heatmap unreadable | Row-normalised view, reduced ticks, hover labels, top-confusion table, zoom selector. |
| E1 incomplete resource data misread | Explicit "not recorded" labels and partial-coverage annotation; no imputation. |
| Wall-clock ambiguity | Show measured training time and derived wall clock separately. |
| Wrong run directory selected | Registry pins the six official directory names; tests reject extra or missing runs. |

---

## 17. Decisions requested before implementation

1. **Approve dependency installation** in `.venv`: `streamlit==1.59.2`,
   `plotly==6.9.0`, `pandas==3.0.3`, with `--upgrade-strategy only-if-needed`.
2. **Approve the proposed `dashboard\` layout** and file list in section 8.
3. **Confirm optional scope** (default: all included unless declined):
   - dataset sample image on Page 1;
   - resolution profile from `dataset_dimensions.csv`;
   - confidence/decile analysis on Page 4;
   - on-demand checkpoint hash verification panel.
4. **Confirm exclusions**: no image prediction demo, no model inference, no test
   re-evaluation, no dashboard-triggered training.

Awaiting explicit approval. Until then, no dashboard code will be written, no
package will be installed, and no protected artefact will be touched.


---

# Part 7 — Dashboard implementation report

_Source: docs/DASHBOARD_IMPLEMENTATION_REPORT.md_

# Dashboard implementation report

**Date:** 2026-11-18
**Scope:** Phase 2 read-only experiment dashboard for the completed Food-101 study.
**Location:** `D:\projet_dl\dashboard\`
**Interpreter:** `D:\projet_dl\.venv\Scripts\python.exe` (Python 3.12.0)
**Plan of record:** `docs/DASHBOARD_IMPLEMENTATION_PLAN.md`
**Dependency record:** `docs/DASHBOARD_DEPENDENCY_INSTALL_REPORT.md`

**Status: complete and verified.** The dashboard loads all six official runs, all
six stored test evaluations and all supporting artefacts, renders five pages with
zero exceptions, passes 34 unit tests, and leaves the protected experiment tree
byte-identical.

---

## 1. What was built

A Streamlit + Plotly + pandas application contained entirely inside `dashboard/`.
The data layer, the presentation layer and the page logic are separate modules;
`dashboard/app.py` is a thin entry point.

| File | Lines | Role |
|---|---:|---|
| `app.py` | 69 | Entry point: page config, CSS injection, load-once, `st.navigation`, error gate |
| `config.py` | 298 | Pinned registry of the six run directories, pinned config hashes, dataset constants, design tokens, report metric constants |
| `data/models.py` | 281 | Frozen dataclasses: `RunData`, `TestData`, `DatasetSummary`, `WallClock`, `DashboardData` |
| `data/loader.py` | 673 | Read-only loaders plus schema and invariant validation |
| `data/cache.py` | 129 | `st.cache_data` wrappers keyed by artefact mtime/size (memory only) |
| `data/integrity.py` | 107 | SHA-256 snapshot/compare and the checkpoint hash panel |
| `data/metrics_ref.py` | 32 | Loads the project's numpy-only `evaluation/metrics.py` by path, so `food101.data` (torch) is never imported |
| `data/errors.py` | 18 | `DashboardDataError` / `DashboardIntegrityError` |
| `components/charts.py` | 646 | All Plotly figure builders (pure functions, no I/O) |
| `components/layout.py` | 103 | Page shell, metric cards, callouts, provenance legend, sidebar |
| `components/tables.py` | 92 | Table and number formatting helpers |
| `views/overview.py` | 241 | Page 1 — Project Overview |
| `views/training.py` | 182 | Page 2 — Training Analysis |
| `views/comparison.py` | 232 | Page 3 — Model Comparison |
| `views/evaluation.py` | 277 | Page 4 — Evaluation Analysis |
| `views/resources.py` | 218 | Page 5 — Training Performance and Resources |
| `tests/test_loaders.py` | 149 | 18 loader / registry / schema tests |
| `tests/test_metrics.py` | 126 | 10 metric, confusion-matrix and per-class tests |
| `tests/test_readonly.py` | 70 | 6 read-only guarantee tests |
| `tools/snapshot.py` | 66 | Standalone protected-tree snapshot CLI |
| `assets/style.css` | 131 | Typography, spacing, metric cards, provenance chips |
| `README.md` | 95 | Usage, data sources, guarantees, limitations |
| `requirements.txt` | 12 | The three installed dashboard packages |

Total: **4,297 lines** across 28 text files. No file outside `dashboard/` was
created except this report.

### Pages

1. **Project Overview** — dataset composition from the manifest, best model and
   its stored test metrics, the E6_L3 checkpoint decision explained, three
   architectures with recorded parameter counts, the six-configuration matrix,
   methodology, and two optional panels (training-split sample images, measured
   resolution profile).
2. **Training Analysis** — train/validation loss and Top-1 curves, star markers at
   each selected checkpoint, learning-rate curves (head solid, backbone dashed
   where recorded), best-versus-final epoch table and the full per-epoch table.
3. **Model Comparison** — section A validation (model selection), section B test
   (single authorised pass), section C a clearly labelled descriptive delta. The
   two sources never share a table or a chart.
4. **Evaluation Analysis** — 101×101 confusion matrix (row-normalised or counts,
   with 20-class subsets), per-class precision/recall/F1 with search, ordering,
   CSV download and best/worst charts, most frequent confusions, and validated
   confidence and confidence-bin analysis from the stored predictions.
5. **Training Performance and Resources** — measured training time, derived wall
   clock and a timeline, per-epoch duration with the E3 epoch-23 stall annotated
   at full scale, high-frequency monitor traces, VRAM/RAM/disk per epoch, and the
   early-stopping and thermal-guard table.

---

## 2. Dependency state

Installed under the approved Option B and verified again at the end of this task.

| Check | Result |
|---|---|
| Installed distributions | 45 (16 pre-existing + 29 new); `pip` itself is the 46th `importlib` entry and is not counted by `pip freeze` |
| Packages changed by the install | **0** |
| Packages missing after the install | **0** |
| `pip check` | **No broken requirements found** |
| `streamlit` | **1.67.0** |
| `plotly` | **6.9.0** |
| `pandas` | **3.0.3** |
| `numpy` | **2.5.4** (unchanged) |
| `pillow` | **13.0.0** (unchanged) |
| `torch` | **2.7.1+cu118** (unchanged, unchanged CUDA 11.8 build) |
| `torchvision` | **0.22.1+cu118** (unchanged) |
| `altair` / `pyarrow` | 6.3.0 / 26.0.1 (pulled in by Streamlit) |

Streamlit 1.67.0 declares `pillow<14`, which is why it was chosen: the alternative
1.59.2 would have forced a Pillow downgrade from 13.0.0. No package was
uninstalled, downgraded or upgraded during this task, and nothing was installed by
the dashboard at runtime.

---

## 3. How the read-only guarantee is enforced

The guarantee is structural, not editorial.

- Every artefact is opened in read mode (`pd.read_csv`, `json.load`,
  `csv.DictReader`, `np.load(..., allow_pickle=False)`, `open(..., "r")`).
- The predicates that could write are outside the protected tree and were audited:
  - `tools/snapshot.py` writes only to the `--out` path it is given;
  - `views/evaluation.py` builds the CSV download in memory for the browser;
  - the two `write_text` calls in `tests/test_loaders.py` are inside
    `tempfile.TemporaryDirectory()`.
- No `torch`, `torchvision`, `food101.models` or `food101.training` import exists
  anywhere in `dashboard/`; a test asserts this against `sys.modules` after a full
  load.
- Caching is in memory only. `st.cache_data` entries are keyed by a signature built
  from the mtime and size of every consumed artefact, so a replaced file
  invalidates the entry without anything being written to disk.
- Integrity is checked before anything is displayed:
  - each `config_resolved.json` `_hash` must equal the value pinned in
    `config.py`, and the evaluation's `config_hash` must equal it too;
  - `checkpoints/best.json` must point at the minimum-validation-loss epoch;
  - `metrics.csv` epochs must be a contiguous `1..N` sequence and must agree with
    `summary.json` (`epochs_run`, `best_val_loss`, history length and epochs);
  - each confusion matrix must be `(101, 101)` integer, sum to 25,250, and match
    the JSON copy in `eval_test.json` exactly;
  - Top-1, macro-F1, macro-precision, macro-recall and every per-class array are
    recomputed from the confusion matrix and must match the stored values to
    1e-9;
  - per-class support must equal both the confusion-matrix row sums and 25,250;
  - `predictions_test.csv` must reproduce the stored Top-1 exactly and the stored
    Top-5 within 1e-9, and its `correct` flag must equal `label == pred_label`.
- If any check fails the app shows the offending path and reason and calls
  `st.stop()`. It never imputes, repairs or regenerates a value.
- The only image reads are the optional sample grid, and that grid is built solely
  from manifest rows whose `split` is `"train"` (asserted by a test). No test image
  is opened or decoded anywhere.

---

## 4. Data verification results

All six runs load from their pinned directories with the recorded epoch counts and
minimum-validation-loss checkpoints.

| Experiment | Run directory | Epochs run | Best epoch | Test loss | Test Top-1 | Test Top-5 | Test Macro-F1 |
|---|---|---:|---:|---:|---:|---:|---:|
| E1 | `E1_scratch_L0_20261117-223600_b441dc05` | 50 | 46 | 1.151234 | 69.44% | 90.04% | 69.25% |
| E2 | `E2_scratch_L0_20261118-012258_b519db3e` | 45 | 37 | 1.145279 | 69.55% | 90.51% | 69.41% |
| E3 | `E3_frozen_L0_20261118-033459_63bf0c67` | 30 | 27 | 1.586038 | 58.62% | 83.44% | 57.94% |
| E4_L3 | `E4_finetune_L3_20261118-073016_abb4744f` | 19 | 11 | 1.087235 | 70.86% | 91.24% | 70.82% |
| E5 | `E5_frozen_L0_20261118-082659_1fcb6b1d` | 30 | 30 | 1.379807 | 63.39% | 86.80% | 63.08% |
| E6_L3 | `E6_finetune_L3_20261118-093917_d6dc9adc` | 12 | 4 | 0.917208 | 75.19% | 92.88% | 75.17% |

Test columns are the authoritative values from
`outputs/eval/test/<EXP>/eval_test.json` and match
`docs/FINAL_EVALUATION_REPORT.md` to within 5e-7 (asserted by a test).

Verified artefacts:

- six `metrics.csv` files (186 epoch rows in total) with contiguous epochs;
- six `summary.json`, six `config_resolved.json` (hashes match the pinned values
  and the evaluation hashes), six `model.json`, six `run_settings.json`, six
  `checkpoints/best.json`;
- six `eval_test.json` plus six `eval_test.cm.npy`, each summing to 25,250 and
  consistent with its JSON matrix;
- six `predictions_test.csv` (25,250 rows each) reproducing the stored Top-1 and
  Top-5;
- six monitor CSVs (12,391 samples in total), with E1 flagged as partial coverage;
- `outputs/queue/queue.log` for the derived wall clock, `data/splits/splits.csv`
  for class order and split counts, `docs/dataset_dimensions.csv` for the optional
  resolution profile.

Selected model: **E6_L3**, the lowest recorded validation loss. Its selected
checkpoint is epoch 4. Epoch 10 reached a higher validation Top-1 (73.02%) but a
worse validation loss (1.2927 versus 1.1813), so it is presented as diagnostic
only — the overview and comparison pages say so explicitly.

### Specified edge cases

| Requirement | Implementation | Verified |
|---|---|---|
| E1 missing RAM/disk must read "Not recorded" | `RunData.has_ram` / `has_disk` are `False` because the columns are absent; the resource table and the RAM callout render "Not recorded" | Yes — table cell and warning both checked |
| E3 epoch-23 stall visible and annotated | Epoch duration is never clipped; the point is annotated "E3 epoch 23 stall · 10,044.4 s ≈ 72× median" and a callout repeats it | Yes — annotation and number present in the rendered figure spec |
| Measured versus derived distinguished | Provenance chips (Measured / Derived / Not recorded / Annotated outlier), column names such as "Training time (measured)" and "Wall clock (derived)", and source lines | Yes |
| Validation and test kept separate | Separate page sections, separate tables, separate charts; no combined table exists | Yes |
| Confidence analysis descriptive only | Banner states no model is loaded and no inference is run; footnote states full probability vectors were not saved, so ROC/PR/calibration are impossible | Yes |
| Sample images training split only | Manifest filter `split == "train"`, asserted by a test | Yes |

---

## 5. Test results

Command:

```powershell
cd D:\projet_dl
.\.venv\Scripts\python.exe -m unittest discover -s dashboard\tests -v
```

Result: **34 tests, all pass, 6.8 s** (`Ran 34 tests in 6.757s` / `OK`, exit code 0).
`unittest` is used deliberately; pytest was not installed.

### Loaders, registry and schema (18)

- `test_registry_has_exactly_six_official_experiments`
- `test_run_and_eval_directories_exist`
- `test_epoch_counts` — 50/45/30/19/30/12
- `test_epochs_are_contiguous`
- `test_best_epoch_is_minimum_validation_loss`
- `test_required_metric_columns_present`
- `test_e1_has_no_ram_or_disk_measurements`
- `test_e2_to_e6_record_ram_and_disk`
- `test_backbone_learning_rate_only_for_two_group_runs` — exactly `{E4_L3, E6_L3}`
- `test_config_hashes_are_pinned_and_match_evaluations`
- `test_test_checkpoint_is_the_selected_best_epoch`
- `test_class_order_matches_manifest`
- `test_monitor_coverage`
- `test_wall_clock_is_derived_and_plausible`
- `test_missing_run_directory_raises`
- `test_malformed_metrics_raises`
- `test_non_contiguous_epochs_raise`
- `test_dataset_summary_counts` — 68,175 / 7,575 / 25,250

### Metrics, confusion matrices and per-class data (10)

- `test_confusion_matrix_shape_dtype_and_total`
- `test_npy_matrix_matches_json_matrix`
- `test_recomputed_metrics_match_stored_values`
- `test_per_class_frame_matches_arrays`
- `test_predictions_reproduce_top1_and_top5`
- `test_test_metrics_match_final_evaluation_report`
- `test_integrity_recorded_metrics_match_evaluation`
- `test_validation_best_row_matches_summary_history`
- `test_selected_model_has_lowest_validation_loss`
- `test_dataset_summary_is_a_dataset_summary`

### Read-only guarantees (6)

- `test_protected_tree_unchanged_by_full_load` — hashes 283 files before and after
- `test_no_torch_import`
- `test_registry_is_exactly_the_six_official_runs`
- `test_recorded_checkpoint_hashes_still_match`
- `test_sample_grid_uses_training_split_only`
- `test_resolution_profile_is_measured`

---

## 6. Application verification

### Component-level (Streamlit `AppTest`)

All five views were rendered through `AppTest` with the real data layer.

| View | Exceptions | Errors | Charts | Tables | Tabs | Widgets |
|---|---:|---:|---:|---:|---:|---|
| Project Overview | 0 | 0 | 2 | 2 | – | 8 sample images |
| Training Analysis | 0 | 0 | 3 | 2 | – | multiselect, 2 toggles, selectbox |
| Model Comparison | 0 | 0 | 10 | 3 | – | – |
| Evaluation Analysis | 0 | 0 | 5 | 3 | 3 | 3 selectboxes, segmented control, download button |
| Training Performance & Resources | 0 | 0 | 9 | 2 | – | selectbox, toggle |

Widget variants exercised: single-experiment training view with post-best
shading, confusion matrix switched to counts with the 20-most-confused subset,
experiment switched to E1, logarithmic duration axis. Each produced 0 exceptions.

### Live server (headless)

```powershell
.\\.venv\\Scripts\\python.exe -m streamlit run dashboard\app.py `
  --server.headless true --server.port 8501 --browser.gatherUsageStats false
```

- `GET /_stcore/health` → **200** with body `ok`
- `GET /` → **200**, 7,863-byte shell
- Sidebar reported "6/6 experiments loaded", selected model `E6_L3`, "READ-ONLY"
- All five pages were navigated in the in-app browser: page titles appeared, zero
  `stException` elements, zero console errors
- Confirmed on screen: 8 training-split sample images in the Overview vault, the
  E6_L3 checkpoint-decision note, the E3 epoch-23 stall callout, and
  "Not recorded" for E1 RAM and disk
- The server was stopped afterwards: port 8501 has no listener and the health
  endpoint is unreachable

`AppTest.switch_page` cannot resolve the callable `st.Page(...)` entries used by
`st.navigation`, so page switching was verified twice: by rendering each view
directly through `AppTest.from_string`, and by real navigation clicks against the
running server.

---

## 7. Protected-tree verification

```powershell
.\\.venv\\Scripts\\python.exe dashboard\tools\snapshot.py --out dashboard\.cache\final_before.json
# 34 tests + five page renders
.\\.venv\\Scripts\\python.exe dashboard\tools\snapshot.py --out dashboard\.cache\final_after.json `
  --compare dashboard\.cache\final_before.json
```

Output:

```
283 protected files hashed -> D:\projet_dl\dashboard\.cache\final_before.json
283 protected files hashed -> D:\projet_dl\dashboard\.cache\final_after.json
Protected tree unchanged: no added, removed or modified files.
```

Exit code 0. The snapshot covers `outputs/`, `docs/`, `configs/` and `data/` by
SHA-256. Both snapshot JSON files live in `dashboard/.cache/`, which is inside the
dashboard directory and git-ignored.

Re-running the comparison after this report was written gives exactly one
difference, and it is the authorised one:

```
284 protected files hashed -> D:\projet_dl\dashboard\.cache\final_post_report.json
PROTECTED TREE CHANGED:
  added: docs/DASHBOARD_IMPLEMENTATION_REPORT.md
```

No other file differs by content, size or path.

Consequently: no checkpoint, configuration, split manifest, run directory, monitor
file, queue log, evaluation artefact or previously written official report was
added to, removed, or modified. The only protected-tree change made by this task is
this report file itself, which the task explicitly requested.

Explicitly not done: no training, no validation run, no inference, no re-scoring,
no test-image access, no prediction regeneration, no checkpoint rewrite, no config
edit, no package installation.

---

## 8. Launch command

Run from the project root with the project virtual environment:

```powershell
cd D:\projet_dl
.\.venv\Scripts\python.exe -m streamlit run dashboard\app.py
```

Streamlit serves `http://localhost:8501` and opens a browser tab.

Headless variant (as used for verification):

```powershell
cd D:\projet_dl
.\.venv\Scripts\python.exe -m streamlit run dashboard\app.py `
  --server.headless true --server.port 8501 --browser.gatherUsageStats false
```

Re-run the checks:

```powershell
cd D:\projet_dl
.\.venv\Scripts\python.exe -m unittest discover -s dashboard\tests -v
```

---

## 9. Known limitations

1. **No validation predictions were recorded.** Per-class validation analysis,
   a validation confusion matrix or validation confidence curves cannot be built
   without re-running validation, which is out of scope. Only the test split has
   per-class artefacts.
2. **No full test probability matrix.** `predictions_test.csv` stores only the
   top-1 probability and the top-5 class names, so ROC, precision-recall and
   calibration curves are impossible. The dashboard says so on the page rather
   than approximating them.
3. **E1 instrumentation gap.** E1's `metrics.csv` has no `ram_used_gib`,
   `ram_total_gib` or `disk_free_gib` columns, and its monitor covers only
   00:20:43–01:18:35. Every affected cell reads "Not recorded"; nothing is
   interpolated.
4. **Derived wall clock.** E1's wall clock (8,730 s ≈ 2 h 25 m 30 s) is derived
   from the `env.json` start timestamp and the last thermal sample, because the
   queue log format differed for that run; E2–E6 use the queue log's
   STARTING/finished timestamps. Both are labelled derived, not measured.
5. **E3 epoch-23 stall.** 10,044.4 s against a 139.1 s median inflates E3's mean
   epoch time. The dashboard keeps the value at full scale, annotates it, and
   reports the median alongside the mean rather than trimming the outlier.
6. **`queue_status.json` for E4 is incomplete** because of a documented
   orchestrator false stop. The run directory and queue log are complete, and they
   are the only sources used.
7. **Uncalibrated confidence bins.** The 10-point confidence bins are descriptive
   of the stored predictions; they are not a calibration claim.
8. **Single test pass.** The test split is consumed and was evaluated exactly once
   per model. The dashboard reads those stored values; it cannot produce new ones,
   and no uncertainty interval is claimed beyond what the stored artefacts
   support.


---

# Part 8 — Dashboard refinement report (course requirements)

_Source: docs/DASHBOARD_REFINEMENT_REPORT.md_

# Dashboard refinement report

**Date:** 2026-11-18
**Scope:** Refinement of the Food-101 dashboard to the two course requirements
(`Évaluation des Performances`, `Comparaison des Modèles`).
**Plan of record:** the approved refinement plan in the conversation.
**Interpreter:** `D:\projet_dl\.venv\Scripts\python.exe` (Python 3.12.0)

**Status: complete and verified.** The dashboard now exposes three main pages aligned
with the course requirements plus a clearly secondary appendix. All 41 unit tests pass,
all six pages render with zero exceptions, and the protected experiment tree is
byte-identical.

---

## 1. Files changed

### Modified
- `dashboard/app.py` — navigation reorganised into two sections:
  `Course requirements` (Project Overview, Test Evaluation, Model Comparison) and
  `Appendix (optional)` (Training dynamics, Performance & resources,
  Methodological notes). `expanded=True` on the main section.
- `dashboard/views/comparison.py` — rewritten as the in-depth comparison page:
  design/strategy matrix, official test metrics, scratch-vs-frozen-vs-fine-tuned
  comparison with within-architecture deltas, per-experiment strengths and
  limitations, evidence-based conclusion for E6_L3, descriptive validation-vs-test
  panel.
- `dashboard/views/overview.py` — unchanged in structure; sample-image grid and
  resolution profile remain collapsed optional detail. (No content removed.)
- `dashboard/views/training.py`, `dashboard/views/resources.py` — page titles
  adjusted to `Training dynamics` and `Performance & resources` (content preserved).
- `dashboard/views/__init__.py` — updated export list.
- `dashboard/README.md` — page table rewritten to reflect the new navigation.
- `dashboard/tests/test_views.py` — new (7 tests: view imports, ranking order,
  best-model identity, strategy groups, finetuning improvement, artefact coverage,
  lowest validation loss).

### Added
- `dashboard/views/test_evaluation.py` — new Test Evaluation page: summary table of
  all six experiments with rank and a best-model marker, metric-selectable ranking
  chart, KPIs, selectable confusion matrix (experiment + normalised/counts +
  subset), most frequent confusions, per-class analysis in an expander, confidence
  analysis in a collapsed optional expander, methodological notes in a collapsed
  expander.
- `dashboard/views/notes.py` — new Appendix page with the methodological notes.
- `docs/DASHBOARD_REFINEMENT_REPORT.md` — this report.

### Removed
- `dashboard/views/evaluation.py` — migrated into `test_evaluation.py`; no
  re-export retained. All references updated (`app.py`, `views/__init__.py`).

### Unchanged
- `dashboard/config.py`, `dashboard/data/*`, `dashboard/components/charts.py`,
  `dashboard/components/layout.py`, `dashboard/components/tables.py`,
  `dashboard/assets/style.css`, `dashboard/requirements.txt`, and every artefact
  under `outputs/`, `data/`, `configs/`, `docs/` (except this report).

---

## 2. Requirement mapping

| Course requirement | Where it lives now |
|---|---|
| Évaluation des Performances — evaluate on the test set and summarise in comparative tables | Test Evaluation (page 2): summary table of all six with rank, loss, Top-1, Top-5, Macro-F1; best model highlighted; selectable confusion matrix; per-class analysis |
| Comparaison des Modèles — in-depth comparison, advantages/disadvantages, strengths/weaknesses | Model Comparison (page 3): design/strategy matrix, strategy comparison, strengths/limitations table, evidence-based conclusion for E6_L3 |
| Project objective, dataset overview, architectures, configurations, best model | Project Overview (page 1) |
| Hardware, epoch logs, confidence stay secondary | Appendix (3 pages) + collapsed expanders |

---

## 3. Tests executed and results

Command:

```powershell
cd D:\projet_dl
.\.venv\Scripts\python.exe -m unittest discover -s dashboard\tests -v
```

Result: **41 tests, all pass, 8.5 s** (`Ran 41 tests in 8.534s` / `OK`, exit code 0).

Breakdown:
- `test_loaders.py` — 18 (registry, schema, invariants, E1 gaps, monitors, wall clock, failure modes)
- `test_metrics.py` — 10 (confusion matrices, recomputed metrics, predictions, report values, validation source)
- `test_readonly.py` — 6 (protected tree, no torch, registry, checkpoint hashes, sample grid, resolution profile)
- `test_views.py` — 7 (view imports, ranking order `E6_L3, E4_L3, E2, E1, E5, E3`, best model identity, strategy groups, fine-tuning improvement, artefact coverage, lowest validation loss)

New tests added in this refinement:
- `test_view_imports` (all six pages import and expose `render`)
- `test_ranking_order_by_test_top1`
- `test_best_model_is_e6_l3`
- `test_strategy_groups_are_complete_and_disjoint`
- `test_finetuning_improves_over_frozen_within_architecture`
- `test_all_six_experiments_have_test_artefacts`
- `test_e6_has_lowest_validation_loss`

---

## 4. Page-by-page visual review (AppTest + live browser)

All six pages rendered through `AppTest` with the real data layer, zero exceptions
and zero errors:

| Page | Exceptions | Errors | Charts | Tables | Tabs | Expanders |
|---|---:|---:|---:|---:|---:|---:|
| Project Overview | 0 | 0 | 2 | 2 | — | 2 |
| Test Evaluation | 0 | 0 | 6 | 4 | 2 | 2 |
| Model Comparison | 0 | 0 | 1 | 5 | — | 0 |
| Training dynamics | 0 | 0 | 3 | 2 | — | 0 |
| Performance & resources | 0 | 0 | 9 | 2 | — | 0 |
| Methodological notes | 0 | 0 | 0 | 0 | — | 0 |

Live server (port 8502) verification:
- `GET /_stcore/health` → **200** `ok`
- All six sidebar entries clicked successfully; each page's title and key content
  appeared; zero `stException` elements; zero console errors.
- Test Evaluation summary table renders with `★ Best` on the E6_L3 row; confusion
  matrix (20-class subset) and per-class download button present; confidence and
  methodological-notes expanders present and collapsed by default.
- Model Comparison renders the design matrix, test-metrics table, strategy table
  with within-architecture deltas, strengths/limitations table and the E6_L3
  conclusion.
- The only on-page alert is the intended E6_L3 checkpoint-decision note on the
  overview.

Server stopped after verification (port 8502 closed).

---

## 5. Protected-artifact integrity verification

```powershell
.\.venv\Scripts\python.exe dashboard\tools\snapshot.py --out dashboard\.cache\refine_before.json
# 41 tests + 6 page renders + browser verification
.\.venv\Scripts\python.exe dashboard\tools\snapshot.py --out dashboard\.cache\refine_after.json `
  --compare dashboard\.cache\refine_before.json
```

Output:

```
284 protected files hashed -> dashboard\.cache\refine_before.json
284 protected files hashed -> dashboard\.cache\refine_after.json
Protected tree unchanged: no added, removed or modified files.
```

Exit code 0. No checkpoint, configuration, split manifest, run directory, monitor
file, queue log, evaluation artefact or prior report was added, removed or modified.
The only protected-tree change made by this task is this report file itself.

Re-running the comparison after this report was written gives exactly one
difference, and it is the authorised one:

```
285 protected files hashed -> dashboard\.cache\refine_final.json
PROTECTED TREE CHANGED:
  added: docs/DASHBOARD_REFINEMENT_REPORT.md
```

No other file differs by content, size or path.

---

## 6. Scientific guardrails honoured

- Read-only: no training, no validation inference, no test evaluation, no
  prediction regeneration, no checkpoint or config write.
- No test image decoded; the sample grid still uses `split == 'train'` rows only.
- No torch import anywhere in `dashboard/` (asserted by a test).
- Validation and test results remain in separate sections and tables; the
  validation-vs-test panel is labelled descriptive.
- Ranking is derived from stored test metrics; strengths/limitations statements
  reference recorded quantities (parameters, epochs, metrics, training time,
  early stopping). No inference-speed, efficiency or generalisation claims are made.
- Missing measurements (E1 RAM/disk) still read "Not recorded".
- E3 epoch-23 stall (10,044.4 s vs 139.1 s median) remains visible and annotated.
- All six experiments represented accurately in every summary table.

---

## 7. Launch command

```powershell
cd D:\projet_dl
.\.venv\Scripts\python.exe -m streamlit run dashboard\app.py
```

Re-run the checks:

```powershell
cd D:\projet_dl
.\.venv\Scripts\python.exe -m unittest discover -s dashboard\tests -v
```


---

# Appendix A — Experiment summary

| Exp | Architecture | Init | Strategy | Params (total) | Trainable | Epochs run | Best epoch | Test loss | Test Top-1 | Test Top-5 | Test Macro-F1 |
|---|---|---|---|---:|---:|---:|---:|---:|---:|---:|---:|
| E1 | Custom CNN | random | from scratch | 1,199,173 | 1,199,173 | 50 | 46 | 1.1512 | 69.44% | 90.04% | 69.25% |
| E2 | MobileNetV2 | random | from scratch | 2,353,253 | 2,353,253 | 45 | 37 | 1.1453 | 69.55% | 90.51% | 69.41% |
| E3 | MobileNetV2 | ImageNet-1k | frozen backbone | 2,353,253 | 129,381 | 30 | 27 | 1.5860 | 58.62% | 83.44% | 57.94% |
| E4_L3 | MobileNetV2 | ImageNet-1k | fine-tuned L3 | 2,353,253 | 2,353,253 | 19 | 11 | 1.0872 | 70.86% | 91.24% | 70.82% |
| E5 | EfficientNetB0 | ImageNet-1k | frozen backbone | 4,136,929 | 129,381 | 30 | 30 | 1.3798 | 63.39% | 86.80% | 63.08% |
| E6_L3 | EfficientNetB0 | ImageNet-1k | fine-tuned L3 | 4,136,929 | 4,136,929 | 12 | 4 | 0.9172 | 75.19% | 92.88% | 75.17% |

All six share the same protocol: 128 px inputs, batch size 64, AdamW, ReduceLROnPlateau on validation loss, seed 42. Model selection is by minimum validation loss; the test split was evaluated exactly once per model.


---

# Appendix B — Test metrics (authoritative, from eval_test.json)

| Exp | Test loss | Top-1 | Top-5 | Macro-F1 | Macro precision | Macro recall | Inference (s) | img/s |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| E1 | 1.151234 | 69.44% | 90.04% | 69.25% | 69.36% | 69.44% | 113.1 | 223.2 |
| E2 | 1.145279 | 69.55% | 90.51% | 69.41% | 69.57% | 69.55% | 62.9 | 401.5 |
| E3 | 1.586038 | 58.62% | 83.44% | 57.94% | 59.09% | 58.62% | 63.9 | 395.2 |
| E4_L3 | 1.087235 | 70.86% | 91.24% | 70.82% | 71.14% | 70.86% | 64.9 | 389.2 |
| E5 | 1.379807 | 63.39% | 86.80% | 63.08% | 63.63% | 63.39% | 65.0 | 388.5 |
| E6_L3 | 0.917208 | 75.19% | 92.88% | 75.17% | 76.35% | 75.19% | 64.0 | 394.8 |

Confusion matrices: 101 x 101, integer, sum 25,250 each. Per-class support: 250 per class.


---

# Appendix C — Dashboard file inventory

- dashboard\.cache\final_after.json  (56754 bytes)
- dashboard\.cache\final_before.json  (56754 bytes)
- dashboard\.cache\final_post_report.json  (56940 bytes)
- dashboard\.cache\refine_after.json  (56940 bytes)
- dashboard\.cache\refine_before.json  (56940 bytes)
- dashboard\.cache\refine_final.json  (57121 bytes)
- dashboard\.gitignore  (128 bytes)
- dashboard\__init__.py  (217 bytes)
- dashboard\app.py  (2516 bytes)
- dashboard\assets\style.css  (2678 bytes)
- dashboard\components\__init__.py  (146 bytes)
- dashboard\components\charts.py  (21166 bytes)
- dashboard\components\layout.py  (3343 bytes)
- dashboard\components\tables.py  (2104 bytes)
- dashboard\config.py  (9580 bytes)
- dashboard\data\__init__.py  (743 bytes)
- dashboard\data\cache.py  (3310 bytes)
- dashboard\data\errors.py  (532 bytes)
- dashboard\data\integrity.py  (3414 bytes)
- dashboard\data\loader.py  (27292 bytes)
- dashboard\data\metrics_ref.py  (1085 bytes)
- dashboard\data\models.py  (7807 bytes)
- dashboard\README.md  (4624 bytes)
- dashboard\requirements.txt  (380 bytes)
- dashboard\tests\__init__.py  (46 bytes)
- dashboard\tests\test_loaders.py  (6774 bytes)
- dashboard\tests\test_metrics.py  (5859 bytes)
- dashboard\tests\test_readonly.py  (2621 bytes)
- dashboard\tests\test_views.py  (2750 bytes)
- dashboard\tools\snapshot.py  (2199 bytes)
- dashboard\views\__init__.py  (198 bytes)
- dashboard\views\comparison.py  (12371 bytes)
- dashboard\views\notes.py  (2183 bytes)
- dashboard\views\overview.py  (10368 bytes)
- dashboard\views\resources.py  (8629 bytes)
- dashboard\views\test_evaluation.py  (15353 bytes)
- dashboard\views\training.py  (6487 bytes)

---

# Appendix D — Test suite inventory (41 tests)

test_loaders.py (18): registry_has_exactly_six_official_experiments, run_and_eval_directories_exist, epoch_counts, epochs_are_contiguous, best_epoch_is_minimum_validation_loss, required_metric_columns_present, e1_has_no_ram_or_disk_measurements, e2_to_e6_record_ram_and_disk, backbone_learning_rate_only_for_two_group_runs, config_hashes_are_pinned_and_match_evaluations, test_checkpoint_is_the_selected_best_epoch, class_order_matches_manifest, monitor_coverage, wall_clock_is_derived_and_plausible, missing_run_directory_raises, malformed_metrics_raises, non_contiguous_epochs_raise, dataset_summary_counts.

test_metrics.py (10): confusion_matrix_shape_dtype_and_total, npy_matrix_matches_json_matrix, recomputed_metrics_match_stored_values, per_class_frame_matches_arrays, predictions_reproduce_top1_and_top5, test_metrics_match_final_evaluation_report, integrity_recorded_metrics_match_evaluation, validation_best_row_matches_summary_history, selected_model_has_lowest_validation_loss, dataset_summary_is_a_dataset_summary.

test_readonly.py (6): protected_tree_unchanged_by_full_load, no_torch_import, registry_is_exactly_the_six_official_runs, recorded_checkpoint_hashes_still_match, sample_grid_uses_training_split_only, resolution_profile_is_measured.

test_views.py (7): test_view_imports, test_ranking_order_by_test_top1, test_best_model_is_e6_l3, test_strategy_groups_are_complete_and_disjoint, test_finetuning_improves_over_frozen_within_architecture, test_all_six_experiments_have_test_artefacts, test_e6_has_lowest_validation_loss.
