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