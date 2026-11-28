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
