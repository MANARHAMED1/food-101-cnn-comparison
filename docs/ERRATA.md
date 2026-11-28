# ERRATA — corrections to earlier reports

Corrections applied after the final audit (read-only correction phase). Historical
reports are not rewritten; this file records the corrections.

## 1. E2 initialization (PRE_EVALUATION_REPORT.md:50; DASHBOARD_FULL_REPORT.md:505)

Original wording: `Init = "ImageNet V1"` for E2.
Correction: E2 was initialised from scratch with random weights (no ImageNet
pretraining). `configs/E2.yaml` declares `init: scratch`; `weights_provenance`
records `{"enum": null, "url": null, "sha256": null, "note": "random init"}` in
`outputs/eval/test/E2/eval_test.json`. The dashboard already displayed "Random".
Only the table label was wrong.

## 2. E1 wall clock (SCIENTIFIC_AUDIT_REPORT.md:143)

Original: "~2 h 43 m".
Correction: the interval 22:36 -> 01:01:30 is 2 h 25 m 30 s (8,730 s), derived
from `env.json` timestamp (2026-11-17T22:36:00) to the last thermal sample
(2026-11-18T01:01:30). Measured training time (sum of epoch_secs) is 8,741.6 s.
The 2 h 43 m figure was an arithmetic slip.

## 3. E3 epoch 23 timing

Two different quantities were reported:
- 10,035 s = training time only (`train_secs` in metrics.csv).
- 10,044.4 s = full epoch duration (`epoch_secs` = train + val).
Both are correct; the dashboard annotates the full epoch duration (10,044.4 s).

## 4. BatchNorm metadata

`model.json` `bn_report` is a build-time snapshot (captured right after
`build_model`, before training). It shows all BN modules in training mode even
for frozen runs. Runtime policy (verified, measured):
- Scratch runs (E1, E2): BN in training mode (running stats update).
- Pretrained runs (E3, E4_L3, E5, E6_L3): BN forced to `eval()` after every
  `model.train()` (frozen running stats); affine params trainable only in
  unfrozen blocks.
- Evaluation calls `model.eval()`.
See `src/food101/models/factories.py` (`apply_bn_policy`, `set_train_mode`,
`configure_trainable`) and `src/food101/training/engine.py`.

## 5. Confidence interval wording (FINAL_EVALUATION_REPORT.md:66)

Original: "E1/E2 are statistically indistinguishable."
Correction: E1 and E2 differ by 0.11 pp Top-1, small relative to the approximate
95% binomial half-widths (0.568 pp each, ~1.1 pp combined). Their intervals
overlap, but overlapping approximate intervals do not prove equality. No paired
significance test or multi-seed experiment was performed; the observation is
descriptive.

CI half-widths (Wald, n=25,250): E1 0.568, E2 0.568, E3 0.608, E4 0.561,
E5 0.594, E6 0.533 pp.

## 6. Validation/test gap

The ~4.5-5.9 pp Top-1 gap between validation and test is an observed difference
between two partitions (7,575 vs 25,250 images; 75 vs 250 per class). Its cause
is unverified. The smaller validation sample is a plausible contributor to
per-class variability, not a proven explanation. No test leakage was found
(deterministic eval transform, selection by validation loss).

## 7. Dashboard factual errors (comparison.py)

- "longest measured training time (8,742 s)" attributed to E1 was wrong: E3 has
  the longest (14,105 s). Corrected to state E1's measured time without the
  "longest" claim; E3 now carries the "longest" claim.
- "lowest Top-5 of the six" attributed to E1 was wrong: E3 has the lowest Top-5
  (83.44%). Corrected.
- Hardcoded strengths/limitations numbers replaced with values computed from the
  loaded artefacts (training_seconds, model_info params, epochs, metrics).

## 8. E5 convergence

E5's best checkpoint is at epoch 30 (the training-budget limit); no early stop
occurred. No convergence claim should be made.

## 9. E3 epoch-23 stall

Operational anomaly of unknown cause (GPU temp max 82 C, no thermal stop). Training
integrity preserved: epoch completed, checkpoint saved. Cause not verified.

## 10. D#5 proposal (not implemented)

Hardcoded comparison values could be derived from artefacts; a refactor is proposed
but deferred pending separate approval. Current correction replaced hardcoded
numbers with computed values in `_strengths_limitations` only.