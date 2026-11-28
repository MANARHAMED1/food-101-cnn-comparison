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