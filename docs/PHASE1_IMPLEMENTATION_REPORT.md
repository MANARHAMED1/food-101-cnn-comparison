# Phase 1 — Implementation Report

**Project:** Food-101 experiment matrix (E1–E6) · **Machine:** ASUS ROG Strix G531GT
**Date:** 17 November 2026 · **Status:** Phase 1 implementation complete, verification green, **training NOT started**
**Deadline in force:** Tuesday 24 November 2026, end of day

---

## 1. Scope and authorisation

This report covers only what the owner authorised on 17 November 2026:

> "I explicitly authorize Phase 1 implementation to begin immediately. This
> authorization covers code implementation, configuration files, integration
> tests, and smoke tests only."

Nothing here is an experimental result. No epoch has been run on the full
training split, and the **official test split has not been touched**.

**Not done, deliberately:** full training, hyper-parameter search, label-smoothing
screening, final test evaluation, any change to the experiment matrix.

---

## 2. What was built

The repository follows the CP5 suggested layout. All code is new; no Phase 0
artefact was modified.

```text
D:\projet_dl\
  configs\
    E1.yaml  E2.yaml  E3.yaml                     # 6 experiments
    E4_L1.yaml  E4_L2.yaml  E4_L3.yaml            # E4 fine-tuning levels
    E5.yaml
    E6_L1.yaml  E6_L2.yaml  E6_L3.yaml            # E6 fine-tuning levels
  src\food101\
    config.py                 # YAML load, defaults, guard rails on approved constants
    data\
      splits.py               # deterministic rebuild + hash proof of docs/splits.csv
      transforms.py           # D5 train / eval geometry
      dataset.py              # JPEG reader, forced convert("RGB")
      loaders.py              # DataLoader policy (4 workers, persistent, pinned)
    models\
      e1.py                   # CP4 G4.1 custom CNN
      factories.py            # MobileNetV2 / EfficientNetB0, H1 head, freeze levels,
                              # frozen-BN policy, optimizer, scheduler, provenance
    training\
      engine.py               # train/val loops, scheduler, early stop, per-epoch log
      checkpoint.py           # best+last with full resume state (incl. RNG)
    evaluation\
      metrics.py              # top-1, top-5, macro F1, per-class P/R, confusion matrix
    utils\
      runctx.py               # seeding, run dirs, env metadata, CSV + tee logging
  scripts\
    train.py                  # CLI: --dry-run / --smoke / --resume, AC-power preflight
    evaluate.py               # val/test evaluation; test requires --confirm-final-test
    verify_phase1.py          # 366-check verification suite (this report's evidence)
  data\splits\splits.csv      # working manifest, byte-identical to docs/splits.csv
  docs\
    phase1_verification.json      # machine-readable verification evidence
    phase1_smoke_throughput.json  # smoke-run throughput evidence
  .gitignore
```

### Guard rails

`config.py` holds the approved constants (128 px, batch 64, FP32, seed 42,
68,175/7,575/25,250, RRC scale and ratio, epoch budgets per family) in **one**
place. `validate_config` raises `ConfigError` if any YAML deviates. A typo in one
config therefore cannot silently change the experimental design. Section S14
proves this with 11 negative tests and a positive control.

### Design decisions made inside the code (documented, not silent)

| Decision | Value | Basis |
|---|---|---|
| Colour-jitter magnitudes | brightness 0.2, contrast 0.2, saturation 0.2, hue 0.02 | CP6 says only "mild color jitter"; these are the documented Phase 1 values, in YAML so they can be reviewed |
| DataLoader workers | 4, persistent, prefetch 2, pinned | Phase 0: w=4 throughput sweet spot; pool start-up 8–26 s so persistence pays |
| Worker seeding | `torch.initial_seed()`-derived python/numpy seeds | reproducible augmentation per worker |
| Scheduler stepping | once per epoch on validation loss | CP6 |
| Best-checkpoint restore | after fit, before returning | CP6 "restore best validation checkpoint" |
| Checkpoint keep policy | exactly `best.pt` + `last.pt` + JSON sidecars | owner checkpoint policy; avoids ~7.1 GB all-epoch growth |
| `torch.load` | `weights_only=True` first, fallback | torch 2.7 default compatibility |

---

## 3. Environment change

One package was installed, inside the existing venv only:

```
+ PyYAML==6.0.2
```

`docs/env_phase1_before.txt` and `docs/env_phase1_after.txt` are the `pip freeze`
snapshots; the diff is that single line. Python 3.12.0, torch 2.7.1+cu118,
torchvision 0.22.1+cu118, numpy 2.5.4, pillow 13.0.0 are unchanged. Driver
512.78 unchanged. No system-level installation.

---

## 4. Verification suite

**Command**

```powershell
D:\projet_dl\.venv\Scripts\python.exe scripts\verify_phase1.py
```

**Result — 366 checks, 366 passed, 0 failed, 115.5 s** (`docs/phase1_verification.json`)

| § | Area | Checks |
|---|---|---:|
| S0 | Environment, device, driver, AC power, cuDNN policy | 12 |
| S1 | Split manifest hash and deterministic reproduction | 19 |
| S2 | Label mapping class ↔ integer | 9 |
| S3 | Transform shape/dtype/range/geometry/determinism | 15 |
| S4 | Dataset reader and grayscale handling | 8 |
| S5 | DataLoader batch integrity and reproducibility | 10 |
| S6 | All ten model configs: params, head, forward | 73 |
| S7 | Pretrained weight selection and hashes | 28 |
| S8 | Frozen vs trainable parameters per level | 48 |
| S9 | Pretrained BatchNorm policy | 28 |
| S10 | Optimizer groups and learning rates | 46 |
| S11 | Scheduler configuration and observed behaviour | 9 |
| S12 | Direct GPU peak-memory measurement | 18 |
| S13 | Checkpoint save/load and exact resume | 10 |
| S14 | Config guard rails, positive and negative | 25 |
| S15 | Metrics against hand-computed values | 8 |

---

## 5. Measured evidence

Everything in this section was **measured on this machine**, not estimated.

### 5.1 Split manifest (MEASURED)

| Item | Value |
|---|---|
| `docs/splits.csv` SHA-256 | `3897ff22099fe5ec2af5dbaa47263574f2119727cb19029c4dd4b0517b288fe2` (unchanged) |
| Rebuilt manifest SHA-256 | identical → **byte-identical** |
| `data/splits/splits.csv` | 5,213,868 bytes, same hash |
| Counts | train 68,175 · val 7,575 · test 25,250 = 101,000 |
| Overlaps | train∩val = 0 · train∩test = 0 · val∩test = 0 |
| Classes | 101, labels contiguous 0..100, all 101 classes in every split |
| Rebuild time | 0.7 s |

**Interpretation:** the Phase 1 manifest is provably the same file produced in
Phase 0. Reproduction is deterministic and not merely plausible.

### 5.2 Labels and transforms (MEASURED)

- `apple_pie → 0`, `waffles → 100`; every row satisfies
  `label == index(classes.txt)` and `classes[label] == class`.
- The three single-channel files decode to 3 channels through the real dataset:
  `bread_pudding/1375816.jpg` (mode `L`, label 8), `lasagna/3787908.jpg`
  (mode `L`, label 59), `steak/1340977.jpg` (mode `L`, label 93).
- One image from each of the 101 classes decoded through the training
  transform: 0 failures, 1.3 s, 79 img/s single-thread.
- Train output `[3,128,128]` float32, finite, values ≈ [-2.15, 2.64].
  Eval output `[3,128,128]`; `Resize(147)` on a 320×240 image gives 196×147,
  then `CenterCrop(128)` gives 128×128.
- Training augmentation is seed-reproducible and varies between calls.
  Extreme aspect ratios (2000×300, 300×2000, 150×150) all yield 128×128.

### 5.3 Models (MEASURED)

| Config | Total params | Trainable | Frozen |
|---|---:|---:|---:|
| E1 | 1,199,173 | 1,199,173 | 0 |
| E2 | 2,353,253 | 2,353,253 | 0 |
| E3 | 2,353,253 | 129,381 | 2,223,872 |
| E4 L1 | 2,353,253 | 1,015,461 | 1,337,792 |
| E4 L2 | 2,353,253 | 1,810,725 | 542,528 |
| E4 L3 | 2,353,253 | 2,353,253 | 0 |
| E5 | 4,136,929 | 129,381 | 4,007,548 |
| E6 L1 | 4,136,929 | 1,258,773 | 2,878,156 |
| E6 L2 | 4,136,929 | 3,285,121 | 851,808 |
| E6 L3 | 4,136,929 | 4,136,929 | 0 |

All ten return `[B,101]` logits, finite, and are not softmax outputs. Head H1 is
`Dropout(0.2) → Linear(1280,101)`; E1 is `Dropout(0.2) → Linear(256,101)`.
EfficientNetB0 has 16 `StochasticDepth` modules, all with `p = 0.0`.

The level boundaries were verified **by parameter name**, not just by count:
every tensor inside the slice is trainable and every tensor outside it is
frozen. Backbone module counts are `len(features) = 19` (MobileNetV2) and
`9` (EfficientNetB0); the CP4 slices `[17:19]`, `[14:19]`, `[0:19]`, `[7:9]`,
`[6:9]`, `[0:9]` therefore behave exactly as specified.

### 5.4 Pretrained weights (MEASURED)

| Family | Enum | File | SHA-256 | Bytes |
|---|---|---|---|---|
| MobileNetV2 | `MobileNet_V2_Weights.IMAGENET1K_V1` | `mobilenet_v2-b0353104.pth` | `b0353104…ee9889` | 14,212,972 |
| EfficientNetB0 | `EfficientNet_B0_Weights.IMAGENET1K_V1` | `efficientnet_b0_rwightman-7f5810bc.pth` | `7f5810bc…a14934` | 21,444,401 |

`DEFAULT` is never used. Scratch runs record no weights.

### 5.5 BatchNorm policy (MEASURED)

After `model.train()`, the frozen-BN policy is re-applied:

- MobileNetV2 pretrained: **0 of 52** BN modules in training mode.
- EfficientNetB0 pretrained: **0 of 49**.
- E1 scratch: 8 of 8 in training mode (correct — BN must update).
- E2 scratch: 52 of 52 in training mode (correct).

### 5.6 Optimizer and scheduler (MEASURED)

- AdamW, weight decay 1e-4, and **every trainable parameter covered exactly once** in all ten configs.
- E1/E2/E3/E5: one group at 1e-3.
- E4/E6: two groups, backbone 1e-4, head 1e-3.
- `ReduceLROnPlateau(mode=min, factor=0.1, patience=3, min_lr=1e-6)`.
- Observed: constant metric leaves LR unchanged for four calls, reduces
  ×0.1 on the fifth, reduces all groups together, never goes below 1e-6.

### 5.7 GPU peak memory — the owner-requested direct measurement (MEASURED)

FP32, 128 px, real `build_model` + `build_optimizer` + 3 optimisation steps,
peak reset after cache clear. Device total 4,096 MiB.

| Config | Peak allocated | Peak reserved | Headroom |
|---|---:|---:|---:|
| E1 | 727.4 MiB | 1,048.0 MiB | 3,047.7 MiB |
| E2 | 1,618.6 MiB | 1,778.0 MiB | 2,317.7 MiB |
| E3 | 246.4 MiB | 340.0 MiB | 3,755.7 MiB |
| E4 L1 | 253.2 MiB | 342.0 MiB | 3,753.7 MiB |
| E4 L2 | 259.3 MiB | 450.0 MiB | 3,645.7 MiB |
| **E4 L3** | **1,618.5 MiB** | **1,778.0 MiB** | **2,317.7 MiB** |
| E5 | 253.3 MiB | 346.0 MiB | 3,749.7 MiB |
| E6 L1 | 262.5 MiB | 446.0 MiB | 3,649.7 MiB |
| E6 L2 | 277.3 MiB | 382.0 MiB | 3,713.7 MiB |
| **E6 L3** | **1,856.4 MiB** | **2,038.0 MiB** | **2,057.7 MiB** |

Batch-size probes (not the approved batch, measured to establish headroom):

| Config | bs 96 | bs 128 |
|---|---:|---:|
| E4 L3 | 2,688 MiB | 3,528 MiB (568 MiB free) |
| E6 L3 | 3,104 MiB | **OOM** |
| E6 L2 | 668 MiB | 694 MiB |

**Interpretation — this closes the E4 gap.** E4's memory had only been *proxied*
from E2 because the graph is the same with BN in eval mode. The direct
measurement confirms the proxy: E4 L3 uses 1,618.5 MiB allocated versus E2's
1,618.6 MiB, a 0.1 MiB difference. The proxy was sound.

E4 L1 and L2 are far cheaper (≤ 450 MiB reserved) because the frozen prefix
stores no activation for backpropagation. The earlier worry applied only to L3.

E6 L3 at batch 128 OOMs, which independently confirms that batch 64 was the
right approved choice rather than an arbitrary one.

### 5.8 Checkpoint and resume (MEASURED)

- `best.pt` + `last.pt` + JSON sidecars; payload carries model, optimizer,
  scheduler, epoch, best metric and RNG states.
- Restored `state_dict` is **bit-identical** to the saved one.
- Adam moments and step count restored exactly.
- A resumed optimisation step reproduces the uninterrupted loss to
  1e-9 and produces **bit-identical weights**.
- Metadata carries the config hash, and `train.py` refuses a checkpoint whose
  hash differs from the current config.

### 5.9 Config guard rails (MEASURED)

Rejected, each with `ConfigError`: image 160, batch 32, AMP, seed 43, RRC scale
(0.8,1.0), eval resize 146, dropout 0.5, weight decay 1e-3, scheduler patience 5,
early-stop patience 10, E1 declared pretrained, E1 budget 80 epochs. The
unmodified E1 config still validates afterwards.

### 5.10 Metrics (MEASURED)

Confusion matrix orientation (rows = true, cols = predicted), top-1, macro F1,
per-class precision/recall and top-k all match hand-computed values, including
a constant predictor on 101 classes giving exactly 5/500 = 0.01.

---

## 6. Smoke tests (MEASURED — explicitly NOT results)

2,000 train / 500 validation images, drawn by striding the manifest so the
subset spans **101 distinct training classes** (a plain truncation would have
returned only `apple_pie`, hiding label errors). 1–2 epochs, batch 64, 128 px,
FP32. Every run is tagged `[SMOKE RUN - not a result]` in its resolved config.

| Config | Epoch | Train s | Train img/s | Val s | Val top-1 | Val loss |
|---|---:|---:|---:|---:|---:|---:|
| E1 | 1 | 28.83 | 69.4 | 22.60 | 0.036 | 4.5562 |
| E1 | 2 | 3.83 | 522.6 | 0.60 | 0.034 | 4.4306 |
| E3 | 1 | 31.30 | 63.9 | 22.16 | 0.196 | 3.6492 |
| E3 | 2 | 3.46 | 577.9 | 0.70 | 0.268 | 3.1472 |
| E4 L1 | 1 | 27.80 | 71.9 | 22.74 | 0.202 | 3.6723 |
| E4 L1 | 2 | 3.54 | 564.3 | 0.65 | 0.296 | 3.0416 |
| E6 L3 | 1 | 30.99 | 64.5 | 22.75 | 0.258 | 3.2229 |
| E6 L3 | 2 | 6.15 | 325.3 | 0.75 | 0.346 | 2.7008 |

**Two things to read from this table.**

1. **Epoch 1 is ~8× slower than epoch 2.** The difference is one-time worker-pool
   start-up (8–26 s per pool, as Phase 0 documented) plus CUDA warm-up. Both
   pools start lazily, so validation pays it too. Steady state is what matters
   for planning.
2. **The pretrained models actually learn.** E3 val top-1 rises 0.196 → 0.268 and
   E6 L3 0.258 → 0.346 in a single extra epoch on 2,000 images. Random
   initialisation cannot do that, so weight loading is genuinely working; E1,
   from scratch, correctly sits at chance (≈ 1/101) with loss ≈ ln(101) = 4.615.

The smoke throughput also cross-checks against Phase 0's real-data benchmarks
(R1: MobileNetV2 scratch 300 img/s; R4: E1 862 img/s, measured with weaker loader
settings), so these are the right order of magnitude.

---

## 7. Defects found during Phase 1 and fixed

Reported for completeness, because they are exactly what verification exists for.

1. **`build_optimizer` dropped the E1 convolutional trunk.** For models without a
   `.features` attribute it collected only the classifier, so the optimizer
   covered 25,957 of 1,199,173 parameters and raised a coverage error. This would
   have made E1 untrainable. Fixed to use all trainable parameters in a single
   group for scratch/frozen runs, and the CP6 two-group split only for
   fine-tuning. Verified: coverage now exact for all ten configs.
2. Three failures were **defects in the verification harness, not the code**, and
   were corrected: the S5 subset was a single class (so shuffled order could not
   differ); the S11 assertion compared a two-element `min_lrs` list to a
   one-element list; the S13 snapshot was taken after advancing the model one
   extra step. None of these affected any production path.

---

## 8. Derived feasibility update (DERIVED — not measured on the full dataset)

Projections assume the per-image cost of the cached smoke subset transfers to
the full split. That assumption is **not** proven; first full-dataset epochs will
also pay cold page-cache I/O.

| Config | Steady state | Projected full epoch (68,175 + 7,575) |
|---|---|---:|
| E1 | 522.6 train / 829.2 val img/s | ≈ 2.33 min |
| E3 | 577.9 / 710.2 | ≈ 2.14 min |
| E4 L1 | 564.3 / 770.4 | ≈ 2.18 min |
| E6 L3 | 325.3 / 664.9 | ≈ 3.68 min |

Extrapolating to the full epoch budgets (E1 50, E2 50, E3 30, E4 30×3, E5 30,
E6 30×3 = 340 epochs) gives roughly **12–22 hours of machine time for all ten
configurations**, and roughly **9–14 hours for six** (one fine-tuning level per
family). Early stopping should reduce both. This supersedes nothing in the
Phase 0 review — it is a first real-data cross-check of it, and it remains an
estimate until full epochs are run.

---

## 9. Decisions required before training

**None of these is something I will decide unilaterally.**

### D-Q1 — E4 and E6 have three fine-tuning levels each, not one (blocking)

CP4/CP5/CP6 define L1, L2 and L3, and I have implemented and verified all three
for both families. That is **10 configurations, not 6 runs**, and CP6 assigns
30 epochs to each. This was not costed in the approved time budget. Options:

| Option | Runs | Derived machine time | Scientific cost |
|---|---:|---:|---|
| (a) Run all levels | 10 | ≈ 12–22 h | full CP4/CP6 design honoured; answers "how much unfreezing helps" |
| (b) One level per family (recommend L3) | 6 | ≈ 9–14 h | loses the L1/L2 comparison; E4/E6 become pretrained-vs-scratch evidence only |
| (c) L3 first, L1/L2 only if time allows | 6 → 10 | staged | keeps the deadline safe, keeps the ablation optional |

This also determines when the 22 November 08:00 contingency check is likely to
trigger, so it must be settled before the first run starts.

### D-Q2 — CP6 label-smoothing screening is not implemented

CP6 states: *"Evaluate label smoothing on S1, comparing 0.0 and 0.1. Do not
assume it improves results."* All configs currently use 0.0. A screening
comparison is at least two additional runs. Options: run the screen on the
cheapest converging configuration (E3, frozen), fix 0.0 and record the
deviation, or defer.

### D-Q3 — `--resume` starts a new run directory

Resume is bit-exact (proven in S13), but it creates a fresh run directory and a
fresh `metrics.csv`, so a resumed run's history is split across two folders.
Recommended fix before multi-hour runs: append to the original run directory.
Small change, but it touches logging, so I am asking first.

### D-Q4 — Confirm the colour-jitter magnitudes

0.2 / 0.2 / 0.2 / 0.02 is my concrete reading of CP6's "mild color jitter".

### D-Q5 — Authorise the `146 → 147` typo fix

`docs/PHASE0_REVIEW.md` §7.C says 146 px; ⌈128 / 0.875⌉ = 147, and the
implementation uses 147 (proven in S3). The review file is not protected, but it
is an accepted Phase 0 artefact, so I will not edit it without permission.

### D-Q6 — Thermal policy for long runs

Task 0.F validated only 18 minutes at 86–87 °C. Because epochs are 2–4 minutes,
checkpoint-resume can bridge any thermal interruption. Please confirm the policy:
stop and resume manually after cooldown, or unattended with automatic
`--resume` after a fixed pause.

---

## 10. Consequence for each experiment

| Exp | Implementation status | Measured support | What is still unknown |
|---|---|---|---|
| **E1** | Complete, verified, smoke-trained | 1,199,173 params; 1,048 MiB; 522.6 img/s steady | full-split epoch time; convergence |
| **E2** | Complete, verified (no smoke run) | 2,353,253 params; 1,778 MiB | throughput on the full split; convergence from scratch in 50 epochs |
| **E3** | Complete, verified, smoke-trained | head-only 129,381; 340 MiB; 577.9 img/s; val 0.196→0.268 in 2 epochs | final accuracy |
| **E4 L1** | Complete, verified, smoke-trained | 1,015,461 trainable; 342 MiB; 564.3 img/s; val 0.202→0.296 | selection among L1/L2/L3 (D-Q1) |
| **E4 L2** | Complete, verified | 1,810,725 trainable; 450 MiB | throughput and accuracy |
| **E4 L3** | Complete, verified | 2,353,253 trainable; **1,778 MiB measured directly** | throughput and accuracy |
| **E5** | Complete, verified | head-only 129,381; 346 MiB | throughput and accuracy; zero end-to-end measurements so far |
| **E6 L1** | Complete, verified | 1,258,773 trainable; 446 MiB | throughput and accuracy |
| **E6 L2** | Complete, verified | 3,285,121 trainable; 382 MiB | throughput and accuracy |
| **E6 L3** | Complete, verified, smoke-trained | 4,136,929 trainable; **2,038 MiB**; 325.3 img/s; val 0.258→0.346 | throughput at scale, accuracy; bs128 confirmed infeasible |

---

## 11. Where measurement does not decide

Stated plainly so no inference is overstated:

- **Smoke accuracy is not evidence about final accuracy.** Two epochs on 2,000
  images only proves the pipeline learns. It says nothing about E1 vs E2, or L1
  vs L2 vs L3.
- **The memory numbers do not prove throughput.** They bound feasibility at batch
  64, nothing more.
- **Projected epoch times are derived** from a cached 2,500-image subset and are
  not measurements of a full epoch. Cold-cache first epochs will be slower.
- **The E4-proxy question is now closed for memory, not for speed.** E4 L3's
  memory equals E2's because the graph is identical; its step time has still not
  been measured on the full split.
- **E5 has no end-to-end measurement at all** beyond memory. Its epoch time could
  differ materially from the MobileNetV2 family.
- **Nothing here validates the experimental comparison itself.** Whether the
  matrix supports the intended scientific claims is a CP2 design question that
  this phase does not address.
- **Thermal stability at 30–50 epoch duration is untested.** Task 0.F covered
  18 minutes.

---

## 12. Request

I am **stopping here** and not starting training.

To proceed I need:

1. authorisation to begin Phase 2/full training;
2. a decision on **D-Q1** (10 configs, 6 configs, or staged) — this is blocking
   because it sets the schedule and the contingency date;
3. decisions on **D-Q2** through **D-Q6**, or explicit permission to proceed with
   the documented defaults.

**Reproduce this report's evidence:**

```powershell
D:\projet_dl\.venv\Scripts\python.exe D:\projet_dl\scripts\verify_phase1.py
```
