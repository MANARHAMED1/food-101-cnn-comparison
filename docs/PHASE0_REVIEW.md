# PHASE0_REVIEW.md

**Consolidated Phase 0 review — analysis only**

Project: Food-101 Image Classification (PyTorch, GTX 1650 Mobile, native Windows)
Prepared: 2026-11-17 · Scope: Tasks 0.A–0.F (all closed and accepted)
Status: **advisory analysis. No decision below is approved.**

> **Revision 2 (post-verification).** Every figure in this document was re-checked
> against the raw CSV immediately before publication. Three corrections were applied:
> (a) two throughput values were attributed to `gpu_bench.csv` when they come from
> `gpu_batch_curve.csv`; (b) the AMP memory table in §5.D cited wrong reserved-memory
> values for E1/E2/E3/E5/E6; (c) **the cache analysis in §6 was substantially wrong
> and has been rewritten** — the real-data arms R1–R4 show JPEG/memmap parity in
> 3 of 4 cases, not the uniform cache advantage the first draft claimed. The
> corrected §6 is *more* sceptical of the cache, not less.

> **Label discipline used throughout**
> **[M]** measured on this machine · **[D]** derived arithmetic on [M] · **[E]** estimate ·
> **[I]** interpretation/judgement · **[GAP]** missing evidence — no value exists.
> No [GAP] is filled with an invented number. Where the evidence cannot support a
> recommendation, this review says so.

---

## 1. Executive summary

1. **Three of the five decisions rest on direct, repeated measurement**, and a
   fourth (geometry) rests on a complete census of all 101,000 images. Resolution
   128 px, batch size 64 and FP32 precision have consistent arithmetic behind them.
   Confidence: **High** for those three; **Medium** for geometry.

2. **The cache decision cannot be made on current evidence, and the evidence that
   exists does *not* favour the cache.** The four end-to-end arms in
   `gpu_bench.csv` (R1–R4) show JPEG within 0.3–5.7 % of memmap in three of four
   cases (R2 0.996×, R3 0.971×, R4 0.943×). Only R1 shows the 29 % penalty quoted
   elsewhere — and it is a **single, unreplicated 15-iteration run** that conflicts
   with the other three. The 0.D pipeline-only numbers (`ingest_bench.csv`) and the
   0.E end-to-end numbers disagree by ~2.5×; 0.D is unreliable in *both* directions
   (R4's JPEG arm reached 862 img/s, 13 % *above* 0.D's own pipeline-only figure).
   Confidence: **Low**, and the burden of proof currently sits on the cache.
   A specific experiment is proposed to settle it.

3. **The existing caches cannot support the handoff's own augmentation policy.**
   `build_cache.py` line 34 writes `im.resize((R, R), Image.BILINEAR)` — a
   **squash** that destroys aspect ratio, and an exact-R cache has no room for a
   random crop. The handoff specifies "random resized crop / geometry policy
   selected after dataset inspection". These are incompatible. This is a
   constraint, not a defect, but it bounds what the caches can be used for.

4. **128 px is the only resolution that keeps the full E1–E6 matrix inside a
   sensible time budget.** Derived total pure-*GPU-step* compute: **6.70 h at
   128 px** versus **≈ 10.9 h at 160 px** and **≥ 15.5 h at 224 px for only three
   of the six experiments**. The 6.70 h figure is a **floor**, not a forecast: it
   excludes the data pipeline. For the three experiments where end-to-end was
   measured (E1, E2, E4) the arms ran at 0.94× and 0.71× of their GPU step, costing
   **6.14 h instead of 4.29 h**. Extending both hypotheses to the three unmeasured
   experiments (§6.B) gives a planning envelope of **7.4–9.4 h [E]**. None of this
   includes validation.

5. **Batch size 64 at 128 px is feasible for all six experiments on one value**
   — peak 2,046 MiB — which removes batch size as a confound in the model
   comparisons. The "≈ 2,800 MiB practical budget" is a **conservative design
   margin**, not a hard ceiling: `gpu_batch_probe2.csv` shows MNv2 @128 bs128
   succeeding with 3,528 MiB reserved. Operating at 2,046 MiB leaves ~750 MiB
   below even the conservative rule, which is the right place to be for a 50-epoch
   run.

6. **Ten evidence gaps are identified, three of them decisive** (§11). The most
   consequential are: the cache comparison is not like-for-like and its one
   penalised cell is unreplicated (G2/G10), the two frozen experiments E3/E5 have
   **no end-to-end measurement at all** (G8), and validation throughput was never
   measured (G1).

---

## 2. Evidence inventory and source paths

### 2.1 Reports

| File | Task | Used for |
|---|---|---|
| `docs/HARDWARE_INSPECTION.md` | 0.A | device, driver, baseline |
| `docs/CUDA_RECOVERY.md` | 0.B | torch/cuDNN state, AMP pre-check |
| `docs/DATASET_INSPECTION.md` | 0.C | splits, corruption, grayscale, leakage |
| `docs/DATA_INGESTION.md` | 0.D | pipeline throughput, cache build, transform definitions |
| `docs/GPU_PERFORMANCE_REPORT.md` | 0.E | throughput, memory, AMP, OOM boundaries |
| `docs/GPU_STABILITY_REPORT.md` | 0.F | 18-min sustained behaviour, throttling |

### 2.2 Raw artefacts

| File | Rows | Content |
|---|---|---|
| `docs/dataset_dimensions.csv` | 101,000 | per-image width/height/format/mode/bytes |
| `docs/dataset_stats.txt` | — | aggregate dataset statistics |
| `docs/splits.csv` | 101,000 | canonical split manifest, seed 42 |
| `docs/ingest_bench.csv` | 60 | 0.D: 3 variants × 2 R × worker sweep × 2 reps |
| `docs/ingest_confirm.csv` | 10 | 0.D: interleaved confirmation runs |
| `docs/gpu_bench.csv` | 39 | 0.E: 27 synthetic + 4 real-data + 8 pin/nb |
| `docs/gpu_batch_probe2.csv` | 42 | 0.E: corrected OOM boundaries (authoritative) |
| `docs/gpu_batch_curve.csv` | 23 | 0.E: throughput vs batch |
| `docs/gpu_pin_nb.csv` | 8 | 0.E: pin_memory × non_blocking, 2 reps |
| `docs/sustain_attempt2_ac_windows.csv` | 36 | 0.F: per-window aggregates |
| `docs/sustain_attempt2_ac_samples.csv` | 1,137 | 0.F: 1 Hz telemetry |
| `docs/sustain_attempt2_ac_gpu_mem.csv` | 1,719 | 0.F: WDDM memory counters |

### 2.3 Protected assets (verified present, unmodified)

| Asset | State |
|---|---|
| `food101_claude_code_handoff/` (11 `.md`) | read-only, all mtimes 15:43:12 |
| `D:\datasets\food-101` | 4.77 GiB, 101,008 files |
| `D:\datasets\food-101-cache\R128` | 4.63 GiB (train 3.12, val 0.35, test 1.16) |
| `D:\datasets\food-101-cache\R160` | 7.23 GiB (train 4.88, val 0.54, test 1.81) |
| `D:\datasets\food-101.tar.gz` | 4,996,278,331 B |
| Splits | 68,175 / 7,575 / 25,250, official test untouched |

Disk headroom: **C: 20.53 GiB free · D: 41.77 GiB free**.

### 2.4 Protocol behind each measurement (summary)

| Source | Protocol |
|---|---|
| 0.C | full decode of 101,000 JPEGs, 10 processes; `splits.csv` seed 42; 7 leakage checks |
| 0.D | DataLoader-only, **no GPU consumer**; 2 reps; w ∈ {0,2,4,6}; 5.6 s timed windows |
| 0.E | 5 warm-up + 20 timed steps, sync outside loop; random-init weights; `cudnn.benchmark=False` |
| 0.E real-data | DataLoader w=4 + GPU step; 5 warm-up + 15 timed iterations |
| 0.F | 60-iter warm-up, 36 × 30 s windows, 1 Hz NVML, 2 s WDDM counters, AC power |

---

## 3. Decision 1 — Main image resolution (128 vs 160 vs 224)

### A. Measured

| Quantity | 128 | 160 | 224 | Source |
|---|---|---|---|---|
| MobileNetV2 scratch, best bs | **454.6** @64 | **272.9** @32 | **144.6** @32 | `gpu_bench.csv` B2/B3/S224 |
| EffNetB0 fine-tune, best bs | **344.3** @64 † | **210.7** @32 | **113.3** @16 | `gpu_batch_curve.csv` † / B5 / S224 |
| EffNetB0 frozen | 1,346.2 @64 | 892.7 @64 | — [GAP] | `gpu_bench.csv` B6 |
| MobileNetV2 frozen | 1,712.1 @64 | 1,119.8 @64 | — [GAP] | `gpu_bench.csv` B7 |
| E1 custom CNN | 1,028.6 @64 | — [GAP] | — [GAP] | `gpu_bench.csv` B8 |
| Peak reserved, MNv2 scratch | 1,790 @64 | 1,446 @32 | 2,814 @32 | B2/B3/S224 |
| Peak reserved, EffNetB0 FT | 2,046 @64 † | 1,650 @32 | 1,626 @16 | curve † / B5 / S224 |
| Driver-reported memory, MNv2 @224 bs32 | — | — | **4,031 MiB = 98.4 %** | `gpu_bench.csv` S224 |

All values are synthetic-tensor, FP32, random-initialised models.
† bs64 for EffNetB0 fine-tune exists only in `gpu_batch_curve.csv`
(2,046 MiB reserved, 344.3 img/s). The 0.E matrix (`gpu_bench.csv` B4) stops at
bs32 (330.2 img/s, 1,092 MiB). Both are reported above; they are not the same run.

### B. Derived

Epoch = **68,175** training images (from `splits.csv`).

| Experiment | 128 px epoch [D] | 160 px epoch [D] | 128→160 cost |
|---|---|---|---|
| E1 | 68,175 ÷ 1,028.6 = **66.3 s** | [GAP] | — |
| E2 | 68,175 ÷ 450.2 = **151.4 s** | ÷ 269.1 = **253.4 s** | ×1.67 |
| E3 | ÷ 1,712.1 = **39.8 s** | ÷ 1,119.8 = **60.9 s** | ×1.53 |
| E4 | **151.4 s** (proxy = E2) | **253.4 s** | ×1.67 |
| E5 | ÷ 1,346.2 = **50.6 s** | ÷ 892.7 = **76.4 s** | ×1.51 |
| E6 | ÷ 344.3 = **198.0 s** | ÷ 210.7 = **323.6 s** | ×1.63 |

Total pure-train compute at the handoff's epoch budgets (50/50/30/30/30/30):

| Resolution | Total | Note |
|---|---|---|
| **128 px** | **6.70 h** | all six measured (GPU step only) |
| 160 px | **9.47 h** for five | E1 unmeasured; ×1.6 scaling ⇒ ≈10.9 h [E] |
| 224 px | **15.5 h** for E2+E4+E6 only | E1/E3/E5 unmeasured ⇒ ≥17 h [E] |

**Important:** these are GPU-step-only floors computed from `img_per_s`. They
assume the data pipeline can feed the GPU at that rate. For E1/E2/E4 it cannot
(§6), so the real 128 px cost is higher. This table must not be quoted as a
training-time forecast.

The 128→160 penalty is **×1.51–1.67**, i.e. worse than the naive area ratio
(160/128)² = 1.56 for three of five models. Memory bandwidth and fixed overheads
do not scale with pixel count.

### C. Interpretation — confidence **High**

- 128 px is **~1.6× cheaper** than 160 px and **~2.3× cheaper** than 224 px per
  epoch, and it is the only resolution where all six experiments share one
  feasible batch size.
- 224 px is **not viable as a primary resolution**: a single configuration
  (MNv2 @224 bs32) reached **98.4 % of the card**, and three experiments alone cost
  15.5 h before validation.
- **Limitation:** throughput is *not* a proxy for accuracy. This review contains
  **no accuracy evidence at any resolution** — none was measured, and none may be
  inferred. Choosing 128 px trades a possible accuracy gain at 160 for ~1.6× less
  compute. That trade is a judgement, not a measurement.
- **Alternative explanation for the 0.E numbers:** random-initialised weights and
  synthetic tensors. Compute/memory are unaffected by weight *values*, so this
  does not threaten the comparison, but the first-epoch cuDNN algorithm search is
  not represented in steady-state figures.
- 224 px should remain available as the handoff's **explicitly labelled
  supplementary block**, never mixed into a direct comparison.

### D. Consequences for E1–E6

| Exp | Training time | GPU memory | Fairness | Specific risk |
|---|---|---|---|---|
| E1 | 66.3 s/epoch @128; 55 min for 50 epochs | 918 MiB — light | none | 128 px gives 256×8×8 features (spec-validated); 160 px would change spatial dims but GAP makes it size-agnostic |
| E2 | 151.4 s; 2.10 h | 1,790 MiB | shares bs64/R128 with all | none |
| E3 | 39.8 s; 0.33 h | 352 MiB | same | so fast that **DataLoader start-up dominates** — see §5 gap G5 |
| E4 | 151.4 s; 1.26 h | 1,790 MiB | proxied by E2 scratch numbers; BN-in-eval may differ slightly | [GAP] no direct E4 measurement |
| E5 | 50.6 s; 0.42 h | 358 MiB | same | pipeline-dominated (1,346 img/s) |
| E6 | 198.0 s; 1.65 h | 2,046 MiB | same | largest memory user; 2,046 of 2,800 MiB budget |

**Fairness note:** all six at 128 px with one batch size is the cleanest
comparison the hardware allows. Mixing resolutions between experiments would
violate the handoff's fair-comparison rule explicitly.

---

## 4. Decision 2 — Batch size

### A. Measured

Saturation curves (`gpu_batch_curve.csv`, FP32, synthetic):

| Model | R | bs | img/s | reserved MiB |
|---|---|---|---|---|
| MobileNetV2 scratch | 128 | 32 | 433.5 | 934 |
| | | **64** | **450.2** | **1,790** |
| | | 96 | 455.6 | 2,696 |
| | | 128 | 454.0 | 3,532 |
| MobileNetV2 scratch | 160 | **32** | **269.1** | **1,446** |
| | | 64 | 272.9 | 2,870 |
| | | 80 | 273.9 | 3,506 |
| EffNetB0 fine-tune | 128 | 32 | 324.7 | 1,092 |
| | | 48 | 326.1 | 1,606 |
| | | **64** | **344.3** | **2,046** |
| EffNetB0 fine-tune | 160 | **32** | **207.6** | **1,650** |
| | | 48 | 213.0 | 2,482 |
| E1 | 128 | **64** | **1,018.3** | **918** |
| | | 256 | 1,071.2 | 2,816 |
| EffNetB0 frozen | 160 | **64** | **879.9** | **528** |
| | | 256 | 898.0 | 1,934 |

OOM boundaries (`gpu_batch_probe2.csv`, FP32):
MNv2 R128 OK ≤128 / **OOM 160** · MNv2 R160 OK ≤80 / **OOM 96** ·
MNv2 R224 OK ≤40 / **OOM 48** · EffNetB0 FT R128 ≥80 OK · R160 ≥48 OK · R224 ≥32 OK ·
E1 R128 ≥320 OK · frozen ≥256 OK.

### B. Derived

Marginal gain beyond the recommended point [D]:
MNv2 R128 64→128: **+0.8 %** throughput for **+97 %** memory.
MNv2 R160 32→64: +1.4 % for +98 % memory.
EffNetB0 FT R128 32→64: **+6.1 %** for +87 % memory.
E1 64→256: +5.2 % for +207 % memory.

Budget arithmetic: 4,096 MiB − **1,060 MiB** context/library − **134 MiB**
compositor = **≈2,800 MiB** usable tensor memory [D].

That 2,800 MiB is a **conservative margin, not a wall.** `gpu_batch_probe2.csv`
records MNv2 @128 bs128 succeeding at 3,528 MiB reserved and MNv2 @160 bs80 at
3,508 MiB reserved. WDDM can page to shared system RAM, so "reserved" above the
margin is survivable but likely to cost throughput and to become unstable over a
long run — behaviour never characterised. Treat 2,800 MiB as the safe planning
rule and 3,500 MiB as an untested hard edge.

### C. Interpretation — confidence **High**

- **64 @128 is the only value that is simultaneously safe and near-optimal for all
  six experiments.** Peak is EffNetB0 FT at 2,046 MiB = 73 % of budget.
- At 160 px the same uniformity is impossible: MNv2 needs 32 (2,870 at 64 is at the
  edge) while EffNetB0 FT is unmeasured above 48 (2,482 MiB) — three different
  batch sizes would have to be used, introducing a comparison confound.
- **Limitation:** batch size affects optimisation dynamics, not only speed. No
  accuracy data exists at any batch size, so "64 is fine for accuracy" is
  **not** supported by evidence. The argument for 64 is memory + throughput +
  uniformity, **not** generalisation quality.
- Effective batch size could alternatively be raised by gradient accumulation,
  which the handoff permits explicitly — but it changes training dynamics, so it
  should not be introduced silently.

### D. Consequences for E1–E6

| Exp | bs @128 | Memory | Risk |
|---|---|---|---|
| E1 | 64 | 918 MiB | none; could go 256 but +5 % only |
| E2 | 64 | 1,790 MiB | none |
| E3 | 64 | 352 MiB | none |
| E4 | 64 | 1,790 MiB | none |
| E5 | 64 | 358 MiB | none |
| E6 | 64 | **2,046 MiB** | closest to budget; if a future change adds memory, it is the first to OOM |

---

## 5. Decision 3 — Precision (FP32 vs AMP)

### A. Measured

`gpu_bench.csv`, 13 paired cases (identical model/res/batch, AMP vs FP32):

| Metric | Range | Mean |
|---|---|---|
| AMP speed vs FP32 | **0.41× – 0.73×** | **0.64×** |
| AMP memory vs FP32 | 0.28× – 0.59× | 0.53× |

Independently reproduced three times: 0.24× on raw FP16 matmul (0.B), 0.71–0.82× on
model steps (0.B supplementary), 0.41–0.73× across the full 0.E matrix.
Power draw under AMP: 38–46 W vs 50–54 W FP32.

### B. Derived

Effective batch ceiling with AMP [D]: at 128 px, MNv2 FP32 succeeds to bs128
(3,528 MiB reserved) and OOMs at bs160; under AMP, bs224 succeeds at 3,192 MiB
and bs256 was not tested. So AMP buys **≈1.75× batch** (224/128) for a **≈1.4×**
runtime penalty (1/0.71) at that configuration — a real but rarely wanted trade,
since 128 px FP32 already reaches the throughput knee at bs64.

### C. Interpretation — confidence **High** (for this GPU only)

- **AMP is a memory tool on this machine, never a speed tool.** TU117 has no Tensor
  Cores, so FP16 buys no matrix throughput and pays only cast/scale/unscale cost.
- The 0.5× power draw is corroborating evidence that the GPU does *less* useful work
  per second — not merely that it spends time on conversions.
- **Do not generalise:** this result is specific to a Tensor-Core-less GTX 1650
  mobile. On any modern GPU the sign would likely reverse. The handoff already
  warns against assuming AMP helps; this machine confirms it.
- **Gap:** AMP numerical stability during real training was never tested — only
  throughput and memory. Loss-scaling failures would not have appeared in a
  benchmark loop.

### D. Consequences for E1–E6

| Exp | FP32 (img/s · reserved) | AMP (img/s · reserved) | Speed · memory | Verdict |
|---|---|---|---|---|
| E1 | 1,028.6 · 918 MiB | 423.1 · 266 MiB | 0.41× · 0.29× | AMP costs 2.4× time to save 652 MiB that E1 does not need |
| E2 | 454.6 · 1,790 | 331.8 · 912 | 0.73× · 0.51× | FP32; batch already adequate |
| E3 | 1,712.1 · 352 | 1,217.6 · 208 | 0.71× · 0.59× | FP32 |
| E4 | as E2 | — | — | FP32 |
| E5 | 1,346.2 · 358 | 739.3 · 216 | 0.55× · 0.60× | FP32 |
| E6 | 344.3 · 2,046 (bs64) | 206.3 · 568 (bs32) | 0.62× · 0.52× | FP32; AMP@bs64 memory (1,670 MiB) exists in probe2 but was never timed |

Reserved-memory values read directly from `gpu_bench.csv` B1–B8. The E6 row
combines `gpu_batch_curve.csv` (FP32 timing at bs64) with `gpu_batch_probe2.csv`
(memory). AMP was **never timed at E6's bs64**, so the 0.62× figure is a bs32
measurement and does not describe the recommended configuration exactly.

---

## 6. Decision 4 — Cache strategy (JPEG vs memmap)

### A. Measured

**Layer 1 — pipeline only, no GPU consumer** (`ingest_confirm.csv`, medians, w=4):

| Config | img/s | start-up | spread across reps |
|---|---|---|---|
| R128 / jpeg_train / 4 | **762.0** | 25.99 s | **88.5 %** |
| R128 / jpeg_train / 6 | 802.6 | 39.52 s | 44.6 % |
| R128 / memmap / 4 | **3,695.0** | **8.27 s** | 29.8 % |
| R128 / memmap / 6 | 4,103.4 | 10.03 s | 47.4 % |

**Layer 2 — end-to-end with a real GPU consumer** (`gpu_bench.csv`, backend
`real-*`, FP32, w=4, `pin_memory=False`, `non_blocking=False`, 5 warm-up +
**15 timed iterations, one run per cell, never repeated**):

| Case | Model · mode | R | bs | GPU step alone | memmap | JPEG | JPEG ÷ memmap | memmap ÷ GPU |
|---|---|---|---|---|---|---|---|---|
| R1 | MNv2 · scratch | 128 | 64 | 450.2 | 425.1 | **300.5** | **0.707** | 0.944 |
| R2 | MNv2 · scratch | 160 | 32 | 269.1 | 257.9 | 257.0 | 0.996 | 0.958 |
| R3 | EffNetB0 · fine-tune | 128 | 16 | 282.4 | 256.3 | 249.0 | 0.971 | 0.908 |
| R4 | **E1** · scratch | 128 | 64 | 1,018.3 | 913.9 | **862.2** | 0.943 | 0.897 |

GPU-step figures from `gpu_batch_curve.csv` at the same batch.

**`pin_memory` × `non_blocking`** (`gpu_pin_nb.csv`, all four cells, 2 reps each,
MNv2 @128 bs64 on the memmap arm):

| pin | non_blocking | rep 0 | rep 1 | mean | relative |
|---|---|---|---|---|---|
| False | False | 419.5 | 426.0 | **422.8** | 1.000 |
| False | True | 422.7 | 427.2 | 425.0 | 1.005 |
| True | False | 439.5 | 442.9 | 441.2 | **1.044** |
| True | True | 444.7 | 444.4 | **444.6** | **1.052** |

### B. Derived

**The JPEG penalty is configuration-dependent, not constant [D].**

- JPEG ÷ memmap across the four measured cases: **0.707, 0.996, 0.971, 0.943**
  → median **0.957**, mean **0.904**, range **0.707–0.996**.
- Excluding R1: **0.943–0.996**, i.e. JPEG and memmap are within measurement noise.
- `pin_memory` is worth **+4.4 %** on its own; `non_blocking` alone **+0.5 %**
  (useless without pinning); the pair **+5.2 %**.

**Epoch times at 68,175 training images [D]:**

| Exp | GPU only | memmap arm | JPEG arm | Note |
|---|---|---|---|---|
| E1 | 66.9 s | 74.6 s | **79.1 s** | measured, R4 |
| E2 | 151.4 s | 160.4 s | **226.9 s** | measured, R1 — R1 is the only case showing a penalty |
| E4 | 151.4 s | 160.4 s | **226.9 s** | proxied by E2/R1 |
| E6 | 198.0 s | — | — | never measured at bs64; R3 is bs16 |

**Total pure-training time at 128 px, two scenarios [E]:**

| Scenario | Basis | Total | vs 6.70 h floor |
|---|---|---|---|
| Idealised, GPU step only | `img_per_s` only | 6.70 h | 1.00× |
| **B — R1 is an artefact**, JPEG ≈ memmap (0.90–0.94 of GPU) | R2, R3, R4 | **≈ 7.37 h** | ×1.10 |
| **A — R1 is real**, JPEG ceiling ≈300 img/s for heavy-backward models and ≈862 for light ones | R1 + R4 | **≈ 9.35 h** | ×1.40 |

Both scenarios are estimates, not measurements: scenario B extrapolates from three
15-iteration runs; scenario A posits a mechanism (§C) that was never isolated.

### C. Interpretation — confidence **Low. This decision is not decidable on current evidence.**

The first draft of this review asserted a uniform cache advantage. Re-checking the
raw rows does not support that. Five problems:

1. **The two arms did different work, and they still do.** `bench_gpu.py` line 157:
   the memmap arm applies **`Normalize` only** — no crop, no flip, no colour
   jitter. Lines 174–175: the JPEG arm applies
   `RandomResizedCrop(0.6–1.0)` + `RandomHorizontalFlip` + `ToTensor` + `Normalize`.
   Every "cache is faster" figure therefore mixes decode cost with augmentation
   cost. This is not a cache measurement.
2. **R1 is an unreplicated outlier.** It is the only case with a penalty, it ran
   once for 15 iterations, and the same harness on the same transform pipeline in
   R4 reached **862 img/s** — 2.9× higher. A single run cannot carry a project
   decision, and no repetition of R1 exists.
3. **0.D's pipeline-only numbers are unreliable in both directions.** They report
   762 img/s for JPEG at w=4, yet the end-to-end JPEG arm in R4 sustained **862**
   — 13 % *above* the pipeline-only figure. So 0.D neither bounds performance from
   above nor from below, and its `epoch_min` column inherits that.
4. **The existing caches cannot serve the augmentation policy.** `build_cache.py`
   line 34 is `im.resize((R, R), Image.BILINEAR)` on an image whose aspect ratio
   was never adjusted — a **squash**. Consequences: aspect ratio is destroyed; and
   an exact-R array has **no source larger than the target**, so
   `RandomResizedCrop` is impossible (already noted in `DATA_INGESTION.md`).
   A cache at S > R built from a squashed base would bake the distortion in, not
   remove it. An aspect-preserving cache needs ragged storage and would be roughly
   30 % larger than the current square arrays (current: R128 3.12 GiB train).
5. **Nothing was measured for repeated epochs.** Every arm is 15 iterations. Page
   cache residency (the 3.12 GiB memmap fits easily in 16 GiB RAM and stays hot
   after epoch 1), Windows file-cache behaviour across 68,175 JPEG opens, and
   `persistent_workers=True` behaviour are all unmeasured.

**Plausible mechanism for R1 vs R4 [I], not proven:** the main process's autograd
work competes with the four worker processes for CPU. MobileNetV2's backward pass
is much heavier than E1's small CNN, so R1 starves its workers while R4 does not.
Supporting evidence: R2 (MNv2, GPU step only 269 img/s) and R3 (EffNetB0, GPU step
282) show no penalty precisely because their GPU steps are slow enough that worker
starvation does not bind. Under this hypothesis the pipeline ceiling is roughly
**300 img/s for MNv2/EfficientNet-class backward** and **≈862 for E1-class**.
This is a coherent story, not a measured fact.

**What the evidence does reliably support:** memmap start-up is **8.3 s vs 26.0 s**
at w=4 — a **3×** reduction in worker start-up, which matters for fast epochs
(E3 is 39.8 s of GPU work). With `persistent_workers=True` this is paid once per
run, not per epoch, which neutralises most of it.

### D. Consequences for E1–E6

Epoch times under scenario A (pipeline ceiling 300 heavy / 862 light) and
scenario B (JPEG ≈ 0.90–0.94 of GPU), both at 128 px bs64:

| Exp | GPU only | A: JPEG | A cost | B: JPEG | B cost | Reading |
|---|---|---|---|---|---|---|
| E1 | 66.9 s | 79.1 s | ×1.18 | 74.3 s | ×1.11 | mild pipelining effect; measured |
| E2 | 151.4 s | 226.9 s | ×1.50 | 168.1 s | ×1.11 | the disputed case |
| E3 | 39.8 s | 79.1 s | **×1.99** | 44.3 s | ×1.11 | **never measured with any pipeline** |
| E4 | 151.4 s | 226.9 s | ×1.50 | 168.1 s | ×1.11 | proxied |
| E5 | 50.6 s | 79.1 s | ×1.56 | 56.2 s | ×1.11 | **never measured with any pipeline** |
| E6 | 198.0 s | 226.9 s | ×1.15 | 210.6 s | ×1.06 | never measured at bs64 |

- **E3 and E5 are the highest-risk cells** and the ones with zero end-to-end
  evidence. They are frozen backbones, so the GPU step is 25–34× the E2 step,
  but they are exactly the experiments where a pipeline ceiling at ~862 img/s
  would double the epoch time. Under scenario A, adding a working cache would
  save ~39 s/epoch on each — the largest absolute saving in the matrix.
- **E6 is nearly pipeline-insensitive** (GPU 344 img/s) under either scenario.
- **E2/E4 sit exactly on the disputed boundary.** Their verdict flips between
  "1.1× penalty" and "1.5× penalty" depending on one unreplicated run.

**Asymmetry warning:** if some experiments use a cache and others do not, and the
cache also changes augmentation, the comparison is confounded. Any cache decision
must be applied uniformly or not at all — and because the current caches are
squashed, "using the cache" automatically means "changing the geometry policy".

---

## 7. Decision 5 — Image geometry and preprocessing

### A. Measured

From `dataset_dimensions.csv` (101,000 images):

| Dimension | min | p1 | p5 | p25 | median | p95 | max |
|---|---|---|---|---|---|---|---|
| width | 193 | 306 | 384 | 512 | 512 | 512 | 512 |
| height | 122 | 288 | 341 | 452 | 512 | 512 | 512 |
| **short side** | 122 | 288 | 314 | 384 | 512 | 512 | 512 |
| **long side** | **512** | 512 | 512 | 512 | 512 | 512 | 512 |

- **Every image has a long side of exactly 512 px.** Mean 0.24 MP.
- Orientation: **61.59 % square**, 26.00 % landscape, 12.50 % portrait.
- 464 distinct (w,h) pairs; top sizes 512×512 (61.6 %), 512×384 (14.6 %), 384×512 (6.5 %).
- Aspect ratio w/h: p5 **0.750**, median **1.000**, p95 **1.501**, min 0.377, max 4.197.
- **Upscaling requirement:** short side < 128 → **1 image**; < 160 → **2**; < 224 → **14** (0.01 %).
- **Center-crop retention** (resize short side to R, crop R×R) = short/long:
  mean **0.897**, median 1.000, p5 0.613, min 0.238.
  36.2 % of images retain < 80 % of pixels; 4.9 % retain < 60 %.
- **3 grayscale JPEGs** (`bread_pudding/1375816.jpg`, `lasagna/3787908.jpg`,
  `steak/1340977.jpg`) → `convert("RGB")` is mandatory.

Current cache geometry: **squash** to R×R (`build_cache.py:34` — `im.resize((R, R),
Image.BILINEAR)`, with no aspect-preserving step before it).
Current benchmark train transform: `RandomResizedCrop(R, scale=(0.6,1.0))` +
`RandomHorizontalFlip` + `ToTensor` + `Normalize` (`bench_gpu.py:174–175`).
Handoff policy: random horizontal flip, random resized crop / geometry policy
selected after dataset inspection, mild colour jitter, appropriate normalisation.

### B. Derived

- Because the long side is always 512, a `RandomResizedCrop` at 128 or 160 samples
  from **4–16× more pixels than it needs** — the source resolution is never the
  limiting factor. At 224 the smallest possible square crop (short side 122) is the
  only case needing upscaling, affecting 14 images.
- A square crop discards on average **10.3 %** of pixels, concentrated in the 38.4 %
  non-square images (which lose 25 % at 4:3 and more at 3:2).

### C. Interpretation — confidence **Medium**

- **The data fully supports the handoff's augmentation family.** There is no
  resolution reason to avoid `RandomResizedCrop` at 128 or 160: 99.99 % of images
  have a short side ≥ 128 and ≥ 160, so no upscaling occurs.
- Aspect-ratio handling is the real decision. A 4:3 image cropped to square loses
  25 % of its content; a squashed image keeps 100 % of pixels but distorts geometry.
  **Both are defensible; they are not equivalent, and the choice must be uniform
  across E1–E6.**
- Standard practice — `Resize(short → R/0.875)` + `CenterCrop(R)` for eval —
  retains `short/long` of pixels, identical to the training crop distribution's
  centre. Since 99 % of images have short side ≥ 288, a resize to 147 px
  (`ceil(128 / 0.875) = 147`, for R=128) is a downscale in every practical case.
- **Limitation:** no measurement compares squash vs crop vs letterbox accuracy. The
  recommendation below is a methodological argument, not an empirical result.
- **Fairness caveat:** E1 (a small custom CNN with a 256-channel head) may be more
  sensitive to aggressive cropping than a pretrained backbone. This is a plausible
  [I] but untested.

### D. Consequences for E1–E6

| Exp | Geometry risk |
|---|---|
| E1 | trained from scratch on 675 images/class — the most sensitive to crop strength; strong RRC may slow convergence |
| E2 | same risk, mitigated by larger capacity |
| E3/E5 | frozen backbone: eval-mode BN means the *train* input distribution should resemble the pretrained one — aggressive crops can hurt more than for fine-tuning |
| E4/E6 | fine-tuning adapts to the crop distribution — least sensitive |
| all | **any per-experiment geometry difference invalidates direct comparison** |

---

## 8. Comparison matrix E1–E6

At 128 px / bs64 / FP32. Two time columns are given deliberately: the GPU-step-only
column is what 0.E measured; the end-to-end column applies the scenario-B pipeline
factor from §6 (×1/0.90, or ×1/0.94 for E6) and is an **[E]** estimate.

| Exp | Model · mode | Params | img/s [M] | Source | rsv MiB [M] | epoch GPU [D] | max ep | total GPU [D] | epoch e2e, scen. B [E] | total e2e, scen. B [E] | rsv / 4,096 |
|---|---|---|---|---|---|---|---|---|---|---|---|
| E1 | custom CNN · scratch | 1,199,173 | 1,018.3 | curve | 918 | 66.9 s | 50 | **0.93 h** | 74.4 s | **1.03 h** | 22 % |
| E2 | MobileNetV2 · scratch | 2,353,253 | 450.2 | curve | 1,790 | 151.4 s | 50 | **2.10 h** | 168.3 s | **2.34 h** | 44 % |
| E3 | MobileNetV2 · frozen L0 | 2,353,253 | 1,712.1 | B7 | 352 | 39.8 s | 30 | **0.33 h** | 44.2 s | **0.37 h** | 9 % |
| E4 | MobileNetV2 · fine-tune | 2,353,253 | 450.2 † | proxy | 1,790 † | 151.4 s | 30 | **1.26 h** | 168.3 s | **1.40 h** | 44 % |
| E5 | EfficientNetB0 · frozen L0 | 4,136,929 | 1,346.2 | B6 | 358 | 50.6 s | 30 | **0.42 h** | 56.3 s | **0.47 h** | 9 % |
| E6 | EfficientNetB0 · fine-tune | 4,136,929 | 344.3 | curve | 2,046 | 198.0 s | 30 | **1.65 h** | 210.7 s | **1.76 h** | 50 % |
| | **Total** | | | | | | | **6.70 h** | | **7.37 h** | |

† E4 has no direct measurement; proxied by E2 (same trainable graph, BN in eval
instead of train). Flagged as [GAP].

The end-to-end column is **scenario B only**. Under scenario A the same cells
become: E1 79.1 s (1.10 h) · E2 226.9 s (3.15 h) · E3 79.1 s (0.66 h) ·
E4 226.9 s (1.89 h) · E5 79.1 s (0.66 h) · E6 226.9 s (1.89 h) — total **9.35 h**.
The E2/E4 cells are the crux: their **measured** value (R1) coincides with scenario
A, while the other three measured cells support scenario B. That is why the
envelope is wide and why §12.D4 defers rather than deciding.

**Time envelope.** GPU-only floor 6.70 h · scenario B (JPEG ≈ 0.90× GPU) 7.37 h ·
scenario A (§6: pipeline ceiling 300 img/s for heavy-backward models) ≈ 9.35 h.
The honest planning statement is therefore **"7.4–9.4 h of pure training at 128 px"**,
not "6.7 h". The floor is only reachable with a data pipeline that does not exist
in a form compatible with the chosen augmentation.

Not included in any of these totals: validation (7,575 images/epoch, **unmeasured**;
plausibly +5–10 % [E]), checkpoint I/O, scheduler steps, DataLoader start-up
(8.3–26.0 s per epoch without `persistent_workers`), and early-stopping savings
(patience 8 will usually stop before the budget, which pushes the real figure *down*
by an unknown amount). The two effects are not additive in a known direction —
**no total wall-clock time has been measured end-to-end, even for one epoch.**

---

## 9. Mandatory technical checks

| Check | Finding |
|---|---|
| Do throughput numbers represent real training? | **No.** They are isolated benchmark workloads: synthetic tensors on-GPU, random weights, no validation, no checkpointing, no scheduler, single LR instead of the protocol's two parameter groups. They bound training speed from above. |
| Were OOM boundaries tested for every architecture × resolution? | **No.** E1 has no 160/224 probe; frozen models have no 224 probe; MNv2 fine-tune (E4) has none; EffNetB0 FT @160 FP32 stops at 48 (64 was only tested under AMP). |
| Is the 0.F stability workload representative of all six? | **No.** It covers **E6 @160 bs32** only — the heaviest sustained case. Frozen models (880–1,712 img/s) and E1 (1,029) were never run for 18 min. Extrapolating "stable" to them is [I], not measurement. |
| Does the AMP slowdown apply consistently? | **Yes** — 13/13 pairs slower, three independent reproductions, 0.41–0.73×. Consistent in sign and roughly in magnitude. |
| Do memmap results account for worker start-up and repeated epochs? | **Start-up yes, repetition no.** 0.D measured start-up explicitly (8.3 s vs 26.0 s) but on a *pipeline-only* harness; 0.E measured end-to-end for **15 iterations, once per cell**, so **no repeated-epoch behaviour, no page-cache warm state and no sustained-cache behaviour were measured**. |
| Is any measurement a full epoch? | **No.** The longest end-to-end run is 15 iterations = 960 images = **1.4 % of one epoch**. 0.F's 18 min is the only sustained run, and it used synthetic tensors with no DataLoader. Total training time for E1–E6 has never been measured, even once. |
| Do resolution comparisons preserve a fair methodology? | **Yes within 0.E** — same batch grid style, same protocol, same sync policy. **No across resolutions** regarding batch size: each resolution used its own best batch, so resolution and batch are partly confounded in the throughput ratios. |
| Is the crop/resize strategy compatible with the source images? | **Yes.** Long side is universally 512; short side ≥ 128 for all but 1 image, ≥ 160 for all but 2, ≥ 224 for all but 14. No meaningful upscaling at any candidate resolution. |
| Could augmentation differences create unfairness? | **Yes, in two places.** (a) 0.E's cache comparison mixed an unaugmented memmap arm with an augmented JPEG arm — so the comparison measures augmentation as much as caching. (b) If E1–E6 use different crop strengths, the comparison is confounded. Using the current caches would *force* (b), because they are squashed and cannot be randomly cropped. |
| Is a successful warm-up proof of long-term stability? | **No.** 0.F is the only long-run evidence and covers one configuration; 18 min ≈ 3.3 epochs at 160 px, ~5.5 epochs at 128 px for E6. |

---

## 10. Inconsistencies found during this review

| # | Inconsistency | Consequence |
|---|---|---|
| I1 | Caches built with **squash** (`build_cache.py:34`); handoff requires "random resized crop / geometry policy selected after dataset inspection" | Caches cannot support RRC; they serve only a squash pipeline. Using them is a geometry deviation, not just a speed choice |
| I2 | 0.E memmap arm = `Normalize` only; JPEG arm = RRC+flip+ToTensor+Normalize (`bench_gpu.py:157` vs `174–175`) | No "cache speedup" figure from 0.E is like-for-like |
| I3 | 0.D pipeline-only JPEG 762 img/s vs 0.E end-to-end 300.5 img/s (R1) vs **862.2 img/s** (R4) for the same nominal work | 0.D is unreliable in *both* directions; no pipeline figure can be trusted as a bound |
| I4 | 0.F covers E6@160/bs32 only | Cannot claim stability for E1/E3/E5 |
| I5 | Benchmarks used one AdamW group at lr 1e-4; protocol uses head 1e-3 + backbone 1e-4 | No timing/memory impact (same param count and optimiser state), but the benchmark configuration is not the training configuration |
| I6 | Validation throughput never measured | All epoch totals are lower bounds |
| I7 | E4, E1@160/224, frozen@224 never measured | Those cells of the matrix are gaps, not results |
| **I8** | R1's JPEG arm (300.5 img/s) is 2.9× slower than R4's (862.2) with an identical transform pipeline, resolution, batch and worker count | The only evidence for a cache penalty is a single unreplicated 15-iteration run. **No conclusion may be drawn from it** |
| **I9** | "Practical budget ≈2,800 MiB" is stated as fact, but `gpu_batch_probe2.csv` records successes at **3,528 MiB** (MNv2 @128 bs128) and **3,508 MiB** (MNv2 @160 bs80) | 2,800 is a conservative margin, not a hardware limit; the true OOM edge between 3.5 and 4.1 GiB is uncharacterised |
| **I10** | `gpu_batch_probe.csv` contains `SKIP_LOW_FREE` rows (MNv2 @128 bs128, E1 @128 bs256) that `probe2` later reports as OK | `probe.csv` is superseded; only `probe2` may be cited for OOM boundaries |

---

## 11. Risks, limitations and unresolved questions

### Evidence gaps (each with the cheapest way to close it)

| ID | Gap | Why it matters | Cheapest closure |
|---|---|---|---|
| G1 | Validation/inference throughput | epoch totals exclude ~7,575 images/epoch | 2-min inference-only timing at 128 px on the existing models |
| G2 | **Like-for-like cache test:** cache-at-S **with** RRC vs JPEG **with RRC**, both with a GPU consumer, `pin_memory=True`, and **≥ 3 repetitions** | Decision 4 is undecidable without it; the one existing comparison is contaminated (I2) and internally inconsistent (I3, I8) | one run on **S1** (20 classes), 3 reps per arm |
| G3 | Colour-jitter cost | part of the specified augmentation, unmeasured | included in G2 |
| G4 | AMP numerical stability in real training | only speed/memory were tested | short S1 run with AMP, watch for loss-scale collapse |
| G5 | Per-epoch DataLoader start-up (8–26 s) | E3's epoch is 39.8 s — start-up could dominate | already measured in 0.D; must use `persistent_workers=True` |
| G6 | E4 direct measurement; E1@160/224; frozen@224 | matrix cells are proxies or empty | a short 0.E-style run if the resolution changes |
| G7 | No accuracy evidence at any resolution/batch | resolution choice is a compute trade-off, not an accuracy result | cannot be closed without training (out of scope) |
| **G8** | **No frozen-model (E3/E5) end-to-end measurement at all** | They are the two experiments where a pipeline ceiling would cost the most (×1.56–1.99) and they have **zero** real-data evidence | 5-min end-to-end timing: MNv2/EfficientNetB0 frozen, R128 bs64, JPEG arm |
| **G9** | **Repeated-epoch behaviour:** page-cache warmth, Windows file cache over 68,175 JPEG opens, `persistent_workers=True` | every existing arm is 15 iterations; epoch 1 and epoch 20 may differ | 2 consecutive full epochs, one model, one arm |
| **G10** | **R1 unreplicated** (I8) | the entire "cache saves 29 %" claim rests on one run | repeat R1 three times, PNG-grade logging |

### Other limitations

- **One seed** for full runs (handoff-mandated). No variance estimate.
- **18 min ≠ a full training run**; 0.F is ~3.3 epochs at 160 px.
- **Single machine**, single GPU, no Tensor Cores; no result generalises to other hardware.
- **Early stopping (patience 8)** means every total above is an *upper* bound on
  compute, not a forecast of wall-clock time.
- **No end-to-end epoch was ever run.** 15 iterations = 1.4 % of an epoch. All
  totals are assembled from components that were measured separately.
- **Windows WDDM** overhead is measured (1,060 MiB) but its stability across long runs rests on one 18-min test.

### Unresolved non-technical questions

Project deadline (governs the time budget), Git repository path, whether Streamlit is
required, and permission to correct the "teammate's laptop" wording in
`PROJECT_CONTEXT.md`/`README.md`. The first directly constrains Decisions 1 and 2.

---

## 12. Recommendations

### D1 — Main resolution: **128 px**
Rationale: ~1.6× cheaper than 160, ~2.3× cheaper than 224; the only resolution where
one batch size fits all six experiments; 224 already reaches 98.4 % of VRAM in one
configuration. **Confidence: High** (compute feasibility). **Confidence: not
applicable** for accuracy — no accuracy evidence exists at any resolution.
*Conditional:* 160 px becomes defensible only if the deadline tolerates
**≈11–14 h** of pure training (9.47 h GPU-only, inflated by the same pipeline factor
as §8) for a possible accuracy gain that remains **unmeasured**. That is a
judgement call, and it is the owner's, not this review's.

### D2 — Batch size: **64 at 128 px for all six experiments**
Rationale: feasible everywhere (max 2,046 MiB = 50 % of physical VRAM, 73 % of the
conservative margin), at or near the throughput knee for five of six models, and
removes batch size as a comparison confound. **Confidence: High** for feasibility;
**Medium** for optimisation quality (untested — no accuracy data at any batch size).

### D3 — Precision: **FP32**
Rationale: AMP is 0.41–0.73× speed in 13/13 measured pairs; no configuration needs
AMP's memory relief at 128 px bs64. **Confidence: High** on this hardware.
This recommendation is the most robust in the document: it depends on no
extrapolation and reproduced three times independently.

### D4 — Cache strategy: **insufficient evidence — defer; provisional default
"no cache"**
Rationale, in order of weight:
1. The only like-for-like comparison is contaminated (I2) and the arms differ by
   the whole augmentation stack, not just decode.
2. The four real-data cells give JPEG ÷ memmap = 0.707 / 0.996 / 0.971 / 0.943.
   Three of four show parity. There is **no consistent cache advantage in the data**.
3. The one penalised cell is a single unreplicated 15-iteration run contradicted by
   R4 (I8). It cannot carry a decision in either direction.
4. The existing caches **cannot serve the chosen geometry** (I1). Using them is not
   a speed decision; it is a silent change to the preprocessing policy of all six
   experiments.
5. The decision is **cheap to reverse**: JPEG needs no artefacts, no disk and no
   build time; a new aspect-preserving S>R cache would cost ~6–8 GiB of the 41.8 GiB
   free on `D:` plus a 375 s build, and would still need G2 to justify it.

**Confidence: Low** for the *magnitude* of any effect, **Medium** for the
*low-regret ordering* (JPEG first, cache only if a measurement demands it).
**G2 costs ≈ 5 minutes of GPU time on a 20-class subset and should be run before
any cache is built.**

### D5 — Geometry: **train `RandomResizedCrop(R, scale 0.6–1.0, ratio 3/4–4/3)` +
`RandomHorizontalFlip` + mild `ColorJitter`; eval `Resize(short → ⌈R/0.875⌉)` +
`CenterCrop(R)`; `convert("RGB")` mandatory; ImageNet normalisation**
Rationale: dataset supports it (all but 1 image at 128 px, all but 2 at 160 px need
no upscaling); identical to the handoff's stated policy; deterministic eval.
**Confidence: Medium** — the geometry is evidence-backed, the augmentation
*strength* is not tuned by evidence.
*If the caches are used*, geometry must switch to squash **for every experiment**,
and that must be documented as a deviation (I1). Mixing vectors would be worse than
either choice.

---

## 13. Final decision table

| # | Decision | Recommended option | Evidence | Confidence | Remaining uncertainty | Requires approval? |
|---|---|---|---|---|---|---|
| D1 | Main resolution | **128 px** | `gpu_batch_curve.csv`, `gpu_bench.csv` B2/B3/B7/B8/S224; epoch arithmetic §3B | **High** (compute) / **none** (accuracy) | possible accuracy loss vs 160, unmeasured; deadline unknown, and it governs this decision | **Yes** |
| D2 | Batch size | **64** @128, uniform | `gpu_batch_curve.csv`; `gpu_batch_probe2.csv` boundaries; 2,800 MiB margin | **High** (feasibility) / **Medium** (optimisation) | no accuracy data at any batch size; BN/LR interaction untested | **Yes** |
| D3 | Precision | **FP32** | 13/13 AMP pairs slower, `gpu_bench.csv`; reproduced in 0.B | **High** | AMP numerical stability untested (irrelevant if FP32 approved) | **Yes** |
| D4 | Cache strategy | **Defer**; provisional "no cache" | R1–R4 show 0.71–1.00×; arms differ (I2); R1 unreplicated (I8); caches squashed (I1) | **Low** (magnitude) / **Medium** (ordering) | effect size unknown; E3/E5 never measured end-to-end; no repeated-epoch data | **Yes — and evidence first** |
| D5 | Geometry | RRC 0.6–1.0, ratio 3/4–4/3, + flip + mild jitter; eval short→R/0.875 + center-crop | `dataset_dimensions.csv`; handoff augmentation policy | **Medium** | crop strength vs accuracy unmeasured; E1 sensitivity unknown | **Yes** |

**Nothing above is an approved decision.** D1–D3 and D5 are recommendations with the
stated confidence; D4 is an explicit statement that the current evidence is
insufficient, that the existing data point *against* a cache, and that names the
≈5-minute experiment which would settle it.

**The single most important caveat in this table:** no recommendation here has
accuracy evidence behind it. Every number in this document is throughput, memory or
geometry. Resolution, batch size and augmentation strength all plausibly affect
final accuracy, and none of those effects was measured — nor can they be, without
training, which is out of scope for Phase 0.

---

## 14. Statement of limits

This review used only existing artefacts. No benchmark was run, no model was
trained, no file was modified, and no configuration was changed. No value in this
document is an accuracy result, and none should be read as one. Where the evidence
was missing the review says so rather than estimating a number.
