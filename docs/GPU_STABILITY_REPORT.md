# GPU_STABILITY_REPORT.md

**Phase 0 · Task 0.F — sustained GPU stability under AC power**

Project: Food-101 Image Classification (PyTorch)
Machine: ASUS ROG Strix G531GT · GTX 1650 Mobile **4,096 MiB** · CC 7.5 · driver **512.78**
Executed: 2026-11-17 · Backend: `torch 2.7.1+cu118` · `torchvision 0.22.1+cu118` · cuDNN **90100** · Python 3.12.0
Power source: **AC mains** (`PowerOnline = True`, verified at launch)

**Status: measurement complete. No throttling conclusion is drawn below without
correlated evidence. No configuration decision is taken in this document.**

Raw data:
[`sustain_attempt2_ac_windows.csv`](sustain_attempt2_ac_windows.csv) (36 rows) ·
[`sustain_attempt2_ac_samples.csv`](sustain_attempt2_ac_samples.csv) (1,137 rows) ·
[`sustain_attempt2_ac_gpu_mem.csv`](sustain_attempt2_ac_gpu_mem.csv) (1,719 rows) ·
aborted attempt 1: [`sustain_attempt1_summary.txt`](sustain_attempt1_summary.txt)

> Read this document with three labels in mind:
> **[M]** = measured · **[D]** = derived arithmetic from measurements · **[I]** = interpretation.
> No [I] statement is presented as a measurement.

---

## 1. Execution sequence (recorded as it happened)

| # | Event | Outcome |
|---|---|---|
| 1 | Tasks 0.A–0.D | completed and approved earlier |
| 2 | **Task 0.E** — B1–B8 matrix, batch probes, batch curves, pin/non_blocking | **completed** → `GPU_PERFORMANCE_REPORT.md` |
| 3 | Owner review of 0.E | **accepted** as a successful Phase 0 task; provisional decisions issued; 0.F authorised |
| 4 | Task 0.F attempt 1 | **aborted at pre-flight** — laptop on battery (`PowerOnline=False`), GPU capped at 30.8 W / 55 °C. No thermal result claimed. |
| 5 | Owner connected AC and re-authorised | Task 0.F attempt 2 — **this document** |

Task 0.E was complete and approved **before** 0.F began. The only interruption was
step 4, which was stopped by a pre-flight guard rather than allowed to produce
invalid data. Attempt 1's raw CSVs were overwritten by later runs sharing the same
filenames; the surviving console figures are preserved, clearly labelled as a
reconstruction, in `sustain_attempt1_summary.txt`.

---

## 2. Objective

Determine whether the approved training configuration can run **sustained** for a
realistic epoch length without thermal throttling, power throttling, OOM, memory
leak or throughput collapse — and quantify the cost if any of those occur.

This is a hardware-behaviour measurement. It says nothing about model quality.

---

## 3. Configuration — exactly the approved one

| Item | Value |
|---|---|
| Model | EfficientNetB0, **fine-tune** (all parameters trainable) |
| Head | Dropout(0.2) → Linear(1280→101) |
| Parameters | **4,136,929 total / 4,136,929 trainable** [M] — matches CP4 exactly |
| Input | **160 × 160**, batch **32** |
| Precision | **FP32** (no autocast, no GradScaler) |
| Optimizer | AdamW(**lr 1e-4**, weight_decay 1e-4) |
| Loss | `CrossEntropyLoss` on logits |
| BN policy | running stats frozen (`.eval()` re-applied after `model.train()`) |
| Stochastic depth | p = 0.0 |
| `cudnn.benchmark` | False (library default; unchanged from 0.E) |

This is the 0.E "B5" shape, so the 0.E throughput figure is a direct reference.

---

## 4. Methodology

| Item | Value |
|---|---|
| Warm-up | **60 iterations**, excluded from both timing and window statistics |
| Measurement | **1,080 s nominal → 1,089 s actual**, divided into **36 windows of 30 s** |
| Cooldown | **60 s** idle sampling after the loop |
| Telemetry | NVML every ~1 s (throttle bits, P-state, temp, clocks, power, util, memory) |
| Windows counters | WDDM `GPU Process Memory` every 2 s (dedicated / shared / committed) |
| Synchronisation | `torch.cuda.synchronize()` every 20 iterations and at every window boundary |
| Memory reset | `empty_cache()` + `reset_peak_memory_stats()` before warm-up |
| Workload data | **synthetic tensors resident on the GPU** |

**Why synthetic tensors.** They hold the GPU at a constant ~100 % duty cycle, which
is the worst case for thermals and power. The real-data path at the same shape
reached 94.2 % of this throughput in 0.E and idles the GPU between batches, so it
is strictly gentler. Synthetic therefore **bounds** the problem rather than
understating it. The cost of this choice is stated in §13.

**Why sync every 20 iterations.** Without a periodic sync the CPU would queue
hundreds of launches ahead of the GPU and window timings would stop being
meaningful. Sync every 20 iterations bounds that queue while adding one sync per
~3 s.

---

## 5. Data completeness — missing samples and gaps

Reported explicitly, as requested.

| Stream | Count | Expected | Verdict |
|---|---|---|---|
| NVML samples | **1,137** over 1,152.1 s | ~1/s | **0.99/s; zero gaps > 1.5 s** |
| — measure phase | 1,079 over 1,089 s | 1,089 | 0.99/s — shortfall is cadence, not loss |
| — cooldown phase | 58 over 60 s | 60 | 0.99/s — same cause |
| Measurement windows | **36** | 36 | spacing 30.18–30.33 s |
| WDDM counter samples | 573 timestamps / 1,719 rows | ~2 s | median 2.01 s, max 2.03 s, **0 gaps > 4 s** |

**No telemetry gap exceeded 1.5 s anywhere in the 19.2-minute run.** The ~0.9 %
shortfall against a 1 Hz nominal rate is the sampling loop's own cost
(`sleep(1.0)` plus the NVML calls), not dropped data — confirmed by the absence of
any inter-sample gap above 1.5 s.

Window spacing is 30.18–30.33 s rather than exactly 30.00 s because per-window
process/RAM probing (~0.2–0.35 s) runs between windows. This is recorded, not
corrected: throughput is computed from each window's own measured duration, so the
overhead does not bias the result.

Iterations per window: **min 193, max 200, mean 196.2**. A stall would show as a
collapsed count; none occurred.

### Flag statistics use 1,079 samples, not 1,137 — why

The run collected **1,137** NVML samples in total: **1,079 in the measure phase**
and **58 in the cooldown phase**. Every flag, P-state and temperature statistic in
§8–§10 is computed over the **1,079 measure-phase samples only**.

The 58 excluded samples are the **cooldown** samples, taken during the 60 s idle
period after the sustained loop ended. They are excluded because they describe a
different physical state: 4.7 W mean power, 0.5 % utilisation, idle clocks, and
`GpuIdle` on **58 / 58** samples. Folding idle samples into "share of samples
power-capped" would understate the loaded-phase percentages.

**Exclusion affects no conclusion.** All sustained-load claims derive from
measure-phase samples; the cooldown is analysed separately in §14; and no
measure-phase sample was dropped (0 gaps > 1.5 s). Percentages are **share of
samples**, not share of seconds — with a 0.99 Hz cadence over 1,089 s the two
differ by under 1 %.

---

## 6. Throughput stability

| Segment | n | mean img/s | min | max | sd |
|---|---|---|---|---|---|
| First 3 windows (0–90 s) | 3 | **211.45** | 211.08 | 211.73 | 0.27 |
| Windows 3–8 (90–270 s) | 6 | 209.60 | 208.79 | 210.47 | 0.56 |
| Last 3 windows (999–1,089 s) | 3 | **204.51** | 204.27 | 204.67 | 0.17 |
| Whole run | 36 | 207.52 | 204.27 | 211.73 | — |

- **late / early = 0.9672 → −3.28 %** [D]
- late / steady = 0.9757 → −2.43 % [D]
- linear drift = **−0.363 img/s per minute** [D]
- spread across the whole run = 3.6 % of the mean [D]

**Steady state is reached early and held.** From window 20 (t ≈ 605 s) to the end:
mean **205.84 img/s**, sd **0.93**, range 204.27–207.10 — a **±0.7 %** band over
the final 8 minutes [D]. The curve is a slow monotone decline that flattens, with
no step change, no oscillation and no recovery spikes.

Cross-check against 0.E [M]: window 0 measured **211.73 img/s** against 0.E B5's
**210.7 img/s** — a **+0.5 %** difference for the same nominal configuration. The
two runs are consistent, which supports the AC state being comparable to 0.E.

### Epoch-time arithmetic — which throughput applies

The figure depends on which throughput is used, so both are stated explicitly
instead of a single number:

| Throughput used | Value | 68,175 ÷ value | Note |
|---|---|---|---|
| First 3 windows | 211.45 img/s | 322.4 s | ramp phase, not representative |
| **Whole-run mean** | **207.52 img/s** | **328.5 s** | matches the earlier draft |
| **Steady-state mean (t ≥ 605 s)** | **205.84 img/s** | **331.2 s** | **correct planning basis** |
| Last 3 windows | 204.51 img/s | 333.4 s | worst observed |

For planning, the defensible figure is the **steady state**: **331.2 s ≈ 5.5 min**
of pure GPU time per 68,175-image pass [D]. The whole-run mean yields 328.5 s; the
two differ by 0.8 %, but the whole-run mean includes the cooler, faster ramp-up
windows and therefore slightly *understates* what a real epoch costs.

For transparency: an earlier draft of this section quoted 328.5 s while the
surrounding text discussed the 205.84 img/s steady state — a mismatch of exactly
this 2.7 s. It is corrected here.

0.E predicted 328.4 s for this shape from whole-run synthetic throughput, so
against the steady-state figure it is 0.8 % optimistic. The 18-minute run spans
**3.29 epochs** at the steady-state rate (3.31 at the whole-run mean). Either way an
epoch is far shorter than the sustained test, so thermal steady state is reached
*within* a single epoch's nominal duration.

---

## 7. Time series — all 36 windows

| w | t (s) | iters | img/s | ms/it | °C | °C max | W | W max | util % | gfx MHz | P | loss |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| 0 | 0 | 200 | 211.73 | 151.14 | 63.9 | 68 | 46.4 | 51.0 | 90 | 1646 | 0 | 3.1837 |
| 1 | 30 | 200 | 211.53 | 151.28 | 69.1 | 70 | 49.7 | 51.1 | 100 | 1672 | 0 | 3.1865 |
| 2 | 60 | 200 | 211.08 | 151.60 | 71.5 | 73 | 49.7 | 50.9 | 100 | 1660 | 0 | 3.1964 |
| 3 | 91 | 199 | 210.47 | 152.04 | 73.3 | 74 | 49.9 | 50.9 | 100 | 1649 | 0 | 3.1749 |
| 4 | 121 | 198 | 209.98 | 152.40 | 75.7 | 76 | 49.7 | 51.2 | 100 | 1635 | 0 | 3.1961 |
| 5 | 151 | 198 | 209.75 | 152.57 | 76.1 | 77 | 49.7 | 51.0 | 100 | 1628 | 0 | 3.2167 |
| 6 | 181 | 198 | 209.60 | 152.67 | 77.1 | 78 | 49.8 | 50.9 | 100 | 1625 | 0 | 3.1979 |
| 7 | 212 | 198 | 209.03 | 153.09 | 78.8 | 80 | 49.7 | 51.1 | 100 | 1613 | 0 | 3.1982 |
| 8 | 242 | 197 | 208.79 | 153.26 | 79.8 | 80 | 49.7 | 50.8 | 100 | 1608 | 0 | 3.2037 |
| 9 | 272 | 197 | 208.57 | 153.42 | 80.2 | 81 | 49.8 | 51.0 | 100 | 1604 | 0 | 3.1864 |
| 10 | 302 | 197 | 208.45 | 153.51 | 80.8 | 81 | 49.7 | 51.0 | 100 | 1601 | 0 | 3.2062 |
| 11 | 333 | 197 | 208.27 | 153.64 | 81.2 | 82 | 49.8 | 51.1 | 100 | 1596 | 0 | 3.1930 |
| 12 | 363 | 197 | 208.16 | 153.73 | 81.6 | 82 | 49.8 | 51.1 | 100 | 1593 | 0 | 3.1771 |
| 13 | 393 | 197 | 207.91 | 153.91 | 82.0 | 82 | 49.8 | 51.0 | 100 | 1589 | 0 | 3.1966 |
| 14 | 424 | 197 | 207.81 | 153.99 | 82.4 | 83 | 49.8 | 51.0 | 100 | 1586 | 0 | 2.8902 |
| 15 | 454 | 196 | 207.65 | 154.10 | 82.9 | 83 | 49.7 | 50.9 | 100 | 1583 | 0 | 1.3740 |
| 16 | 484 | 196 | 207.52 | 154.21 | 83.3 | 84 | 49.8 | 51.0 | 100 | 1581 | 0 | 0.3804 |
| 17 | 514 | 196 | 207.14 | 154.49 | 84.1 | 85 | 49.8 | 51.1 | 100 | 1575 | 0 | 0.1329 |
| 18 | 545 | 196 | 207.04 | 154.56 | 84.9 | 85 | 49.8 | 50.9 | 100 | 1571 | 0 | 0.0435 |
| 19 | 575 | 196 | 206.89 | 154.67 | 85.4 | 86 | 49.7 | 51.0 | 100 | 1569 | 0 | 0.0037 |
| 20 | 605 | 195 | 206.66 | 154.85 | 85.4 | 86 | 49.8 | 51.0 | 100 | 1565 | 0 | 0.0034 |
| 21 | 635 | 195 | 206.79 | 154.75 | 85.1 | 86 | 49.7 | 50.8 | 100 | 1565 | 0 | 0.0026 |
| 22 | 666 | 196 | 207.10 | 154.52 | 84.4 | 85 | 49.7 | 50.9 | 100 | 1572 | 0 | 0.0013 |
| 23 | 696 | 196 | 206.94 | 154.63 | 85.0 | 86 | 49.7 | 50.9 | 100 | 1568 | 0 | 0.0005 |
| 24 | 726 | 195 | 206.74 | 154.79 | 85.6 | 86 | 49.7 | 50.9 | 100 | 1564 | 0 | 0.0052 |
| 25 | 756 | 196 | 206.90 | 154.66 | 85.6 | 86 | 49.8 | 51.1 | 100 | 1567 | 0 | 0.0008 |
| 26 | 787 | 195 | 205.80 | 155.49 | 86.0 | 86 | 49.4 | 51.3 | 100 | 1549 | 0 | 0.0046 |
| 27 | 817 | 195 | 206.08 | 155.28 | 86.0 | 86 | 49.0 | 50.6 | 100 | 1553 | 0 | 0.0443 |
| 28 | 847 | 195 | 206.21 | 155.18 | 86.0 | 86 | 49.4 | 51.0 | 100 | 1554 | 0 | 0.0003 |
| 29 | 878 | 194 | 205.59 | 155.65 | 86.1 | 87 | 49.0 | 50.9 | 100 | 1545 | 0 | 0.0007 |
| 30 | 908 | 194 | 205.30 | 155.87 | 86.1 | 87 | 48.6 | 50.8 | 100 | 1537 | 0 | 0.0036 |
| 31 | 938 | 194 | 204.84 | 156.22 | 86.0 | 86 | 48.0 | 51.0 | 100 | 1528 | 0 | 0.0001 |
| 32 | 968 | 194 | 205.00 | 156.10 | 86.0 | 87 | 48.7 | 50.4 | 100 | 1530 | 0 | 0.0002 |
| 33 | 999 | 193 | 204.60 | 156.40 | 86.0 | 87 | 48.4 | 49.5 | 100 | 1526 | 0 | 0.0001 |
| 34 | 1,029 | 193 | 204.27 | 156.66 | 86.1 | 87 | 47.7 | 51.0 | 100 | 1517 | 0 | 0.0114 |
| 35 | 1,059 | 194 | 204.67 | 156.35 | 86.0 | 86 | 48.3 | 51.1 | 100 | 1523 | 0 | 0.0003 |

**About the `loss` column.** The workload is a *single fixed synthetic batch*
(same tensors every iteration). AdamW with lr 1e-4 then simply memorises that one
batch, so loss falls to ~0.0001 by window 19. This is the mathematically expected
behaviour of gradient descent on a constant target and is **not** a model-quality
signal, not a training result, and carries no information about Food-101
accuracy. It is reported only because it is part of the raw record and confirms
the optimiser was genuinely stepping. It must not be interpreted further.

---

## 8. Thermal behaviour

| Threshold (NVML, this device) | Value | Relevance |
|---|---|---|
| `GPU_MAX` | **87 °C** | design maximum operating temperature |
| `SLOWDOWN` | **94 °C** | hardware slowdown assertion |
| `SHUTDOWN` | **99 °C** | protective shutdown |

Trajectory [M]:

| Milestone | Time |
|---|---|
| 65 °C | 14 s |
| 70 °C | 48 s |
| 75 °C | 123 s |
| 80 °C | 239 s |
| 85 °C | 537 s |
| 87 °C | **884 s** |
| 94 °C | **never** |

- Measure-phase temperature: min 54 °C, mean **81.8 °C**, max **87 °C**, sd 5.44
- Samples at or above 87 °C: **9 of 1,079** (0.8 %)
- Samples at or above 94 °C: **0 of 1,079**

**The GPU is thermally stable.** It climbs for ~14 minutes and then sits flat at
**86–87 °C** — precisely its `GPU_MAX` design ceiling — for the remaining ~5
minutes without overshoot, oscillation or runaway. It never approaches the 94 °C
hardware slowdown threshold or the 99 °C shutdown threshold.

---

## 9. Throttle flags — `SwPowerCap` and `SwThermalSlowdown` kept separate

Counted independently over the 1,079 measure-phase samples [M]:

| Flag | Samples | Share | Meaning |
|---|---|---|---|
| `SwPowerCap` | **875** | **81.1 %** | operating at the power budget |
| `SwThermalSlowdown` | **232** | **21.5 %** | software thermal governor reducing clocks |
| `GpuIdle` | 3 | 0.3 % | start-up transient |
| `HwThermalSlowdown` | **0** | 0 % | hardware thermal protection |
| `HwSlowdown` | 0 | 0 % | hardware slowdown |
| `HwPowerBrakeSlowdown` | 0 | 0 % | power-brake protection |
| `ApplicationsClocksSetting` | 0 | 0 % | app clock limit |
| `SyncBoost` | 0 | 0 % | — |
| `DisplayClockSetting` | 0 | 0 % | — |

P-state: **P0 in 1,077 / 1,079 samples** (P3 twice). The card stayed in its
maximum-performance state throughout.

### `SwPowerCap` — 81 %, and it is *not* thermal

- First asserted at **t = 0 s**, last at **t = 1,081 s**.
- Asserted at temperatures as low as **61 °C**; **46 samples** were both
  power-capped **and below 70 °C**.
- 204 samples had no power cap at all.

This is the behaviour of a ~50 W mobile part running a workload that saturates it:
the power ceiling binds from the first second, long before the GPU is hot. It is a
**power-budget condition, not a thermal event.**

### `SwThermalSlowdown` — 21.5 %, late, and temperature-coincident

- First asserted at **t = 798 s**, last at **t = 1,092 s** — the final ~27 % of the run.
- At first assertion: **86 °C**, clock 1,530 MHz, power 49.0 W.
- Temperature while flagged: **85–87 °C** (min/max), never above 87 °C.
- Intermittent, not continuous: it toggles (28 gaps > 1.5 s) as the governor
  trims clocks to hold the ceiling.

### The control case that separates the two mechanisms

Attempt 1, on battery, recorded `SwPowerCap|SwThermalSlowdown` on **63 of 64**
samples at **55 °C** and a 30.8 W ceiling. That is direct evidence from this same
machine that **`SwThermalSlowdown` can be raised by power management at a
temperature 32 °C below any thermal limit.** The flag therefore cannot be read as
a thermometer, and in this AC run it only appears once the GPU actually reaches
its 87 °C ceiling.

---

## 10. Correlation — before any throttling conclusion

Window-level Pearson coefficients (n = 36) [D]:

| Pair | r | Reading |
|---|---|---|
| clock ↔ throughput | **+0.994** | throughput tracks clock almost exactly |
| temperature ↔ throughput | **−0.923** | throughput falls as the GPU heats |
| temperature ↔ clock | **−0.908** | clock falls as the GPU heats |
| power ↔ throughput | +0.276 | weak |
| power ↔ clock | +0.331 | weak |
| temperature ↔ power | **+0.085** | essentially none |

Per-sample regression: **−6.21 MHz per °C** [D].

Throughput by flag presence [D]:

| Flag | Windows with flag | Mean img/s with | Mean img/s without |
|---|---|---|---|
| `SwPowerCap` | 36 / 36 | 207.52 | never absent |
| `SwThermalSlowdown` | 10 / 36 | 205.24 | 208.40 |

### What the correlations actually support

- Throughput is almost perfectly explained by clock (r = 0.994): the slowdown is a
  **clock** phenomenon, not a data-pipeline or memory phenomenon, and not a stall.
- Temperature explains most of the clock decline (r = −0.908).
- **Power does not explain it** (r = +0.085 with temperature; +0.276 with
  throughput). Board power stayed in a narrow 47.7–49.8 W band of window means the
  entire run.

The three series together give a coherent, mutually-consistent picture:
temperature rises → clock is reduced → throughput falls proportionally.

### Magnitude check — clock fell more than throughput

| | Window 0 | Window 35 | Change |
|---|---|---|---|
| Clock (window mean) | 1,646 MHz | 1,523 MHz | **−7.47 %** |
| Throughput | 211.73 img/s | 204.67 img/s | **−3.28 %** |

Elasticity ≈ **0.44** [D]: roughly half of a clock change reaches throughput. That
is consistent with the workload being only partly compute-bound — memory clock was
constant at 3,993 MHz all run, so the memory side supplies a fixed floor. This is
an interpretation of the ratio, and it is consistent with the near-perfect
clock/throughput correlation having a non-zero intercept.

---

## 11. Conclusion on throttling — evidence first

**Measured facts**

1. Temperature rose from 64 °C to a hard plateau of **86–87 °C**, its `GPU_MAX`.
2. Clock fell **7.47 %**; throughput fell **3.28 %**; both monotone, both
   correlated with temperature at |r| > 0.90.
3. Board power stayed essentially flat (mean 49.4 W; window means 47.7–49.8 W)
   and shows **no relationship with temperature** (r = +0.085).
4. `SwPowerCap` was present for 81 % of the run **including at 61 °C**.
5. `SwThermalSlowdown` appeared only in the last 27 % of the run, only at
   85–87 °C.
6. **No `HwThermalSlowdown`, no `HwSlowdown`, no `HwPowerBrakeSlowdown` ever
   asserted.**
7. Utilisation was ~100 % throughout; P0 throughout; zero OOM; zero errors.

**Interpretation [I] — not proven causality**

The statements below are an interpretation of co-occurring measurements, not a
demonstrated causal mechanism. Nothing in this run isolates temperature as the
*sole* independent variable; temperature, clock and elapsed time move together and
cannot be fully separated with the data collected.

- **Yes, a mild temperature-driven clock reduction occurred** — but it is
  corroborated by three independent signals (clock decline, `SwThermalSlowdown`
  assertion, temperature plateau at `GPU_MAX`), not by clock reduction alone.
- **The primary binding constraint is the ~50 W power budget**, which caps the
  part from the first second of the run. The thermal governor then trims clocks
  as the GPU seats itself against its 87 °C design ceiling.
- **This is not a "hard" throttle.** The hardware protection threshold (94 °C)
  was never reached and no hardware throttle flag ever asserted. The GPU settled
  at its designed operating temperature and stayed there.
- **The cost is small and it stabilises**: −3.3 % early-to-late, −0.4 img/s per
  minute, and a ±0.7 % band across the final 8 minutes.

**Explicitly not claimed:** that clock reduction alone proves thermal throttling —
it does not, and §9's control case shows why. Nor does the correlation establish
causality: it establishes consistent co-movement, which is weaker.

---

## 12. The three memory figures — and why they are not additive

You asked for this distinction explicitly. All values below are constant across
all 36 windows (sd = 0 on every WDDM figure) [M]:

| Quantity | Value | What it actually is |
|---|---|---|
| **PyTorch reserved** (`max_memory_reserved`) | **1,650 MiB** | VRAM the *caching allocator* has reserved from the driver for this process |
| PyTorch peak allocated (`max_memory_allocated`) | 1,505 MiB | tensors actually live at peak (params, grads, AdamW states, activations) |
| **WDDM dedicated** (this process) | **2,710 MiB** | VRAM the Windows driver attributes to our PID on the discrete adapter |
| **WDDM shared** (this process) | **58 MiB** | system-RAM-backed segment attributed to our PID |
| WDDM total committed (this process) | 2,768 MiB | `dedicated + shared` |
| **NVML / device-wide used** | **2,844 MiB** | entire card, all processes |

### The reconciliation [D]

```
torch reserved                     1,650 MiB
  + driver/CUDA context, cuBLAS/cuDNN handles, allocator slack
  = our process WDDM dedicated     2,710 MiB      → overhead = 1,060 MiB
  + desktop compositor (other PIDs)   134 MiB
  = device-wide NVML used          2,844 MiB      → 134 MiB gap, exactly the idle reading
```

Two independent checks confirm this:

1. **Idle cross-check.** Before the run, `nvidia-smi` reported **134 MiB** used
   with zero compute applications — the desktop compositor. `2,710 + 134 = 2,844`
   matches the measured device-wide figure exactly.
2. **0.E cross-check.** Task 0.E found "driver memory − torch reserved" in the
   range **1,194–1,259 MiB**. Here `2,844 − 1,650 = 1,194 MiB` — the low end of
   that range, reproduced to the megabyte. The 1,060 MiB figure above is the same
   quantity excluding the other process's 134 MiB.

**They are not additive.** The containment is:

> `torch reserved` ⊂ `WDDM dedicated (our PID)` ⊂ `NVML device-wide used`

Adding `reserved + dedicated` would double-count 1,650 MiB. **`WDDM shared` is a
different pool entirely** — it is backed by system RAM, not the 4,096 MiB of VRAM,
so it is not part of the dedicated figure either. `Total Committed` is correctly
`dedicated + shared` (2,710 + 58 = 2,768), which is the only sum in this table that
is legitimate.

### Is the 58 MiB shared reading evidence of VRAM spill?

**No pre-run baseline was captured for the run's own PID**, so these counters alone
cannot prove or disprove spill during the run. The correct statement is therefore
the weaker one:

> **No significant increase in shared memory was observed during this run.**

Shared usage was **58 MiB in all 36 windows** (sd = 0.0) — flat, not growing.

A post-hoc probe (separate process, run *after* the measurement and not part of it)
quantifies what that 58 MiB represents [M]:

| State | torch reserved | WDDM shared | WDDM dedicated |
|---|---|---|---|
| No CUDA context | — | no counter instance | — |
| CUDA context only | 2 MiB | **55.6 MiB** | 588.2 MiB |
| Context + 1,650 MiB reserved | 1,652 MiB | **55.6 MiB** | 2,238.2 MiB |
| After `empty_cache()` | 2 MiB | **55.6 MiB** | 588.2 MiB |

Shared usage was **identical at 55.6 MiB whether 2 MiB or 1,652 MiB was reserved**,
while dedicated memory moved by exactly the allocation size. [I] This indicates that
~56 MiB is a fixed CUDA-context footprint rather than a spill of tensor data, and
that the run's constant 58 MiB is consistent with context overhead. It remains an
inference about the run from a separate process, hence the weaker wording above.

The probe also shows a bare context costs **588.2 MiB** of dedicated memory against
the ~1,060 MiB overhead measured during training. The difference is consistent with
cuDNN/cuBLAS handles and workspaces being loaded only once convolutions run [I].

### Practical consequence, restated from 0.E

The usable tensor budget is **~2.8 GiB, not 4 GiB**, because ~1.06 GiB of CUDA
context and library handles is spent before any model tensor exists. This run used
1,650 MiB reserved of that budget — about **59 %**, with ~1.15 GiB of headroom. The
20 % higher batch size implied by the raw 4,096 MiB figure would not have fit.

---

## 13. Stability, leaks, and failures

| Check | Result |
|---|---|
| OOM events | **0** |
| Exceptions / crashes | **0** |
| Windows completed | **36 / 36** |
| Iterations completed | **7,064** |
| Process RSS drift | 3,121 → 3,123 MiB (**+2 MiB** over 18 min; +0.11 MiB/min) |
| Available system RAM | 4,588–5,280 MiB; no downward trend |
| Torch reserved | **1,650 MiB, constant** (identical in all 36 windows) |
| Driver memory used | **2,844 MiB, constant** |
| WDDM dedicated/shared | **2,710 / 58 MiB, constant** |
| P-state | P0 in 1,077 / 1,079 samples |

**No leak, no fragmentation, no growth.** A +2 MiB RSS drift over 18 minutes is
measurement noise at this scale; the CUDA allocator never grew by a single MiB
after warm-up, which is the strongest available evidence that allocation is
steady-state.

---

## 14. Cooldown

| Metric | Value |
|---|---|
| Temperature at loop end | **86 °C** |
| Temperature after 60 s idle | **60 °C** |
| Drop over 60 s | **−26 °C** |
| Time to reach < 60 °C | not quite reached within 60 s (min 60.0 °C) |
| Power during cooldown | mean 4.7 W, min 3.5 W |
| GPU utilisation | 0.5 % mean |
| Clocks | returned to idle (mean 1,073 MHz across the transition, min 181 MHz) |
| Flags | `GpuIdle` on **58 / 58** samples |

**Thermal recovery is fast and complete.** The card sheds 26 °C in the first idle
minute and is back to idle clocks, idle power and `GpuIdle`-only flags. There is no
evidence of heat soaking that would penalise the *next* epoch.

---

## 15. Threshold provenance — 87 °C and 94 °C

The numbers are **read live from the driver on this device** via
`nvmlDeviceGetTemperatureThreshold()`, not datasheet values:

| NVML sensor | Value | Documented meaning |
|---|---|---|
| `GPU_MAX` (3) | **87 °C** | maximum operating temperature of the GPU |
| `SLOWDOWN` (1) | **94 °C** | threshold above which the driver throttles clock frequency |
| `SHUTDOWN` (0) | **99 °C** | protective shutdown |

Three caveats govern their use:

1. **They are assertion thresholds, not the control target.** A mobile GPU's
   thermal controller normally regulates *below* `GPU_MAX`, so clock reduction can
   occur with no flag set. That is exactly why §10 correlates three signals instead
   of trusting a flag.
2. **`SWThermalSlowdown` at 94 °C is the only unambiguous software thermal
   assertion, and it never fired.** The defensible statement is "no hardware
   thermal throttle event was recorded" — **not** "the GPU never reduced clocks for
   thermal reasons". §9 shows the governor *did* trim clocks at 85–87 °C.
3. **NVML's `max_clk_graphics_mhz` reports 2,100 MHz for this device, which the
   card does not sustain** (measured peak here: **1,872 MHz** at t = 1 s; 0.E peak:
   1,886 MHz). That field is therefore **not** used as a denominator anywhere.
   Every clock comparison in this report is against the run's **own early peak**,
   which is an **internal comparison reference only — not the GPU's official
   maximum clock** and not a physically meaningful ceiling.

---

## 16. Deviations, anomalies, limitations

| Item | Status |
|---|---|
| **Synthetic workload** | GPU-resident random tensors, not real images. Bounds the problem (100 % duty cycle) but does not include DataLoader/CPU interaction. Real data reached 94.2 % of this figure at the same shape in 0.E. |
| **Batch content fixed** | One batch reused for 7,064 iterations, so the loss curve is memorisation, not learning (§7). |
| **Single run** | One 18-minute run. Thermal conclusions are not replicated; 0.E's own single-repetition caveat carries forward. |
| **Epoch length vs run length** | An epoch is ~5.5 min [D], so this run spans ~3.3 epochs. Multiple consecutive epochs without cooldown were not measured, though §14 shows fast recovery. |
| **No validation / inference** | Inference memory and thermal behaviour are not covered. |
| **No checkpoint I/O** | Real epochs add checkpoint writes and scheduler steps; effect expected small but unmeasured. |
| **`cudnn.benchmark = False`** | Unchanged from 0.E; throughput may differ if enabled. |
| **WDDM shared memory** | Measured at **58 MiB, constant (sd = 0)** and confirmed *not* part of the dedicated figure. **No significant increase in shared memory was observed during this run.** No pre-run baseline existed for the run's PID, so this does not prove spill was absent — only that it did not grow. A post-hoc context probe suggests the ~56 MiB is a fixed CUDA-context footprint (§12). |
| **Window spacing** | 30.18–30.33 s rather than 30.00 s; throughput uses each window's own duration, so no bias. |
| **Attempt 1 raw data lost** | Overwritten by later runs using the same filenames. Surviving console figures preserved and labelled in `sustain_attempt1_summary.txt`. Not used for any conclusion except the power-vs-thermal control case. |

### Anomalies, reported rather than smoothed

- **`SwThermalSlowdown` toggles** rather than asserting continuously. Expected for
  a governor holding a ceiling; recorded as 28 gaps > 1.5 s.
- **Window 0 shows util 90 %** and 46.4 W: the power/clock ramp from the warm-up
  state. Included rather than dropped, and it is why "early" is reported as its own
  segment.
- **Loss drops abruptly around window 14–19** — the memorisation described in §7,
  not an event in the measurement itself.
- **Cooldown produced 58 samples, not 60** — same 0.99 Hz cadence, no gap.

---

## 17. Facts vs interpretation — one-page summary

| # | Statement | Label |
|---|---|---|
| 1 | Sustained 18 min, 36/36 windows, 7,064 iterations, 0 OOM, 0 errors | **[M]** |
| 2 | Mean throughput 207.52 img/s; early 211.45; late 204.51 (−3.28 %) | **[M]/[D]** |
| 3 | Steady state from t≈605 s: 205.84 img/s ± 0.7 % | **[D]** |
| 4 | Temperature plateaued at 86–87 °C (= `GPU_MAX`); max 87 °C; never 94 °C | **[M]** |
| 5 | Board power 49.4 W mean, flat 47.7–49.8 W, independent of temperature (r=+0.085) | **[M]/[D]** |
| 6 | Clock −7.47 %, throughput −3.28 %, so elasticity ≈ 0.44 | **[D]** |
| 7 | `SwPowerCap` 81.1 % (from t=0 s, down to 61 °C); `SwThermalSlowdown` 21.5 % (from t=798 s, 85–87 °C) | **[M]** |
| 8 | No `HwThermalSlowdown`, `HwSlowdown` or `HwPowerBrakeSlowdown` ever asserted | **[M]** |
| 9 | Utilisation ~100 %, P0 for 1,077/1,079 samples | **[M]** |
| 10 | Torch reserved 1,650 MiB constant; WDDM dedicated 2,710; shared 58; device-wide 2,844 | **[M]** |
| 11 | RSS +2 MiB over 18 min; reserved constant → no leak | **[M]/[D]** |
| 12 | Cooldown 86 → 60 °C in 60 s; idle clocks and power restored | **[M]** |
| 13 | The ~50 W power budget is the primary binding constraint | **[I]** |
| 14 | A mild temperature-driven clock trim occurred in the last ~27 % of the run | **[I]** |
| 15 | Thermal state is stable and self-limiting at the design ceiling | **[I]** |
| 16 | No hardware thermal protection was triggered | **[I]** |
| 17 | Elasticity 0.44 reflects partial memory-boundness (memory clock constant) | **[I]** |
| 18 | Loss → ~0.0001 is memorisation of one fixed batch | **[I]** |

**Rows 13–18 are interpretations, not measurements.** They are the most defensible
reading of rows 1–12, but none is proven causality: temperature, clock and elapsed
time are collinear in a single uncontrolled run, and no variable was independently
manipulated.

---

## 18. What this does NOT show

- It does **not** predict final accuracy, convergence, or comparative model quality.
- It does **not** validate the resolution, batch size, precision or cache
  strategy — those remain open decisions.
- It does **not** prove the GPU is duplicate-free, nor anything about the dataset.
- It does **not** cover multi-epoch runs without cooldown, validation passes,
  checkpoint I/O, or inference.
- It does **not** establish that 18 minutes is the worst case; a longer run could
  in principle behave differently, although the plateau at 87 °C and the flat final
  8 minutes argue against a later collapse.

---

## 19. Decision gate

Per instruction, this report makes **no** configuration decision, starts **no**
training, and does **not** begin Task 0.G.

The evidence relevant to the pending decision on the provisional batch size of 64
at 128 px is that this configuration at **160 px / bs32** held 205.8 img/s in steady
state at 87 °C with 1,650 MiB reserved — 59 % of the practical tensor budget — for
18 minutes without failure. Whether that supports or contradicts any particular
final configuration is yours to decide.

**Awaiting review.**
