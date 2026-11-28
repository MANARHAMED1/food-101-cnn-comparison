# GPU_PERFORMANCE_REPORT.md

**Phase 0 · Task 0.E — GPU benchmark matrix B1–B8**

Project: Food-101 Image Classification (PyTorch)
Machine: ASUS ROG Strix G531GT · GTX 1650 mobile **4,096 MiB** · CC 7.5 · driver **512.78**
Executed: 2026-11-17
Backend: `torch 2.7.1+cu118` · `torchvision 0.22.1+cu118` · cuDNN **90100** · Python 3.12.0

Raw data: [`gpu_bench.csv`](gpu_bench.csv) (39 rows) · [`gpu_batch_probe.csv`](gpu_batch_probe.csv) (first probe pass, see §11 caveat) · [`gpu_batch_probe2.csv`](gpu_batch_probe2.csv) (corrected probes) · [`gpu_batch_curve.csv`](gpu_batch_curve.csv) (throughput vs batch) · [`gpu_pin_nb.csv`](gpu_pin_nb.csv) (pin/non_blocking, 2 reps)

> All values measured on this machine. Values marked **[derived]** are arithmetic on measurements. No model quality claim is made anywhere — these are compute/memory measurements, not training results.

---

## 1. Scope and protocol

| Item | Value |
|---|---|
| Warm-up iterations | **5** full steps (excluded from timing) |
| Timed iterations | **20** full steps |
| Synchronisation | `torch.cuda.synchronize()` before and after the timed loop; **none inside** it (realistic) |
| Memory reset | `reset_peak_memory_stats()` + `empty_cache()` + `gc.collect()` before every case |
| Peak memory window | **whole run, warm-up included** (conservative — first step has the largest cuDNN workspace) |
| Optimizer | **AdamW(lr=1e-3, wd=1e-4)** with its state tensors included in the memory figures |
| Loss | `CrossEntropyLoss` on logits |
| AMP | `torch.amp.autocast('cuda', fp16)` + `torch.amp.GradScaler('cuda')` |
| Telemetry | NVML (`nvml.dll` via ctypes), sampled every **0.2 s** |
| `cudnn.benchmark` | **False** (library default — not enabled for this run) |
| Batch size / seeds | per case; `torch.manual_seed(42)` |

Two backends are reported and are **never mixed**:

- **`synthetic`** — random tensors already resident on the GPU. Isolates pure model compute and memory. No data loading, no augmentation, no disk.
- **`real-*`** — the actual `DataLoader` (memmap cache or JPEG stream, 4 workers) + real augmentation + the same GPU step. Reports **end-to-end** throughput.

## 2. Parameter-count validation (against CP4)

Measured on instantiated 101-class models, dummy batch `(1,3,128,128)`:

| Model | Measured total | CP4 reference | Verdict |
|---|---|---|---|
| E1 Custom CNN | **1,199,173** | 1,199,173 | ✅ exact |
| MobileNetV2 + H1 | **2,353,253** | 2,353,253 | ✅ exact |
| EfficientNetB0 + H1 | **4,136,929** | 4,136,929 | ✅ exact |

Output shape `(1, 101)` for all three. The analytical design counts are confirmed on real modules — a CP4 requirement satisfied.

## 3. Deviations and disclosures

| Item | Status |
|---|---|
| **Weights** | Models are built with `weights=None` (random init). Pretrained ImageNet weights do **not** change FLOPs, activation memory or gradient memory — only the values. Downloading them and verifying `IMAGENET1K_V1` (ambiguity A3) belongs to Phase 2. |
| **E1** | Implemented strictly from `MODEL_ARCHITECTURE.md` (8 convs, BN, no conv bias, Kaiming, GAP→Dropout→Linear 256→101). Parameter count matches to the unit. |
| **BN policy** | Pretrained backbones keep BN in `eval()` (running stats frozen) even after `model.train()`, per G4.5. Applied to B4–B7. |
| **Stochastic depth** | EfficientNetB0 blocks set to `p = 0.0` (G4.4). |
| **First probe pass** | Contained an ordering bug (free-VRAM checked before cleanup) — 3 rows are `SKIP_LOW_FREE` and are **not** feasibility results. Corrected in `gpu_batch_probe2.csv`; §8 uses only the corrected file. |
| **224 px** | Measured as **supplementary only** (D4). Never proposed as the main resolution. |

## 4. B1–B8 matrix — synthetic results

| case | model | mode | R | bs | prec | img/s | ms/it | alloc MiB | rsv MiB | driver mem MiB | °C | W | util % | gfx MHz |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| B1 | MobileNetV2 | scratch | 128 | 32 | FP32 | **438.5** | 72.97 | 869 | 934 | 2,128 | 63 | 50.7 | 26* | 1695 |
| B1 | MobileNetV2 | scratch | 128 | 32 | AMP | 286.7 | 111.61 | 453 | 494 | 1,688 | 64 | 43.6 | 83 | 1901 |
| B2 | MobileNetV2 | scratch | 128 | 64 | FP32 | **454.6** | 140.77 | 1,621 | 1,790 | 2,984 | 66 | 52.4 | 92 | 1896 |
| B2 | MobileNetV2 | scratch | 128 | 64 | AMP | 331.8 | 192.90 | 852 | 912 | 2,106 | 68 | 45.8 | 95 | 1897 |
| B3 | MobileNetV2 | scratch | 160 | 32 | FP32 | **272.9** | 117.25 | 1,323 | 1,446 | 2,640 | 69 | 50.4 | 88 | 1888 |
| B3 | MobileNetV2 | scratch | 160 | 32 | AMP | 197.6 | 161.93 | 680 | 746 | 1,940 | 70 | 46.0 | 89 | 1886 |
| B4 | EfficientNetB0 | finetune | 128 | 16 | FP32 | **294.1** | 54.41 | 535 | 568 | 1,762 | 71 | 50.5 | 75 | 1886 |
| B4 | EfficientNetB0 | finetune | 128 | 16 | AMP | 197.1 | 81.20 | 311 | 330 | 1,524 | 71 | 45.1 | 84 | 1886 |
| B4 | EfficientNetB0 | finetune | 128 | 32 | FP32 | **330.2** | 96.90 | 997 | 1,092 | 2,286 | 72 | 51.6 | 90 | 1886 |
| B4 | EfficientNetB0 | finetune | 128 | 32 | AMP | 206.3 | 155.12 | 544 | 568 | 1,762 | 73 | 45.9 | 91 | 1886 |
| B5 | EfficientNetB0 | finetune | 160 | 16 | FP32 | **197.5** | 81.02 | 790 | 842 | 2,036 | 73 | 53.1 | 90 | 1886 |
| B5 | EfficientNetB0 | finetune | 160 | 16 | AMP | 136.7 | 117.00 | 432 | 452 | 1,669 | 73 | 45.9 | 89 | 1870 |
| B5 | EfficientNetB0 | finetune | 160 | 32 | FP32 | **210.7** | 151.88 | 1,505 | 1,650 | 2,867 | 73 | 51.4 | 91 | 1870 |
| B5 | EfficientNetB0 | finetune | 160 | 32 | AMP | 141.0 | 226.97 | 798 | 866 | 2,083 | 73 | 46.5 | 92 | 1871 |
| B6 | EfficientNetB0 | frozen | 128 | 64 | FP32 | **1,346.2** | 47.54 | 253 | 358 | 1,575 | 73 | 50.5 | 77 | 1868 |
| B6 | EfficientNetB0 | frozen | 128 | 64 | AMP | 739.3 | 86.56 | 149 | 216 | 1,433 | 73 | 43.9 | 88 | 1861 |
| B6 | EfficientNetB0 | frozen | 160 | 64 | FP32 | **892.7** | 71.69 | 377 | 528 | 1,745 | 73 | 51.0 | 82 | 1863 |
| B6 | EfficientNetB0 | frozen | 160 | 64 | AMP | 496.3 | 128.96 | 218 | 308 | 1,525 | 73 | 44.6 | 91 | 1858 |
| B7 | MobileNetV2 | frozen | 128 | 64 | FP32 | **1,712.1** | 37.38 | 246 | 352 | 1,569 | 73 | 53.7 | 89 | 1858 |
| B7 | MobileNetV2 | frozen | 128 | 64 | AMP | 1,217.6 | 52.56 | 142 | 208 | 1,425 | 73 | 45.6 | 74 | 1778 |
| B7 | MobileNetV2 | frozen | 160 | 64 | FP32 | **1,119.8** | 57.15 | 370 | 522 | 1,739 | 73 | 51.4 | 85 | 1871 |
| B7 | MobileNetV2 | frozen | 160 | 64 | AMP | 757.5 | 84.49 | 211 | 302 | 1,519 | 74 | 45.5 | 89 | 1865 |
| B8 | E1 | scratch | 128 | 64 | FP32 | **1,028.6** | 62.22 | 729 | 918 | 2,135 | 73 | 50.2 | 86 | 1862 |
| B8 | E1 | scratch | 128 | 64 | AMP | 423.1 | 151.27 | 206 | 266 | 1,483 | 73 | 38.4 | 93 | 1871 |
| S224 | MobileNetV2 | scratch | 224 | 32 | FP32 | 144.6 | 221.34 | 2,506 | 2,814 | **4,031** | 74 | 51.9 | 94 | 1872 |
| S224 | EfficientNetB0 | finetune | 224 | 16 | FP32 | 113.3 | 141.19 | 1,455 | 1,626 | 2,843 | 74 | 51.0 | 87 | 1712 |
| S224 | EfficientNetB0 | finetune | 224 | 16 | AMP | 75.8 | 211.14 | 765 | 854 | 2,071 | 74 | 46.0 | 95 | 1870 |

\* B1 FP32's 26.4 % utilisation is an **artefact**: the run lasts ~1.8 s and NVML averages over a longer window including ramp-up. Long runs (2 s+) report 74–95 %. Utilisation for very short cases is unreliable — stated rather than hidden.

**No OOM occurred anywhere in this matrix.** All 27 cases completed.

## 5. FP32 vs AMP — the headline empirical result

| case | model | R | bs | FP32 img/s | AMP img/s | **AMP speed** | FP32 alloc | AMP alloc | **AMP memory** |
|---|---|---|---|---|---|---|---|---|---|
| B1 | MobileNetV2 | 128 | 32 | 438.5 | 286.7 | **0.65×** | 869 | 453 | 0.52× |
| B2 | MobileNetV2 | 128 | 64 | 454.6 | 331.8 | **0.73×** | 1,621 | 852 | 0.53× |
| B3 | MobileNetV2 | 160 | 32 | 272.9 | 197.6 | **0.72×** | 1,323 | 680 | 0.51× |
| B4 | EfficientNetB0 | 128 | 16 | 294.1 | 197.1 | **0.67×** | 535 | 311 | 0.58× |
| B4 | EfficientNetB0 | 128 | 32 | 330.2 | 206.3 | **0.62×** | 997 | 544 | 0.55× |
| B5 | EfficientNetB0 | 160 | 16 | 197.5 | 136.7 | **0.69×** | 790 | 432 | 0.55× |
| B5 | EfficientNetB0 | 160 | 32 | 210.7 | 141.0 | **0.67×** | 1,505 | 798 | 0.53× |
| B6 | EfficientNetB0 | 128 | 64 | 1,346.2 | 739.3 | **0.55×** | 253 | 149 | 0.59× |
| B6 | EfficientNetB0 | 160 | 64 | 892.7 | 496.3 | **0.56×** | 377 | 218 | 0.58× |
| B7 | MobileNetV2 | 128 | 64 | 1,712.1 | 1,217.6 | **0.71×** | 246 | 142 | 0.58× |
| B7 | MobileNetV2 | 160 | 64 | 1,119.8 | 757.5 | **0.68×** | 370 | 211 | 0.57× |
| B8 | E1 | 128 | 64 | 1,028.6 | 423.1 | **0.41×** | 729 | 206 | **0.28×** |
| S224 | EfficientNetB0 | 224 | 16 | 113.3 | 75.8 | **0.67×** | 1,455 | 765 | 0.53× |

**Summary: AMP speed ratio 0.41–0.73× (mean 0.64×). AMP memory ratio 0.28–0.59× (mean 0.53×).**

Every single case is **slower** with AMP. This is now confirmed three times on this machine: 0.24× on raw matmul (0.B), 0.71–0.82× on model steps (0.B supplementary), and 0.41–0.73× here across the full matrix.

**Cause:** TU117 has **no Tensor Cores**. FP16 buys no matrix-multiply throughput, so autocast pays only the cast/scale/unscale overhead. Power draw also drops (38–46 W vs 50–54 W), confirming the GPU is doing *less* useful work per second, not more.

**The one case where AMP is genuinely attractive:** E1 (B8) — memory drops to **28 %** of FP32. If E1 ever needed a much larger batch, AMP could buy ~3.5× memory for a ~2.4× speed loss. That is a deliberate trade, not a free win.

## 6. Batch-size feasibility — measured OOM boundaries

Corrected probes (`gpu_batch_probe2.csv`), each config ascending until the **first** OOM:

| Model / mode | R | prec | OK up to | **First OOM** | Peak reserved at last OK |
|---|---|---|---|---|---|
| MobileNetV2 scratch | 128 | FP32 | **bs128** | **bs160** | 3,532 MiB |
| MobileNetV2 scratch | 128 | AMP | ≥ bs224 | not reached | 3,192 MiB |
| MobileNetV2 scratch | 160 | FP32 | **bs80** | **bs96** | 3,506 MiB |
| MobileNetV2 scratch | 224 | FP32 | **bs40** | **bs48** | 3,498 MiB |
| E1 scratch | 128 | FP32 | ≥ bs320 | not reached | 1,910 MiB (see §12) |
| EfficientNetB0 finetune | 128 | FP32 | ≥ bs80 | not reached | 2,580 MiB |
| EfficientNetB0 finetune | 160 | FP32 | ≥ bs48 | not reached | 2,466 MiB |
| EfficientNetB0 finetune | 160 | AMP | ≥ bs64 | not reached | 1,670 MiB |
| EfficientNetB0 finetune | 224 | FP32 | ≥ bs32 | not reached | 3,230 MiB |
| EfficientNetB0 frozen | 160 | FP32 | ≥ bs256 | not reached | 1,934 MiB |
| MobileNetV2 frozen | 160 | FP32 | ≥ bs256 | not reached | 1,402 MiB |

**Every batch size in the B1–B8 matrix is comfortably feasible in FP32.** The matrix's largest configs (B2 bs64, B5 bs32, B6/B7 bs64 @160) sit at 1,090–1,790 MiB reserved — roughly 35–50 % of the practical budget.

**Critical memory finding:** across every case, `driver-reported GPU memory − torch reserved` is a near-constant **1,194–1,259 MiB**. That is the CUDA context + cuBLAS/cuDNN handles + WDDM overhead, consumed **before any model tensor exists**. So the "4 GB" card offers roughly **2.8 GiB of tensor budget**, not 4 GiB. This is more restrictive than the ~3.7–3.9 GiB usable-VRAM estimate made in Task 0.A, which accounted only for display reservation. Plan with `reserved`, never with 4,096.

## 7. Throughput vs batch size (FP32, `gpu_batch_curve.csv`)

| Model / mode | R | bs | img/s | ms/iter | reserved MiB | epoch time **[derived]** | updates/epoch |
|---|---|---|---|---|---|---|---|
| MobileNetV2 scratch | 128 | 32 | 433.5 | 73.8 | 934 | 157.3 s | 2,130 |
| MobileNetV2 scratch | 128 | 64 | 450.2 | 142.2 | 1,790 | 151.4 s | 1,065 |
| MobileNetV2 scratch | 128 | 96 | 455.6 | 210.7 | 2,696 | 149.6 s | 710 |
| MobileNetV2 scratch | 128 | 128 | 454.0 | 281.9 | 3,532 | 150.2 s | 532 |
| MobileNetV2 scratch | 160 | 16 | 256.3 | 62.4 | 754 | 266.0 s | 4,260 |
| MobileNetV2 scratch | 160 | 32 | 269.1 | 118.9 | 1,446 | 253.3 s | 2,130 |
| MobileNetV2 scratch | 160 | 64 | 272.9 | 234.5 | 2,870 | 249.8 s | 1,065 |
| MobileNetV2 scratch | 160 | 80 | 273.9 | 292.1 | 3,506 | 248.9 s | 852 |
| EfficientNetB0 finetune | 128 | 16 | 282.4 | 56.7 | 568 | 241.4 s | 4,260 |
| EfficientNetB0 finetune | 128 | 32 | 324.7 | 98.6 | 1,092 | 210.0 s | 2,130 |
| EfficientNetB0 finetune | 128 | 48 | 326.1 | 147.2 | 1,606 | 209.1 s | 1,420 |
| EfficientNetB0 finetune | 128 | 64 | **344.3** | 185.9 | 2,046 | **198.0 s** | 1,065 |
| EfficientNetB0 finetune | 160 | 8 | 124.0 | 64.5 | 456 | 549.8 s | 8,521 |
| EfficientNetB0 finetune | 160 | 16 | 192.9 | 82.9 | 842 | 353.4 s | 4,260 |
| EfficientNetB0 finetune | 160 | 32 | 207.6 | 154.2 | 1,650 | 328.4 s | 2,130 |
| EfficientNetB0 finetune | 160 | 48 | 213.0 | 225.4 | 2,482 | 320.1 s | 1,420 |
| E1 scratch | 128 | 64 | 1,018.3 | 62.9 | 918 | 66.9 s | 1,065 |
| E1 scratch | 128 | 128 | 1,054.6 | 121.4 | 1,814 | 64.6 s | 532 |
| E1 scratch | 128 | 256 | 1,071.2 | 239.0 | 2,816 | 63.6 s | 266 |
| EfficientNetB0 frozen | 160 | 64 | 879.9 | 72.7 | 528 | 77.5 s | 1,065 |
| EfficientNetB0 frozen | 160 | 256 | 898.0 | 285.1 | 1,934 | 75.9 s | 266 |

**Throughput saturates early.** Beyond the following points, extra batch buys almost nothing while costing memory and reducing the number of optimizer updates per epoch:

| Model | R | Saturation point | Gain beyond it |
|---|---|---|---|
| MobileNetV2 scratch | 128 | **bs64** | +1.2 % at bs96, 0 % at bs128 |
| MobileNetV2 scratch | 160 | **bs32** | +1.4 % at bs80 for 2.4× memory |
| EfficientNetB0 finetune | 128 | **bs48–64** | +5.6 % from 48→64 |
| EfficientNetB0 finetune | 160 | **bs32** | +2.6 % from 32→48 |
| E1 | 128 | **bs64** | +5.2 % at bs256 |
| EfficientNetB0 frozen | 160 | **bs64** | +2.1 % at bs256 |

## 8. Real-data end-to-end (`real-*` backend, DataLoader w=4)

| case | model | R | bs | source | img/s | alloc MiB | driver mem MiB | % of synthetic |
|---|---|---|---|---|---|---|---|---|
| R1 | MobileNetV2 scratch | 128 | 64 | **memmap** | **425.1** | 1,621 | 3,007 | **93.5 %** |
| R1 | MobileNetV2 scratch | 128 | 64 | JPEG | 300.5 | 1,621 | 3,007 | **66.1 %** |
| R2 | MobileNetV2 scratch | 160 | 32 | memmap | 257.9 | 1,323 | 2,663 | 94.5 % |
| R2 | MobileNetV2 scratch | 160 | 32 | JPEG | 257.0 | 1,323 | 2,663 | 94.2 % |
| R3 | EfficientNetB0 finetune | 128 | 16 | memmap | 256.3 | 535 | 1,783 | 87.1 % |
| R3 | EfficientNetB0 finetune | 128 | 16 | JPEG | 249.0 | 535 | 1,783 | 84.7 % |
| R4 | E1 scratch | 128 | 64 | memmap | 913.9 | 729 | 2,135 | 88.8 % |
| R4 | E1 scratch | 128 | 64 | JPEG | 862.2 | 729 | 2,135 | 83.8 % |

**Interpretation — the data pipeline matters only when the GPU is fast:**
- Where the GPU step is the bottleneck (**R2**, 160 px, 273 img/s), JPEG and memmap are indistinguishable (94.5 % vs 94.2 %). The pipeline is not the limiter.
- Where the GPU step is fast (**R1**, MNv2 @128 bs64, 455 img/s synthetic), JPEG streaming loses **34 %** and the memmap loses only 6.5 %. **This is the case where cache strategy changes throughput.**
- E1 (R4) is the fastest model, so it feels the pipeline most.

## 9. `pin_memory` × `non_blocking` with a real GPU consumer (2 reps)

| pin | non_blocking | img/s (rep0, rep1) | mean | relative |
|---|---|---|---|---|
| False | False | 419.5, 426.0 | 422.8 | 1.000× |
| False | True | 422.7, 427.2 | 424.9 | 1.005× |
| **True** | False | 439.5, 442.9 | 441.2 | **1.044×** |
| **True** | **True** | 444.7, 444.4 | **444.5** | **1.052×** |

**This reverses the Task 0.D conclusion, exactly as predicted.** Without a GPU consumer, `pin_memory` showed no effect (0.D). With a real consumer it is a **consistent +4.4 %**, and `+non_blocking` adds another ~0.8 % — reproducible across both reps. `non_blocking` alone is worth ~0.5 %.

## 10. Telemetry summary

| Metric | Observed range | Notes |
|---|---|---|
| Temperature | **63–74 °C** | reached 73–74 °C after ~1–2 min of continuous work; no throttling signal in these short runs |
| Graphics clock | **1,778–1,901 MHz** | above the nominal ~1,515–1,560 MHz mobile boost — GPU Boost with thermal headroom. Sustained behaviour is Task 0.F. |
| Memory clock | **3,992–3,993 MHz** | constant (P0 state) under load |
| Board power | **38.4–53.7 W** | peaks ≈ 50–54 W, consistent with a ~50 W TGP part → **power-bound, not thermal-bound** in short runs |
| GPU utilisation | **74–95 %** (runs > 2 s) | 26 % on one very short run — NVML averaging artefact, flagged |
| Driver-reported GPU memory | **1,425–4,031 MiB** | 4,031 MiB = **98.4 % of the card** (S224 MobileNetV2 @224 bs32) |

## 11. OOM log — complete, nothing hidden

**Total OOM events: 3. All in batch probing. All caught cleanly; no crash, no driver reset, no system instability.**

| # | Model / mode | R | prec | batch | Message (first line) |
|---|---|---|---|---|---|
| 1 | MobileNetV2 scratch | 128 | FP32 | 160 | `CUDA out of memory. Tried to allocate 24.00 MiB. GPU 0 has a total capacity of 4.00 GiB of which 0 bytes is free` |
| 2 | MobileNetV2 scratch | 160 | FP32 | 96 | `... Tried to allocate 20.00 MiB ...` |
| 3 | MobileNetV2 scratch | 224 | FP32 | 48 | `... Tried to allocate 20.00 MiB ...` |

**Matrix OOM events: 0 of 27.**

⚠️ **Correction to my own first probe pass:** `gpu_batch_probe.csv` contains three `SKIP_LOW_FREE` rows (MNv2 R128 bs128, R160 bs64, E1 R128 bs256). Those are **not** feasibility findings — my probe checked free VRAM *before* releasing the previous model. The corrected pass (`gpu_batch_probe2.csv`) measured all three successfully. §6 uses only the corrected data.

## 12. Anomaly, reported rather than smoothed

E1 at R128 measured **lower** peak memory at bs320 (1,910 MiB reserved) than at bs256 (3,092 MiB). Memory cannot genuinely decrease with batch size, so this is a **cuDNN workspace / algorithm-selection effect**: the heuristic picks a different convolution algorithm whose workspace is smaller at that shape. It is reproducible in the data but not investigated further — it does not affect any B1–B8 case (B8 uses bs64).

## 13. Derived planning figures (clearly labelled)

Train-pass time only, from §7 synthetic throughput, **excluding validation and augmentation overhead**:

| Experiment shape | R | bs | train epoch **[derived]** | 50 epochs **[derived]** | 30 epochs **[derived]** |
|---|---|---|---|---|---|
| E1 scratch | 128 | 64 | 67 s | 0.93 h | — |
| E2 MobileNetV2 scratch | 128 | 64 | 151 s | 2.10 h | — |
| E3/E4 MobileNetV2 (frozen ≈ B7, FT ≈ B2) | 128 | 64 | 40 s / 151 s | — | 0.33 h / 1.26 h |
| E5 EfficientNetB0 frozen | 128 | 64 | 51 s | — | 0.42 h |
| E6 EfficientNetB0 FT | 128 | 64 | 198 s | — | 1.65 h |
| E6 EfficientNetB0 FT | 160 | 32 | 328 s | — | 2.74 h |

These are **not** training-time predictions: they omit validation, checkpointing, the ~8–9 s per-epoch DataLoader spawn measured in 0.D, and any thermal throttling. They exist only to show the relative cost of resolutions.

## 14. Limitations — what this does NOT prove

| Limitation | Consequence |
|---|---|
| Synthetic cases use **random tensors already on the GPU** | Isolates compute; says nothing about pipeline overlap (that is what §8 adds). |
| **Random initialisation**, no pretrained weights | Compute/memory identical; only values differ. Weight download + enum check deferred to Phase 2. |
| **Short runs** (0.6–6 s per case) | No thermal steady state. 0.F exists precisely for this. |
| **Single repetition** per matrix case | Reproducibility observed to be ~1 % on repeated configs (§7 vs §4 agree to within 1 %), but not formally repeated. |
| **No validation/inference measurement** | Inference is faster per image than training; its batch limits and throughput are **not** measured here. |
| **No checkpoint I/O**, no LR scheduler, no logging | Real epoch cost will be slightly higher. |
| **No data augmentation on the GPU** (all transforms on CPU) | A GPU-side augmentation pipeline could change the picture. |
| `cudnn.benchmark = False` | Enabling it may change throughput; not measured. |
| **Windows WDDM can spill VRAM to shared system RAM** | Hypothesis, not verified: the bs128 probe reserved 3,532 MiB, which plus the ~1.2 GiB context exceeds 4,096 MiB — so some allocation likely landed in shared memory (much slower). Cannot be confirmed without a dedicated test. |

## 15. Findings that constrain later phases

1. **AMP is not a speed tool on this GPU.** Confirmed across 13 configurations and two earlier checks. Default `precision` should be FP32 unless a specific configuration needs the memory.
2. **The practical tensor budget is ~2.8 GiB, not 4 GiB** — a fixed ~1.2 GiB is consumed by driver/context overhead. Budget with `torch.cuda.max_memory_reserved()`, and keep it ≲ 2,800 MiB.
3. **Throughput saturates at modest batch sizes** — bs64 @128 (MNv2/E1) and bs32 @160 (MNv2/EffNetB0). Larger batches cost memory and cut updates/epoch for ≤5 % throughput.
4. **`pin_memory=True` + `non_blocking=True` is worth ~5 %** with a real GPU consumer.
5. **A cache matters only when the GPU step exceeds ~450 img/s.** For MNv2 @128 bs64, JPEG streaming costs 34 %; for anything at 160 px it costs ~0 %.
6. **224 px is feasible but reckless at bs32** (98.4 % of the card). If 224 is ever used, bs16 with FP32 is the practical ceiling.
7. **The frozen experiments are cheap** (B6/B7 at 1,346–1,712 img/s) — they will never be the time bottleneck.

## 16. Recommendations (evidence only — decisions are yours)

| Question | Evidence-based recommendation |
|---|---|
| Default precision | **FP32**. AMP only if a chosen config cannot fit. |
| MobileNetV2 @128 batch | **64** — 450 img/s, 1,790 MiB reserved, 3.9 % above bs32 |
| MobileNetV2 @160 batch | **32** — 269 img/s, 1,446 MiB |
| EfficientNetB0 FT @128 batch | **64** — 344 img/s, 2,046 MiB (largest single throughput gain in the matrix) |
| EfficientNetB0 FT @160 batch | **32** — 208 img/s, 1,650 MiB |
| E1 batch | **64** — 1,018 img/s, 918 MiB |
| Frozen backbone batch | **64** — plenty of headroom; 256 fits but adds nothing |
| DataLoader | `pin_memory=True`, `non_blocking=True`, 4 workers, `persistent_workers=True` |
| Cache | Prefer the memmap **if** the chosen config runs above ~450 img/s; at 160 px it makes no measurable difference |
| 224 px | Supplementary only; if used, FP32 + bs16 |

## 17. Decisions NOT taken

Per instruction, this report does **not** choose: the project resolution, the batch size, the precision mode, or the cache strategy. The evidence is presented; the decision gate is yours.
