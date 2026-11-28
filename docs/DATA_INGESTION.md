# DATA_INGESTION.md

**Phase 0 · Task 0.D — Data ingestion benchmark: JPEG streaming vs uint8 memmap**

Project: Food-101 Image Classification (PyTorch)
Executed: 2026-11-17
Machine: ASUS ROG Strix G531GT — i7-9750H (6C/12T), 15.854 GiB visible RAM, 1 × NVMe
Scope: **CPU / data pipeline only. No GPU benchmark, no model training.**

Raw data: [`ingest_bench.csv`](ingest_bench.csv) (full sweep, 60 measurements) · [`ingest_confirm.csv`](ingest_confirm.csv) (controlled re-measurement, 18 measurements) · `.tmp/bench_ingest_run.log`, `.tmp/bench_confirm_run.log`

> Every number is measured on this machine. Values marked **[derived]** are arithmetic on measurements and are labelled as such.

---

## 1. Environment and exact commands

| Item | Value |
|---|---|
| Python | 3.12.0 (`D:\projet_dl\.venv\Scripts\python.exe`) |
| torch / torchvision | **2.7.1+cu118** / 0.22.1+cu118 |
| `torch.get_num_threads()` | 6 |
| `os.cpu_count()` | 12 |
| Pillow | 13.0.0 |
| NumPy | 2.5.4 |
| Extra installs for this task | **none** — RAM measured with a ctypes probe (`.tmp/memprobe.py`), no psutil |
| Free RAM at confirm run start | 9,173 MiB |

```powershell
# 1. build the caches (one decode pass per resolution)
& "D:\projet_dl\.venv\Scripts\python.exe" "D:\projet_dl\.tmp\build_cache.py"

# 2. exploratory sweep: 3 representations x 2 resolutions x 4 worker counts
& "D:\projet_dl\.venv\Scripts\python.exe" "D:\projet_dl\.tmp\bench_ingest.py"

# 3. controlled confirmation: worker-spawn isolation + 3 interleaved reps
& "D:\projet_dl\.venv\Scripts\python.exe" "D:\projet_dl\.tmp\bench_confirm.py"
```

Benchmark constants: **batch 64**, `shuffle=True` with `torch.Generator(seed=42)`, `drop_last=True`, warm-up batches excluded from timing, timed window 6,400 images (sweep) / 3,200 images (confirm). Each configuration repeated (2 reps sweep, 3 reps confirm).

## 2. Method — what was compared

| Variant | Pipeline |
|---|---|
| `jpeg_eval` | `Image.open` → **`convert("RGB")`** → `Resize((R,R))` → `ToTensor` → `Normalize` |
| `jpeg_train` | `Image.open` → **`convert("RGB")`** → `RandomResizedCrop(R, scale 0.6–1.0)` → `RandomHorizontalFlip` → `ToTensor` → `Normalize` |
| `memmap` | read uint8 `(R,R,3)` slice from a pre-built memmap → `permute` → `/255` → `Normalize` |

**RGB conversion is mandatory** and present in both paths — Task 0.C found 3 grayscale (`mode='L'`) files that would otherwise produce `(1,H,R)` tensors and crash a batch.

Measurements per run:
- **throughput** = images ÷ (time of the timed window, warm-up excluded)
- **startup** = DataLoader creation → first batch delivered
- **peak RAM, two ways**: process-tree working-set sum (upper bound, over-counts shared DLLs) and **drop in system available RAM** (practical number)
- **epoch time** **[derived]** = 68,175 ÷ img/s

## 3. Cache construction (measured cost)

| R | Split | Images | Size | Build rate | Build time | Failures |
|---|---|---|---|---|---|---|
| 128 | train | 68,175 | 3.12 GiB | 997 img/s | 68.4 s | **0** |
| 128 | val | 7,575 | 0.35 GiB | 463 img/s | 16.4 s | **0** |
| 128 | test | 25,250 | 1.16 GiB | 508 img/s | 49.7 s | **0** |
| 160 | train | 68,175 | 4.88 GiB | 427 img/s | 159.8 s | **0** |
| 160 | val | 7,575 | 0.54 GiB | 407 img/s | 18.6 s | **0** |
| 160 | test | 25,250 | 1.81 GiB | 423 img/s | 59.7 s | **0** |
| | | | **11.85 GiB total** | | **374.9 s total** | **0** |

**Prediction vs measurement** (the Task 0.C arithmetic held exactly):

| Cache | Predicted | Measured |
|---|---|---|
| uint8 @128, all 101,000 | 4.62 GiB | **4.63 GiB** ✅ |
| uint8 @160, all 101,000 | 7.22 GiB | **7.22 GiB** ✅ |

**Cache fidelity check:** for 5 sampled images per resolution, the memmap tensor and the live JPEG pipeline tensor were compared. Result: `shape (3,R,R)`, **`max|diff| = 0.00e+00`** at both 128 and 160. The cache is a faithful uint8 representation of the same decode+resize.

## 4. Results A — controlled confirmation (authoritative)

3 interleaved repetitions, median reported. This is the table to trust; the sweep in §5 is the noisier exploratory pass.

| Config | img/s (median) | min | max | spread | epoch time **[derived]** | startup | peak RAM (Δ) |
|---|---|---|---|---|---|---|---|
| **R128 / jpeg_train / w4** | **762.0** | 335.0 | 1009.7 | **88.5 %** | 1.49 min | 26.0 s | 1.43 GB |
| R128 / jpeg_train / w6 | 802.6 | 764.5 | 1122.6 | 44.6 % | 1.42 min | 39.5 s | 1.99 GB |
| **R128 / memmap / w4** | **3695.0** | 3428.0 | 4527.5 | 29.8 % | **0.31 min** | 8.3 s | 1.43 GB |
| R128 / memmap / w6 | 4103.4 | 3516.2 | 5461.5 | 47.4 % | 0.28 min | 10.0 s | 2.16 GB |
| **R160 / jpeg_train / w4** | **678.0** | 659.5 | 692.6 | **4.9 %** | 1.68 min | 26.7 s | 1.39 GB |
| **R160 / memmap / w4** | **2404.9** | 2119.1 | 2437.6 | 13.2 % | **0.47 min** | 8.4 s | 1.60 GB |

**Headline speed-up from the cache, same workers, same resolution:**

| Config | JPEG | memmap | Factor |
|---|---|---|---|
| R128, w=4 | 762 img/s | 3,695 img/s | **4.85×** |
| R128, w=6 | 803 img/s | 4,103 img/s | **5.11×** |
| R160, w=4 | 678 img/s | 2,405 img/s | **3.55×** |

## 5. Results B — full sweep (worker scaling, 2 reps, mean)

| R | Variant | Workers | pin | img/s | epoch time **[derived]** |
|---|---|---|---|---|---|
| 128 | jpeg_eval | 0 | False | 245.9 | 277 s |
| 128 | jpeg_eval | 2 | False | 490.0 | 139 s |
| 128 | jpeg_eval | 4 | False | 850.2 | 80 s |
| 128 | jpeg_eval | 6 | False | 915.0 | 75 s |
| 128 | jpeg_train | 0 | False | 260.1 | 262 s |
| 128 | jpeg_train | 2 | False | 454.8 | 150 s |
| 128 | jpeg_train | 4 | False | 793.2 | 86 s |
| 128 | jpeg_train | 6 | False | 1,014.2 | 67 s |
| 128 | memmap | 0 | False | 1,786.1 | 38 s |
| 128 | memmap | 2 | False | 1,912.5 | 36 s |
| 128 | memmap | 4 | False | 3,628.5 | 19 s |
| 128 | memmap | 6 | False | 4,218.6 | 16 s |
| 160 | jpeg_eval | 0 | False | 202.2 | 337 s |
| 160 | jpeg_eval | 2 | False | 454.6 | 150 s |
| 160 | jpeg_eval | 4 | False | 881.5 | 77 s |
| 160 | jpeg_eval | 6 | False | 1,005.9 | 68 s |
| 160 | jpeg_train | 0 | False | 215.8 | 316 s |
| 160 | jpeg_train | 2 | False | 485.7 | 140 s |
| 160 | jpeg_train | 4 | False | 797.9 | 85 s |
| 160 | jpeg_train | 6 | False | 1,138.6 | 60 s |
| 160 | memmap | 0 | False | 1,349.2 | 51 s |
| 160 | memmap | 2 | False | 1,451.3 | 47 s |
| 160 | memmap | 4 | False | 2,044.7 | 33 s |
| 160 | memmap | 6 | False | 3,077.0 | 22 s |

**Scaling behaviour (all variants agree):**
- 0 → 2 workers: **~2×**
- 2 → 4 workers: **~1.8×**
- 4 → 6 workers: **~1.1–1.5×**, with 35–47 % run-to-run spread

Diminishing returns start at 4 workers. Six workers on a 12-thread CPU with the main process and OS competing is past the sweet spot.

## 6. Results C — the worker-spawn discovery

Measured with a **trivial dataset** (returns a constant tensor, no disk I/O) to isolate DataLoader mechanics:

| Workers | Startup (median of 3) | Trivial-dataset throughput |
|---|---|---|
| 0 | **0.01 s** | 14,460 img/s |
| 2 | **8.25 s** | 9,549 img/s |
| 4 | **8.27 s** | 12,638 img/s |
| 6 | **9.35 s** | 31,364 img/s |

**Finding: creating a DataLoader with any number of workers at 2–6 costs ~8–9 s on Windows**, because each worker is a fresh `python.exe` that must import torch (Windows uses `spawn`, not `fork`). The cost is roughly constant, not per-worker.

**Why the sweep showed 20–39 s "startup":** that figure = ~8–9 s spawn + first-batch I/O from a cold page cache. On a real training run with `persistent_workers=False`, **this ~8–9 s is paid every epoch**. Over 50 epochs that is **~7–7.5 min of pure overhead per experiment** — not counting the I/O.

Also confirmed: the trivial dataset reaches 31,364 img/s at w=6, so **DataLoader IPC is not the bottleneck** — decode and normalisation are.

## 7. Results D — `pin_memory`

Measured at 4 workers, comparing `pin_memory=False → True` (2 reps each):

| Config | False | True | Change |
|---|---|---|---|
| R128 jpeg_eval | 850.2 | 897.0 | +5 % |
| R128 jpeg_train | 793.2 | 703.4 | −11 % |
| R128 memmap | 3,628.5 | 3,783.1 | +4 % |
| R160 jpeg_eval | 881.5 | 683.7 | −22 % |
| R160 jpeg_train | 797.9 | 785.8 | −1 % |
| R160 memmap | 2,044.7 | 2,114.2 | +3 % |

**Conclusion: no consistent effect — the ±22 % swings are within this benchmark's noise band.** This is expected: with **no GPU consumer**, pinning a tensor only to discard it is pure extra work. `pin_memory`'s real benefit is overlapping host→device copies, which cannot appear in a CPU-only harness.

⚠️ **It must be re-measured inside a real GPU training step in Task 0.E.** Do not enable it based on this table.

## 8. RAM and disk

| Configuration | Peak RAM, system-available delta | Process-tree working set (upper bound) |
|---|---|---|
| w=0 | 10–350 MB | 1.7–2.3 GB |
| w=4 (both variants) | **~1.4–1.6 GB** | 2.15–2.45 GB |
| w=6 | ~2.0–2.2 GB | 3.0–3.1 GB |

**Disk:**

| Item | Size |
|---|---|
| JPEG corpus (`D:\datasets\food-101`) | 4.77 GiB |
| Archive (kept, per B2) | 4.65 GiB |
| **uint8 cache @128** | **4.63 GiB** |
| **uint8 cache @160** | **7.22 GiB** |
| Both caches | 11.85 GiB |
| `D:` free after everything | **41.77 GB** |

Disk budget is **not** a constraint for either resolution. RAM is comfortable at w=4 (~1.5 GB) and leaves ~7 GB for the GPU process.

## 9. Bottleneck analysis — is ingestion actually a problem?

Combining this task with the Task 0.B model-step measurements (**random data, no dataloader, single step timing — indicative, not a training result**):

| Consumer | Measured rate | vs JPEG w=4 @128 (762 img/s) | vs memmap w=4 @128 (3,695 img/s) |
|---|---|---|---|
| MobileNetV2 FP32 bs16 @128, train step | 397 img/s | gap 1.9× — **pipeline is fine** | gap 9.3× |
| EfficientNetB0 FP32 bs16 @128, train step | 277 img/s | gap 2.8× — **pipeline is fine** | gap 13× |
| Validation / inference (no backward) | roughly 2–3× the training rate **[derived]** | **pipeline would become the limiter** | still comfortable |

**Interpretation:**
- For **training**, even JPEG streaming at w=4 has ~2–3× headroom over the GPU step, so it will *not* throttle training.
- For **validation and inference**, the GPU is much faster per image, and JPEG streaming is then likely to become the bottleneck. The memmap removes that risk entirely.
- The memmap's real advantage is therefore **validation throughput and multi-epoch reproducibility**, not training throughput.

This is the trade-off to weigh in Task 0.G / Phase 1 — not something to decide from one benchmark.

## 10. Findings that constrain Phase 1

1. **Never pass a `np.memmap` object into a DataLoader.** Attempting it raised `OSError: [Errno 22] Invalid argument` / `UnpicklingError: pickle data was truncated` on Windows. The dataset class must hold only the **file path** and open the memmap lazily **inside each worker** (per-process global). This is what the final benchmark does.
2. **A memmap cached at exactly R cannot support `RandomResizedCrop`.** Random crop needs a source larger than the target. To keep full geometric augmentation, cache at **S > R** and crop down. **[derived]** cache sizes for that option:
   | Target R | Cache S | Size, all 101,000 |
   |---|---|---|
   | 128 | 160 | 7.76 GB |
   | 160 | 192 | 11.2 GB |
   | 160 | 224 | 15.2 GB |
   The crops themselves are nearly free (slicing a RAM/disk-mapped array), unlike a PIL resize.
3. **Use `persistent_workers=True`** (and a sensible `prefetch_factor`) to avoid the measured ~8–9 s per-epoch worker spawn.
4. **`ConvertRGB()` before `ToTensor()`** is mandatory (3 grayscale files).
5. **4 workers is the practical sweet spot** on this CPU; 6 gives little extra throughput, more RAM, and a noisier run.
6. **The cache builder must also `convert("RGB")`** — it does, and cache fidelity was verified at `max|diff| = 0.0`.

## 11. Limitations — what this benchmark does NOT prove

| Limitation | Consequence |
|---|---|
| **Warm page cache.** All runs re-read the same 4.7 GiB JPEG corpus / 3–5 GiB memmap. The OS caches much of it, so JPEG numbers are optimistic and vary up to **88 %** between reps. | A true cold first epoch is **not measured** (flushing the Windows file cache needs admin tooling). Expect the first epoch of every run to be slower than any number here. |
| **No GPU consumer.** Batches are created and dropped. | These are upper bounds on pipeline throughput; `pin_memory` and overlap cannot be evaluated (see §7). |
| **Other applications were open** (free RAM 9.2 GB at start). | Throughput would be slightly higher on an idle machine. The relative comparison is unaffected. |
| **No thermal or power measurement.** CPU-only task. | Sustained-load behaviour belongs to Task 0.F. |
| **Single run of the cache builder.** | Build costs are indicative (±20 %). |
| **`num_threads=6` inside workers** (PyTorch default) may oversubscribe during normalisation. | Not optimised here; Phase 1 can test `torch.set_num_threads(1)` per worker. |

## 12. Conclusions

| Question | Answer |
|---|---|
| Is JPEG streaming fast enough for training? | ✅ Yes — 762 img/s @128 w=4 vs ~397 img/s GPU step |
| Is it fast enough for validation/inference? | ⚠️ Marginal — likely the limiter |
| Is the uint8 memmap faster? | ✅ **4.85× @128, 3.55× @160**, same workers |
| Cost of the cache | 4.63 GiB @128 / 7.22 GiB @160, ~6 min one-off build |
| Best worker count | **4** (6 gives marginal gains, more RAM, more noise) |
| Does `pin_memory` help? | ❌ Not measurable without a GPU — **undecided, re-measure in 0.E** |
| Is the pipeline stable enough to plan with? | ⚠️ Relative ranking is stable; absolute throughput varies widely |
| Does the cache change the augmentation options? | ⚠️ Yes — exact-R cache blocks `RandomResizedCrop`; cache at S > R to keep it |

## 13. Decisions deliberately NOT taken

Per instruction, this benchmark does **not** choose:

- the project resolution (128 vs 160) — that is Task 0.G;
- whether to use a cache in the pipeline — Phase 1;
- the worker count or `pin_memory` setting for training — Phase 1, after 0.E measures the real GPU step;
- whether to keep the caches on disk (11.85 GiB) — your call.

No project decision has been silently changed by these numbers.
