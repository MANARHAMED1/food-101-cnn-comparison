# CHANGE_LOG.md

Chronological record of environment and project-state changes, with the approval that authorised each one.
Purpose: Phase 0 must be able to distinguish **measured facts** from **state that was already modified** before the formal phase start.

Legend: 👤 = owner action · 🤖 = agent action · ✅ approved by owner · ⛔ not authorised

---

## 2026-11-16

| Time | Actor | Action | Authorisation | Result |
|---|---|---|---|---|
| ~20:12 | 🤖 | Read-only hardware/software audit (no writes) | Owner request | Audit report produced |
| ~20:32 | 🤖 | Created `reports/food101_audit_report.html` + `Food101_Hardware_Feasibility_Audit.pdf` | ✅ explicit request ("give me all this in file pdf") | Report artefacts on `D:` |
| ~21:20 | 👤 | Freed space on `C:` (method not specified by owner) | Owner action | `C:` 1.7 GB → 22.92 GB free |
| ~21:31 | 🤖 | Created project venv `D:\projet_dl\.venv` (Python 3.12.0) | ✅ "ok do that" | 4.17 GB on `D:` |
| ~21:35 | 🤖 | Installed `torch 2.12.1+cu126`, `torchvision 0.27.1+cu126` into the venv | ✅ same approval | Installed; **CUDA unusable** (driver 512.78 = CUDA 11.6 < required by cu126) |
| ~21:33 | 🤖 | Started Food-101 download to `D:\datasets\` | ✅ "install the dataset" | In progress |

## 2026-11-17

| Time | Actor | Action | Authorisation | Result |
|---|---|---|---|---|
| ~15:43 | 👤 | Added `food101_claude_code_handoff/` (11 `.md` documents) | Owner action | Primary source of truth for design |
| (session) | 🤖 | Read all 11 documents; cross-checked consistency | ✅ request | Document audit reported; **no file modified** |
| (session) | 🤖 | Download resumed automatically after a connection reset | ✅ previously authorised | **Complete: 4,996,278,331 B — byte-exact match with server `Content-Length`** |
| (session) | 🤖 | Created `docs/` and `docs/machine_info.txt`, `docs/HARDWARE_INSPECTION.md` | ✅ D3 approved ("store all Phase 0 reports in `D:\projet_dl\docs\`") | Task 0.A deliverables written |
| ~16:05 | 🤖 | Captured `docs/env_before_cu118.txt` (`pip freeze` + torch detail) | ✅ Task 0.B approved | Pre-change snapshot saved |
| ~16:07 | 🤖 | **`pip install torch==2.7.1+cu118 torchvision==0.22.1+cu118`** into `D:\projet_dl\.venv` only; TMP/TEMP and pip cache redirected to `D:` | ✅ Task 0.B approved (D1) | Replaced `2.12.1+cu126` / `0.27.1+cu126`. Download 2817.2 MB @ 3.2 MB/s (9:12) + 5.5 MB. **No other package touched.** |
| ~16:15 | 🤖 | Ran `.tmp/cuda_test.py` (10 CUDA/cuDNN tests) | ✅ Task 0.B approved | **CUDA available = True**, cuDNN 90100, all kernels PASS → `docs/cuda_test_output.txt` |
| ~16:17 | 🤖 | Ran `.tmp/amp_check.py` (AMP vs FP32; MobileNetV2 + EfficientNetB0; bs 8/16 @128) | ✅ Task 0.B approved | **AMP 0.71–0.82× FP32 speed, 0.55–0.63× VRAM** (supplementary) |
| ~16:20 | 🤖 | Re-encoded `cuda_test_output.txt` UTF-16 → UTF-8 | artefact hygiene | Content unchanged |
| ~16:22 | 🤖 | Captured `docs/env_after_cu118.txt` | ✅ Task 0.B approved | Post-change inventory |
| ~16:30 | 🤖 | Created `docs/CUDA_RECOVERY.md` | ✅ Task 0.B approved | Task 0.B deliverable |
| ~17:05 | 🤖 | `tar -tzf` listing of the archive (**read-only**) → `.tmp/archive_listing.txt` | ✅ Task 0.C approved (B1) | 101,112 entries, exit 0, **structure validated before extraction** |
| ~17:10 | 🤖 | **Extracted** `D:\datasets\food-101` (`tar -xzf ... -C D:\datasets`) | ✅ Task 0.C approved (B1) | 71.8 s, 101,008 files, 4.769 GiB. Archive **kept intact** (B2) |
| ~17:12 | 🤖 | Full decode scan of 101,000 JPEGs (10 processes) | ✅ Task 0.C approved | **0 corrupt / 101,000**; 646 img/s; → `docs/dataset_dimensions.csv` |
| ~17:20 | 🤖 | Metadata + split construction + leakage checks | ✅ Task 0.C approved | 68,175 / 7,575 / 25,250, seed 42; all 7 checks PASS → `docs/splits.csv` |
| ~17:25 | 🤖 | Determinism re-check (independent regeneration) | ✅ Task 0.C approved | Identical, sha256 `3897ff22…8fe2` |
| ~17:30 | 🤖 | `docs/DATASET_INSPECTION.md`, `dataset_stats.txt`, `dataset_corrupt.txt`, `dataset_samples.png` | ✅ Task 0.C approved (B3) | Task 0.C deliverables |
| ~17:55 | 🤖 | Built uint8 memmap caches `D:\datasets\food-101-cache\R{128,160}` | ✅ Task 0.D approved | 11.85 GiB, 374.9 s, **0 failures**; measured == predicted size |
| ~18:05 | 🤖 | Ingestion sweep: 3 variants × 2 resolutions × 4 worker counts × 2 reps (60 runs) | ✅ Task 0.D approved | → `docs/ingest_bench.csv`; a real bug surfaced (memmap pickling) |
| ~18:40 | 🤖 | Controlled confirmation: spawn isolation + 3 interleaved reps (18 runs) | ✅ Task 0.D approved | → `docs/ingest_confirm.csv` |
| ~18:55 | 🤖 | Created `docs/DATA_INGESTION.md` | ✅ Task 0.D approved | Task 0.D deliverable |
| ~19:20 | 🤖 | Smoke test: param counts on instantiated models | ✅ Task 0.E approved | **E1 1,199,173 · MNv2 2,353,253 · EffNetB0 4,136,929 — exact match with CP4** |
| ~19:25 | 🤖 | B1–B8 synthetic matrix + supplementary 224 (27 cases, FP32/AMP) | ✅ Task 0.E approved | **0 OOM**; AMP slower in 13/13 pairs → `docs/gpu_bench.csv` |
| ~19:32 | 🤖 | Batch feasibility probes (3 OOM caught) | ✅ Task 0.E approved | OOM at MNv2 R128 bs160, R160 bs96, R224 bs48 |
| ~19:36 | 🤖 | Corrected probes (fixed free-VRAM ordering bug) | ✅ Task 0.E approved | → `docs/gpu_batch_probe2.csv`; supersedes 3 `SKIP_LOW_FREE` rows |
| ~19:40 | 🤖 | Throughput-vs-batch curves (6 shapes, 23 points) | ✅ Task 0.E approved | → `docs/gpu_batch_curve.csv`; saturation at bs64/bs32 |
| ~19:45 | 🤖 | Real-data end-to-end (memmap vs JPEG) + pin/non_blocking (2 reps) | ✅ Task 0.E approved | → `docs/gpu_pin_nb.csv`; **pin+non_blocking = +5.2 %** |
| ~19:55 | 🤖 | Created `docs/GPU_PERFORMANCE_REPORT.md` | ✅ Task 0.E approved | Task 0.E deliverable |
| ~20:00 | 🤖 | Task 0.F attempt 1 launched (EffNetB0 FT, 160 px, bs32, FP32) | ✅ Task 0.F authorised | **ABORTED pre-flight** — laptop on battery (`PowerOnline=False`); GPU capped at 30.8 W / 55 °C, 112.3 img/s (0.53×). No thermal result claimed |
| ~20:05 | 🤖 | Added AC pre-flight guard; fixed 64-bit `GetCurrentProcess` handle in RSS probe | measurement integrity | Harness now refuses to measure off AC power; process RAM correctly reported |
| ~20:07 | 🤖 | Task 0.F attempt 2 — 18 min sustained load on verified AC power | ✅ Task 0.F re-authorised after AC connection | **36/36 windows, 7,064 iters, 1,089 s, mean 207.52 img/s, 0 OOM, 0 errors** |
| ~20:26 | 🤖 | Copied raw run data → `docs/sustain_attempt2_ac_{windows,samples,gpu_mem}.csv` (sha256 recorded) | ✅ Task 0.F | Preserved record; the fixed-name `sustain_*.csv` remain harness working copies |
| ~20:30 | 🤖 | Created `docs/GPU_STABILITY_REPORT.md` (Task 0.F report) and `docs/sustain_attempt1_summary.txt` | ✅ Task 0.F | Report at `D:\projet_dl\docs\GPU_STABILITY_REPORT.md`. Attempt 1 raw CSVs were overwritten by later runs sharing the same filenames; surviving console figures preserved and labelled as a reconstruction — **not raw data** |
| ~20:45 | 🤖 | Corrected `docs/GPU_STABILITY_REPORT.md` per owner review — **no rerun, no config change** | Owner review of Task 0.F | 5 clarifications applied: flag denominator (1,079 measure-phase, 58 cooldown samples excluded and justified); epoch arithmetic (steady-state 205.84 img/s → **331.2 s** is the planning figure; 328.5 s was the whole-run mean); shared-memory claim weakened to "no significant increase observed" + post-hoc context probe (55.6 MiB at both 2 MiB and 1,652 MiB reserved); thermal conclusion explicitly labelled interpretation, not proven causality; attempt-1 overwrite disclosure retained |

---

## Decisions recorded

| ID | Decision | Value | Date |
|---|---|---|---|
| CP1 | Framework / environment | PyTorch, native Windows, GTX 1650 laptop | validated upstream (handoff) |
| D1 | CUDA recovery path | **`torch 2.7.1+cu118` + `torchvision 0.22.1+cu118`; NVIDIA driver 512.78 NOT modified** | 2026-11-17 |
| D2 | Dataset download | Complete, no further action | 2026-11-17 |
| D3 | Phase 0 report location | `D:\projet_dl\docs\`; `food101_claude_code_handoff` stays **read-only** | 2026-11-17 |
| D4 | Resolution benchmarking | Measure **128, 160, 224**; **224 = supplementary only**; main matrix commits to **128 or 160** | 2026-11-17 |

## Explicitly NOT done

| Item | Status |
|---|---|
| Extraction of `food-101.tar.gz` | ✅ **done in Task 0.C** (approved) → `D:\datasets\food-101` |
| Deletion of `food-101.tar.gz` | ⛔ **forbidden by B2** — archive kept, 4,996,278,331 B |
| Installation of `torch 2.7.1+cu118` | ✅ **done in Task 0.B** (approved) |
| Installation of the 11 science/UI libraries | ⛔ pending Phase 1 |
| Creation of project source tree (`src/`, `configs/`, `tests/`) | ⛔ pending Phase 1 |
| Any GPU benchmark (B1–B8), thermal run, or training | ⛔ pending Task E/F (the AMP sanity check is preliminary only) |
| Modification of any handoff `.md` document | ⛔ none |
| NVIDIA driver change | ⛔ excluded by D1 — verified still 512.78 |
| Python version change | ⛔ none — still 3.12.0 |
| Deletion of original data | ⛔ none |

## State snapshot after Task 0.B

| Item | Value |
|---|---|
| `C:` free | 20.82 GB |
| `D:` free | 58.71 GB (was 62.48 — wheel + cache + install) |
| Dataset archive | `D:\datasets\food-101.tar.gz` — 4,996,278,331 B (4.653 GiB) |
| Dataset extracted | no |
| venv | `D:\projet_dl\.venv` — Python 3.12.0, **torch 2.7.1+cu118**, torchvision 0.22.1+cu118, **CUDA available: True** |
| venv size | 5.31 GB (was 4.17 GB) |
| NVIDIA driver | **512.78 — unchanged** |
| `docs/` | `machine_info.txt`, `HARDWARE_INSPECTION.md`, `CHANGE_LOG.md`, `env_before_cu118.txt`, `cuda_test_output.txt`, `env_after_cu118.txt`, `CUDA_RECOVERY.md` |

## State snapshot after Task 0.C

| Item | Value |
|---|---|
| `C:` free | 20.84 GB (untouched) |
| `D:` free | **53.63 GB** (was 58.71 — extraction cost 5.08 GB) |
| Dataset archive | `D:\datasets\food-101.tar.gz` — 4,996,278,331 B, **kept intact (B2)** |
| Dataset extracted | **yes** — `D:\datasets\food-101`, 101,008 files, 4.769 GiB |
| Classes / images | **101 / 101,000**, exactly 1,000 per class |
| Corrupt images | **0** |
| Split | train 68,175 · val 7,575 · test 25,250 (official, untouched) · seed 42 |
| `splits.csv` sha256 | `3897ff22099fe5ec2af5dbaa47263574f2119727cb19029c4dd4b0517b288fe2` |
| venv | `D:\projet_dl\.venv` — Python 3.12.0, **torch 2.7.1+cu118**, torchvision 0.22.1+cu118, **CUDA available: True** |
| NVIDIA driver | **512.78 — unchanged** |
| `docs/` | 12 artefacts: `machine_info.txt`, `HARDWARE_INSPECTION.md`, `CHANGE_LOG.md`, `env_before_cu118.txt`, `cuda_test_output.txt`, `env_after_cu118.txt`, `CUDA_RECOVERY.md`, `DATASET_INSPECTION.md`, `dataset_dimensions.csv`, `dataset_corrupt.txt`, `dataset_stats.txt`, `splits.csv`, `dataset_samples.png` |

---

## 2026-11-17 — Phase 1 owner decisions and verification fixes

All entries below were authorised by the owner in the D-Q1…D-Q6 decision message
of 2026-11-17. No protected Task 0.E/0.F artefact, dataset file, split file or
handoff document was modified.

| ID | Change | Authorisation | Result |
|---|---|---|---|
| D-Q1 | Six-experiment design kept; **L3 only** for E4/E6 (`features[0:19]` / `features[0:9]`, i.e. "Full model"); L1/L2 remain implemented but are not official | ✅ explicit | `OFFICIAL_CONFIGS` / `OFFICIAL_SIGNATURES` in `config.py`; `train.py` refuses non-official configs with exit 5 |
| D-Q2 | No label-smoothing 0.0 vs 0.1 screen | ✅ explicit | Scope unchanged (label smoothing remains 0.0) |
| D-Q3 | `--resume` reuses the existing run directory and restores full state | ✅ explicit | `train.py` derives the run dir from `<run>/checkpoints/last.pt`; appends `train.log` and `metrics.csv`; never rewrites `config_resolved.json` / `model.json` |
| D-Q4 | Colour jitter brightness 0.2, contrast 0.2, saturation 0.2, hue 0.02 | ✅ explicit | Values centralised in `APPROVED["color_jitter"]` and enforced by `validate_config` |
| D-Q5 | **Documentation correction:** `docs/PHASE0_REVIEW.md` §7.C eval resize **146 → 147 px** (`ceil(128/0.875) = 147`) | ✅ explicit | Corrected; this line is the only Phase 0 text changed |
| D-Q6 | AC power; monitor temperature / utilisation / memory; **94 °C stop threshold**; stop and report instability; do not change driver/CUDA/PyTorch/power settings | ✅ explicit | `src/food101/utils/thermal.py`, in-loop guard (exit 4), `scripts/monitor_gpu.py` |

### Defects found and fixed during D-Q3/D-Q6 verification

| Defect | Effect | Fix |
|---|---|---|
| Train-loader generator state (a ByteTensor) was written into the JSON sidecar, which stringified it | `--resume` crashed with `TypeError` | State moved into the `.pt` payload (`train_loader_generator`); sidecar stays JSON-scalar only |
| `map_location="cuda"` moved the RNG ByteTensors to the GPU; `set_state` / `set_rng_state` require CPU byte tensors, and the failure was silently swallowed | RNG was not actually restored on CUDA resumes | `_restore_rng` CPU-casts state tensors and now prints a warning instead of hiding failures |
| Thermal pre-flight check ran outside the `try` that maps `ThermalStop` to exit 4 | An already-hot GPU produced a traceback instead of a clean refusal | Pre-flight wrapped; writes `thermal_stop.json` and returns exit 4 |

### Known, measured limitation (not a defect)

With the approved `persistent_workers=True`, PyTorch does **not** re-seed
map-style dataset workers when an epoch iterator is recreated. A resumed run
therefore sees the same sample order but a different augmentation RNG stream
than an uninterrupted run. Measured on the E1 smoke protocol (512 train / 128
val, 2 epochs): resumed vs continuous `max|dW| = 6.46e-01`, versus a
continuous-vs-continuous baseline of `max|dW| = 6.99e-02` (cuDNN is
non-deterministic in the approved configuration). `persistent_workers=False`
removes the augmentation divergence at the cost of one worker-pool spawn per
epoch; it is **not** enabled without owner approval.

## 2026-11-18 - RAM/disk monitoring added for the real training block

Owner requirement for the six real runs: monitor GPU temperature, VRAM, **RAM
and free disk space** throughout training, keeping the 94 degC stop threshold.

| Change | Authorisation | Result |
|---|---|---|
| `query_system()` in `src/food101/utils/thermal.py` | owner instruction (2026-11-18) | Stdlib-only RAM (`GlobalMemoryStatusEx`, `os.sysconf` fallback) and disk (`shutil.disk_usage`) sample in GiB; no packages installed, no system setting changed |
| `metrics.csv` gains `ram_used_gib`, `ram_total_gib`, `disk_free_gib` | owner instruction (2026-11-18) | Appended after the existing GPU columns; `S19` requires a subset of fields, so the dashboard contract is unchanged. Runs started before this change (E1) keep their existing header and simply omit the new columns |
| `scripts/monitor_gpu.py` gains RAM/disk columns and `--disk-path` / `--min-disk-gib` | owner instruction (2026-11-18) | Independent 1 Hz record now covers GPU + RAM + disk; warns once below 5 GiB free |
| `train.log` per-epoch line prints RAM and free disk | owner instruction (2026-11-18) | Visible during the run, not only after it |

Verified before use: `py_compile` clean, `query_system()` returns plausible
values (15.85 GiB total RAM, 33.8 GiB free on D:), monitor writes the new
columns. A 3600 s standalone monitor was started mid-E1 so the last E1 epochs
also carry RAM/disk evidence (`outputs/runs/E1_..._b441dc05/monitor_system.csv`).

## 2026-11-30 - Complete project documentation set

Documentation-only change. No Python source, YAML config, checkpoint, dataset,
`outputs/` artefact or benchmark result was modified. No training was run. The
five files below were written from the implementation and the recorded
artefacts, not from earlier summaries; where an earlier report was wrong, the
correction in `docs/ERRATA.md` was used.

| File | Content |
|---|---|
| `docs/PROJECT_COMPLETE_DOCUMENTATION.md` | 13-chapter main report: overview, dataset/preprocessing, architectures, DL foundations, six experiments, training lifecycle, Phase 0 benchmarking, execution, testing, results, reproducibility/troubleshooting, file inventory, glossary/learning guide |
| `docs/PROJECT_DIRECTORY_MAP.md` | Every committed file by area, local-only artefacts, run inventory, evidence map and integrity rules |
| `docs/EXECUTION_GUIDE.md` | Verified PowerShell commands and argument tables for train, evaluate, queue, monitor, verification, dashboard and tests |
| `docs/DEEP_LEARNING_GLOSSARY.md` | Plain-language definitions with project examples, formula sheet, five-week learning path and self-test |
| `docs/PROJECT_ARCHITECTURE.md` | Mermaid diagrams for system context, layers, data path, training/resume sequences, run lifecycle, evaluation, queue, dashboard and runtime topology |

Evidence used and cross-checked:

- source: `src/food101/**`, `scripts/**`, `dashboard/**`;
- configs: all ten `configs/*.yaml`;
- results: `outputs/runs/*/summary.json`, `metrics.csv`, `model.json`,
  `outputs/eval/test/*/eval_test.json`;
- reports and CSVs: `docs/FINAL_EVALUATION_REPORT.md`,
  `docs/SCIENTIFIC_AUDIT_REPORT.md`, `docs/QUEUE_FINAL_REPORT.json`,
  `docs/PHASE0_REVIEW.md`, `docs/GPU_PERFORMANCE_REPORT.md`,
  `docs/GPU_STABILITY_REPORT.md`, `docs/DATASET_INSPECTION.md`,
  `docs/HARDWARE_INSPECTION.md`, `docs/ERRATA.md`.

Corrections made while cross-checking:

| Claim checked | Recorded value used |
|---|---|
| E1 peak reserved VRAM | 1,054 MiB (not 1,812 MiB; 1,812 MiB is E2/E4) |
| E3 epoch 23 duration | 10,044 s (metrics.csv), not 10,035 s |
| Total training time, all six runs | 41,021.0 s (11 h 23 m 41 s); the E2-E6 queue alone is 32,279.4 s (8 h 58 m) |
| E1 `metrics.csv` columns | E1 has no RAM/disk columns at all; later runs do |
