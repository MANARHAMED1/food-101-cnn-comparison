# Phase 0 — Data and Hardware Inspection (CP3)

## Status
CP3 was intentionally deferred until the real target machine and dataset could be inspected. The supplied teammate audit PDF is useful evidence, but its measurements must be re-verified on the target laptop. The protocol below is defined; the actual results are pending.

## Hardware audit values reported in the PDF
Treat these as **reported audit values**, not independently verified facts:
- ASUS ROG Strix G531GT.
- Intel Core i7-9750H, 6 cores / 12 threads.
- 16 GB RAM; approximately 6.7 GB free during audit.
- NVIDIA GTX 1650 Mobile, 4,096 MiB, compute capability 7.5, no Tensor Cores.
- NVIDIA driver 512.78; audit reports CUDA 11.6 maximum.
- C: approximately 1.7 GB free; D: approximately 73.9 GB free.
- Windows 11 Home 23H2.
- Python 3.12.0; `python` on PATH may resolve to Microsoft Store stub; audit recommends `py -3.12`.
- PyTorch 2.12.1+cpu; CUDA unavailable at audit time.
- torchvision 0.27.1; TensorFlow CPU-only; no CUDA Toolkit/cuDNN; WSL2 without a Linux distribution.
All values above require verification. Do not assume the listed versions are still installed.

## Mandatory Phase 0 tasks

### A. Machine and environment inspection
Capture:
- GPU exact name, VRAM, driver, temperature, clocks and power.
- CPU model/core/thread count.
- RAM total and available.
- Disk type, free space on C: and D:.
- Windows version.
- Python executable and version.
- PyTorch/torchvision versions, CUDA availability, CUDA runtime version and GPU detection.
- Existing environments and disk usage.

Save raw command outputs to `machine_info.txt` and a human-readable summary to `HARDWARE_INSPECTION.md`.

### B. CUDA environment recovery
The audit reports a CPU-only PyTorch installation and old driver. Before changing anything:
1. Inspect currently installed driver and PyTorch wheel.
2. Check current official PyTorch installation compatibility for Windows, selected PyTorch version and CUDA wheel.
3. Present compatible options and risks.
4. Ask the PC owner for explicit approval before driver updates, uninstallations, disk cleanup or system changes.
5. Create the project venv on D: only after confirming enough free space.
6. Verify `torch.cuda.is_available()` and run a small CUDA tensor test before benchmarking.

Do not assume CUDA Toolkit or cuDNN must be installed separately; follow the official PyTorch binary installation requirements for the chosen configuration. Do not use an unverified driver threshold or wheel compatibility claim.

### C. Dataset integrity and EDA
Inspect actual extracted Food-101 directory:
- 101 expected classes and class counts.
- Missing files, unreadable/corrupted images, duplicate paths.
- Width, height, aspect ratio, minimum/maximum dimensions.
- Representative visual samples.
- Label mapping and official train/test structure.
- Confirm the split manifest has exact counts and no overlap.

Produce `DATASET_INSPECTION.md` and dimension audit CSV. Do not claim the paper provides an aspect-ratio distribution.

### D. Data ingestion benchmark
Compare at least:
- JPEG streaming through a PyTorch DataLoader with a measured number of workers.
- uint8 memmap/cache option, if storage and implementation permit.
Measure images/second, RAM, disk usage, startup time and end-to-end training throughput. Choose only after measurement. The dataset must remain outside Git.

### E. GPU benchmark B1–B8
Run synthetic GPU benchmarks only after CUDA is functional. Use warmup, synchronize before/after timing, measure repeated iterations, reset peak memory stats, and record:
- images/sec;
- peak allocated and reserved VRAM;
- OOM status;
- temperature, clock, power and utilization;
- FP32 versus AMP where applicable.
Synthetic benchmarks measure model compute/memory behavior; they do not replace a real-data pipeline pilot.

Provisional B1–B8 matrix from project planning:
- B1 MobileNetV2 scratch, 128, batch 32, FP32/AMP.
- B2 MobileNetV2 scratch, 128, batch 64, best feasible precision.
- B3 MobileNetV2 scratch, 160, batch 32, FP32/AMP.
- B4 EfficientNetB0 fine-tune, 128, batch 16 and 32, FP32/AMP.
- B5 EfficientNetB0 fine-tune, 160, batch 16 and 32, FP32/AMP.
- B6 EfficientNetB0 frozen, 128 and 160, batch 64, best feasible precision.
- B7 MobileNetV2 frozen, 128 and 160, batch 64, best feasible precision.
- B8 E1 Custom CNN, 128, batch 64, best feasible precision.
Adapt batch sizes only when OOM or benchmark evidence requires it; record every adaptation.

### F. Thermal stability
Run a sustained representative full-backbone training workload (E6 is the intended worst-case candidate) for approximately 15–20 minutes if feasible. Log temperature, clocks, power, utilization and throughput. Compare early and late throughput to detect throttling. Stop if unsafe temperatures or instability occur.

### G. Resolution and image geometry decision
Compare 128, 160 and, if feasible, 224 on the target GPU. Select a common resolution for the main controlled comparisons. Decide crop/resize/letterbox after inspecting aspect ratios and visual distortion. Any 224-only pretrained supplementary experiment must be reported separately.

## Phase 0 deliverables
- `HARDWARE_INSPECTION.md`
- `DATASET_INSPECTION.md`
- `GPU_PERFORMANCE_REPORT.md`
- `DATA_INGESTION.md`
- `PHASE0_REPORT.md`
- machine-info raw logs, benchmark CSVs and dataset dimension CSV.

No full training until Phase 0 results are reviewed and the user approves the resulting resolution, geometry, data-loading method, batch sizes and precision mode.
