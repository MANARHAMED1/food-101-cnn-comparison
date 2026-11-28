# CUDA_RECOVERY.md

**Phase 0 · Task 0.B — CUDA recovery and empirical validation**

Project: Food-101 Image Classification (PyTorch)
Machine: ASUS ROG Strix G531GT (GTX 1650 mobile, 4096 MiB, CC 7.5)
Executed: 2026-11-17
Decision applied: **D1 — install `torch 2.7.1+cu118` + `torchvision 0.22.1+cu118`; NVIDIA driver 512.78 NOT modified; Python 3.12.0 NOT modified.**

Raw captured output: [`cuda_test_output.txt`](cuda_test_output.txt)
Environment before: [`env_before_cu118.txt`](env_before_cu118.txt) · after: [`env_after_cu118.txt`](env_after_cu118.txt)

> Everything below is a measurement or a command that was actually executed. Anything derived rather than measured is labelled **[derived]**.

---

## 1. Objective

Before any benchmark or training could be trusted, we had to prove that the GPU is genuinely usable. At the end of Task 0.A the state was:

| Item | Before | Meaning |
|---|---|---|
| `torch.__version__` | `2.12.1+cu126` | wheel compiled against the CUDA 12.6 runtime |
| `torch.version.cuda` | `12.6` | — |
| `torch.cuda.is_available()` | **`False`** | GPU unusable |
| Emitted warning | `NVIDIA driver on your system is too old (found version 11060). Please update your GPU driver...` | driver 512.78 exposes **CUDA 11.6**; CUDA 12.x applications are rejected |

So the venv could not touch the GPU at all. Task 0.B had to (a) restore GPU access **without touching the driver**, and (b) prove it with real kernels, not version strings.

## 2. Compatibility analysis that justified D1 (read-only, pre-install)

| Question | Finding | Evidence |
|---|---|---|
| What CUDA runtime can driver 512.78 run? | CUDA **11.6** | `nvidia-smi` "CUDA Version: 11.6"; the runtime's own error message confirmed `found version 11060` |
| Is there a Python 3.12 wheel for `torch 2.7.1+cu118`? | Yes — `torch-2.7.1%2Bcu118-cp312-cp312-win_amd64.whl`, uploaded 2025-06-03 | index listing of `download.pytorch.org/whl/cu118/torch/` |
| Matching torchvision? | Yes — `torchvision-0.22.1%2Bcu118-cp312-cp312-win_amd64.whl`, uploaded 2025-06-03 | index listing of `.../whl/cu118/torchvision/` |
| Is 2.7.1 ↔ 0.22.1 the official pair? | Yes | PyTorch release compatibility table |
| Does a CUDA 11.8 app run on an 11.6 driver? | **Not guaranteed by documentation.** CUDA minor-version compatibility (11.x) permits it, but it must be *proven by execution* | → §5 below |

**Conclusion of the analysis:** the `cu118` path was the only option that keeps both the driver and Python frozen. It was therefore executed, and the GPU was then exercised with real work.

## 3. Commands executed

### 3.1 Inspection (read-only)

```powershell
# Capture inventory BEFORE any change
& "D:\projet_dl\.venv\Scripts\python.exe" -m pip freeze
& "D:\projet_dl\.venv\Scripts\python.exe" -c "import torch, torchvision; print(torch.__version__, torch.version.cuda, torch.cuda.is_available())"
```
→ `docs/env_before_cu118.txt`

### 3.2 Modification (the only one performed — inside the venv only)

```powershell
$env:TMP  = "D:\projet_dl\.tmp"       # keep temp off C:
$env:TEMP = "D:\projet_dl\.tmp"
& "D:\projet_dl\.venv\Scripts\python.exe" -m pip install `
    "torch==2.7.1+cu118" "torchvision==0.22.1+cu118" `
    --index-url https://download.pytorch.org/whl/cu118 `
    --cache-dir "D:\projet_dl\.pip-cache"
```

What this does: downloads the two wheels from the official PyTorch CUDA 11.8 index and replaces the cu126 builds **inside `D:\projet_dl\.venv` only**. Nothing system-wide, no driver, no registry, no PATH change. `--cache-dir` sends the 2.8 GB wheel to `D:` so `C:` (20.8 GB free) is untouched.

Install log (verbatim, trimmed):

```
Downloading torch-2.7.1%2Bcu118-cp312-cp312-win_amd64.whl (2817.2 MB)
   ---------------------------------------- 2.8/2.8 GB 3.2 MB/s  0:09:12
Downloading torchvision-0.22.1%2Bcu118-cp312-cp312-win_amd64.whl (5.5 MB)
   ---------------------------------------- 5.5/5.5 MB 4.9 MB/s  0:00:01
Installing collected packages: torch, torchvision
  Attempting uninstall: torch
    Found existing installation: torch 2.12.1+cu126
    Uninstalling torch-2.12.1+cu126: Successfully uninstalled
  Attempting uninstall: torchvision
    Found existing installation: torchvision 0.27.1+cu126
    Uninstalling torchvision-0.27.1+cu126: Successfully uninstalled
Successfully installed torch-2.7.1+cu118 torchvision-0.22.1+cu118
```

### 3.3 Validation

```powershell
& "D:\projet_dl\.venv\Scripts\python.exe" "D:\projet_dl\.tmp\cuda_test.py"
& "D:\projet_dl\.venv\Scripts\python.exe" "D:\projet_dl\.tmp\amp_check.py"   # supplementary
```
→ `docs/cuda_test_output.txt` (UTF-8, 77 lines)

## 4. Environment diff (measured)

| Package | Before | After |
|---|---|---|
| `torch` | `2.12.1+cu126` | **`2.7.1+cu118`** |
| `torchvision` | `0.27.1+cu126` | **`0.22.1+cu118`** |
| `filelock`, `fsspec`, `Jinja2`, `networkx`, `sympy`, `typing_extensions` | 4.2.4 / 2026.9.0 / 3.1.6 / 3.7 / 1.14.0 / 4.16.0 | **identical — no collateral upgrades** |

| System item | Before | After | Status |
|---|---|---|---|
| NVIDIA driver | 512.78 | **512.78** | ✅ unchanged (D1) |
| GPU / VRAM / CC | GTX 1650 / 4096 MiB / 7.5 | same | ✅ unchanged |
| Python (venv) | 3.12.0 | **3.12.0** | ✅ unchanged |
| venv size | 4.17 GB | **5.31 GB** | +1.14 GB |
| `D:` free | 62.48 GB | **58.71 GB** | −3.77 GB (wheel + cache + install) |
| `C:` free | 20.82 GB | **20.82 GB** | ✅ untouched |

## 5. Empirical results — is CUDA actually working?

### 5.1 Versions and runtime

```
python           : 3.12.0 | Windows-11-10.0.22631-SP0
torch            : 2.7.1+cu118
torchvision      : 0.22.1+cu118
torch.version.cuda: 11.8
cudnn version    : 90100          (cuDNN 9.1.0)
cudnn enabled    : True
cuda available   : True           ← was False
device count     : 1
```

**Answer to the open question in §2: a CUDA 11.8 binary runs correctly on driver 512.78 (CUDA 11.6).** This is now a measured fact on this machine, not an assumption.

### 5.2 Device properties

```
name              : NVIDIA GeForce GTX 1650
compute capability: 7.5
total memory      : 4096 MiB
multi-processors  : 16
L2 cache          : 1.0 MiB
```

### 5.3 Real kernels

| # | Test | Result | Verdict |
|---|---|---|---|
| 3 | Element-wise kernel on 1,000,000 floats, `synchronize()`, value check | `c[0] = 1.0` exactly as expected | ✅ **PASS** |
| 4 | 256×256 matmul GPU vs CPU, max abs diff | `4.196e-05`, `allclose(1e-4) = True` | ✅ numerics correct |
| 7 | cuDNN `Conv2d(3→32, 3×3)` on `(8,3,128,128)` | 0.52 ms/iter, output finite, shape `(8,32,128,128)` | ✅ **cuDNN working** |
| 9 | Forward + `CrossEntropyLoss` + `backward()` | loss finite, grads exist, grads finite, mean\|grad\| 0.00897 | ✅ **training loop viable** |
| 10 | Memory | peak 493 MiB allocated / 522 MiB reserved | ✅ sane, no leak |

So: allocation, arithmetic, convolution through cuDNN, backpropagation, and synchronization all work. **The GPU is genuine, not a fallback to CPU.**

### 5.4 Timing sanity

| Measurement | Value | Interpretation |
|---|---|---|
| FP32 matmul, 4096³, 10 iters | **80.47 ms → 1707.9 GFLOPS** | Plausible for a 50 W mobile TU117. GTX 1650 mobile's *theoretical* FP32 peak is ≈4.1 TFLOPS; 1.7 TFLOPS ≈ 42 % of peak. **[derived]** A large matmul is not the ideal workload for this chip (small L2 = 1 MiB), so this is a floor, not a ceiling. |
| cuDNN conv, `(8,3,128,128)` | 0.52 ms → 15,382 img/s | This is *one conv layer only*, not a model — quoted only to prove cuDNN dispatches to the GPU. |
| H2D copy, 256 MiB pageable | **1.63 GiB/s** | Low. Expected for **pageable** memory; pinned memory typically 3–5× faster on this class of GPU. **[derived]** → `pin_memory=True` must be evaluated in Task 0.D. |
| D2H copy, 256 MiB pageable | **4.01 GiB/s** | Consistent with PCIe 3.0 ×16 behaviour. |

### 5.5 AMP (fp16) — the important negative result

**Matmul, 4096³:**

| Precision | Time | GFLOPS | Speed vs FP32 |
|---|---|---|---|
| FP32 | 80.47 ms | 1707.9 | 1.00× |
| AMP fp16 | **328.81 ms** | 418.0 | **0.24×** |

**Real architectures, full train step (forward + backward + AdamW), random weights, bs 8/16 @ 128 px:**

| Model | Batch | FP32 ms/step | AMP ms/step | FP32 img/s | AMP img/s | **Speed ratio** | FP32 peak VRAM | AMP peak VRAM | **VRAM ratio** |
|---|---|---|---|---|---|---|---|---|---|
| MobileNetV2 | 8 | 30.1 | 36.8 | 266.1 | 217.4 | **0.82×** | 256 MiB | 151 MiB | 0.59× |
| MobileNetV2 | 16 | 40.3 | 57.1 | 397.0 | 280.3 | **0.71×** | 460 MiB | 252 MiB | 0.55× |
| EfficientNetB0 | 8 | 44.0 | 54.2 | 181.8 | 147.6 | **0.81×** | 304 MiB | 192 MiB | 0.63× |
| EfficientNetB0 | 16 | 57.7 | 78.7 | 277.4 | 203.3 | **0.73×** | 536 MiB | 311 MiB | 0.58× |

**Conclusion — AMP on this GPU:**
- **Speed: consistently and clearly slower (0.71–0.82×, i.e. 18–30 % throughput lost).** The cause is structural: TU117 has **no Tensor Cores**, so fp16 gets no matrix-multiply acceleration and pays the fp32↔fp16 cast overhead instead. This matches CP6/G6.7's warning not to assume AMP acceleration.
- **Memory: consistently ~40–45 % lower peak VRAM.** This is real and usable.

Therefore **AMP is a memory tool on this machine, never a speed tool.** Whether it is worth using depends purely on whether it lets us raise the batch size enough to compensate — that is exactly what Task 0.E (B1–B8) must measure, and it cannot be decided from these numbers.

⚠️ **Caveat:** these were random weights, random data, no `GradScaler`, and only 3 warmup + 8 timed iterations. They are **sanity/preliminary**, not the official benchmark. The B1–B8 matrix (Task 0.E) is the authority.

## 6. Errors encountered

| Error | Where | Resolution |
|---|---|---|
| `NVIDIA driver on your system is too old (found version 11060)` | pre-existing, on every torch import with `cu126` | fixed by the cu118 wheel (this section) |
| `curl: (56) Recv failure: Connection was reset` | dataset download, earlier | **unrelated to Task 0.B**; resumed automatically, archive already verified byte-exact |
| `docs/cuda_test_output.txt` written as UTF-16 with BOM by PowerShell `Tee-Object` | artefact hygiene | re-encoded to UTF-8 so the file is readable by tools/editors; content unchanged |

No install error, no missing dependency, no OOM, no `cudaError`.

## 7. Behavioural consequences that the code must respect

Discovered during this task and binding for Phase 1+:

1. **`torch 2.7.1` changed `torch.load`.** It defaults to `weights_only=True`. Consequently checkpoints will be saved as **`state_dict` + a separate JSON metadata file** — never as a pickled whole model. This also matches the handoff's resume-state requirement.
2. **`torch.cuda.amp.autocast` / `GradScaler` are deprecated in 2.7.** Use `torch.amp.autocast('cuda')` and `torch.amp.GradScaler('cuda')`. Already used in the test scripts.
3. **`torch.backends.cudnn.benchmark` defaults to `False`.** With fixed 128/160 px inputs, enabling it is likely a free win; it must be measured in Task 0.E, not assumed. **[derived]**
4. **`matmul.allow_tf32 = False`, `cudnn.allow_tf32 = True`** (2.7 defaults). TF32 exists on Ampere+; CC 7.5 ignores it, so FP32 convs run in true FP32. No action needed.
5. **Pageable transfers are slow (1.63 GiB/s).** `pin_memory=True` + `non_blocking=True` must be part of the Task 0.D comparison.

## 8. Conclusions

| Question | Answer |
|---|---|
| Is the GPU usable now? | ✅ **Yes — proven by real kernels, not by version strings.** |
| Did we keep the driver? | ✅ **Yes, 512.78 unchanged.** |
| Did we keep Python? | ✅ **Yes, 3.12.0 unchanged.** |
| Is `cu118` on a CUDA 11.6 driver safe? | ✅ **Empirically yes on this machine** (element-wise, matmul, cuDNN conv, backward all correct). |
| Should AMP be used for speed? | ❌ **No — 18–30 % slower.** |
| Should AMP be used for memory? | ⚠️ **Only if Task 0.E shows the extra batch size pays for the lost throughput.** |
| Does this unblock Task 0.C? | Yes, technically — but 0.C stays **gated on owner approval**. |

## 9. Not yet measured (deferred, by design)

| Item | Task |
|---|---|
| Real per-step throughput / VRAM on the B1–B8 matrix | 0.E |
| Actual OOM thresholds per resolution × batch | 0.E |
| `cudnn.benchmark` on/off impact | 0.E |
| Sustained-load temperature, clocks, power, throttling | 0.F |
| `pin_memory`, worker counts, cache strategy | 0.D |
| Dataset integrity, dimensions, aspect ratios | 0.C |

## 10. Reproducing this task from scratch

```powershell
# 1. inventory
& "D:\projet_dl\.venv\Scripts\python.exe" -m pip freeze > before.txt

# 2. install (only modifying step)
& "D:\projet_dl\.venv\Scripts\python.exe" -m pip install `
    "torch==2.7.1+cu118" "torchvision==0.22.1+cu118" `
    --index-url https://download.pytorch.org/whl/cu118 `
    --cache-dir "D:\projet_dl\.pip-cache"

# 3. prove it
& "D:\projet_dl\.venv\Scripts\python.exe" "D:\projet_dl\.tmp\cuda_test.py"
& "D:\projet_dl\.venv\Scripts\python.exe" "D:\projet_dl\.tmp\amp_check.py"

# 4. inventory after
& "D:\projet_dl\.venv\Scripts\python.exe" -m pip freeze > after.txt
```

Expected: `cuda available True`, `cudnn version 90100`, all kernel tests PASS, AMP slower than FP32.
