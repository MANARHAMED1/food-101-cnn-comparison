# HARDWARE_INSPECTION.md

**Phase 0 · Task A — Machine and environment inspection**
Project: Food-101 Image Classification (PyTorch)
Machine: ASUS ROG Strix G531GT (this PC)
Captured: 2026-11-17
Raw command output: [`machine_info.txt`](machine_info.txt)
Method: read-only inspection (CIM/WMI queries, `nvidia-smi`, Python imports). Nothing was installed, modified or deleted.

---

## 1. Verified hardware

| Component | Measured value | How verified |
|---|---|---|
| Machine | ASUSTeK **ROG Strix G531GT_G531GT**, x64 | `Win32_ComputerSystem` |
| CPU | **Intel Core i7-9750H** @ 2.60 GHz (Coffee Lake-H) | `Win32_Processor` |
| Cores / threads | **6 cores / 12 logical processors** | `Win32_Processor` |
| Cache | L2 1.5 MB · **L3 12 MB** | `Win32_Processor` |
| RAM installed | **17,179,869,184 B = 16.000 GiB** (2 × 8 GiB SK Hynix, DDR4-2667, dual-channel) | `Win32_PhysicalMemory` |
| RAM visible to OS | **17,023,488,000 B = 15.854 GiB** → **149.1 MiB reserved by firmware/iGPU** | `Win32_ComputerSystem` |
| RAM free at capture | ≈ 5.6–6.7 GiB (with browser/background apps) | `Win32_OperatingSystem` |
| GPU | **NVIDIA GeForce GTX 1650 (mobile)**, **4,096 MiB**, compute capability **7.5** (Turing TU117) | `nvidia-smi` |
| GPU usable VRAM | ≈ **3.7–3.9 GiB** after display reservation (134 MiB reserved at idle) | `nvidia-smi -q -d MEMORY` |
| Tensor Cores | **None** (TU117) | compute capability 7.5 / device class |
| GPU idle state | 53 °C, 0 % utilisation, 0 MiB used | `nvidia-smi` |
| Storage | **1 × NVMe SSD**, LITEON CX2-8B512-Q11, 476.9 GB, Healthy | `Get-PhysicalDisk` |
| `C:` | 243.25 GB total — **20.82 GB free (8.6 %)** | `Get-Volume` |
| `D:` | 232.80 GB total — **62.48 GB free (26.8 %)** | `Get-Volume` |
| Page file | on **D:**, 6,912 MB allocated, peak 3,406 MB | `Win32_PageFileUsage` |
| Hibernation file | `C:\hiberfil.sys` = **6.34 GB** (reclaimable only with owner approval) | file scan |

## 2. Verified software

| Item | Measured value |
|---|---|
| OS | **Windows 11 Famille (Home), 23H2, build 22631**, 64-bit |
| NVIDIA driver | **512.78**, dated 2022-05-05 (NVIDIA-signed `30.0.15.1278`) |
| CUDA runtime supported by driver | **11.6** (reported by `nvidia-smi`) — this is a ceiling, not an installation |
| CUDA Toolkit | **not installed** |
| cuDNN (system) | **not installed** as a standalone component |
| Python (system) | **3.12.0** — `C:\Users\user\AppData\Local\Programs\Python\Python312\python.exe` |
| `python` on PATH | Windows Store stub (fails). Use `py -3.12` |
| Anaconda | present on C: (base 3.13.9, envs `env1`, `ml_project`, `nonDeMonEnvironnement`) — **not used by this project** |
| Project venv | **`D:\projet_dl\.venv`** — Python 3.12.0, isolated |
| torch (venv) | **2.12.1+cu126**, `torch.version.cuda = 12.6`, `cuda.is_available() = False` |
| torchvision (venv) | **0.27.1+cu126** |
| cuDNN (inside torch) | **91002** (v9.1) |
| WSL | WSL2 enabled, only `docker-desktop` distro (stopped) — no Linux distribution |
| Git | 2.53.0 |

## 3. Comparison with the supplied audit PDF

| Audit PDF claim | Measured now | Verdict |
|---|---|---|
| ASUS ROG Strix G531GT | same | ✅ confirmed |
| i7-9750H, 6C/12T | same | ✅ confirmed |
| ~16 GB RAM, 6.7 GB free at audit | 16.000 GiB installed, 15.854 GiB visible | ✅ confirmed (free RAM varies with apps) |
| GTX 1650 mobile, 4096 MiB, CC 7.5, no Tensor Cores | same | ✅ confirmed |
| Driver 512.78, CUDA 11.6 max | same | ✅ confirmed |
| C: 1.7 GB free / D: 73.9 GB free | **C: 20.82 GB / D: 62.48 GB** | 🔄 changed (owner freed ~21 GB on C:; D: used by dataset download) |
| Windows 11 Home 23H2 | same | ✅ confirmed |
| Python 3.12.0, PATH stub trap | same | ✅ confirmed |
| PyTorch 2.12.1+**cpu** | now **2.12.1+cu126** in a new venv on D: | 🔄 changed (approved action) |
| torchvision 0.27.1 | 0.27.1 (cu126) | ✅ confirmed |
| TensorFlow CPU-only, no CUDA toolkit/cuDNN, WSL without distro | same | ✅ confirmed |

## 4. Constraints that will govern Phase 0 benchmarks

1. **Usable VRAM ≈ 3.7–3.9 GiB**, not 4.0 GiB — the display shares the GPU (WDDM). Any batch-size decision must use the measured peak, not the nominal 4 GB.
2. **No Tensor Cores** → FP16/AMP cannot be assumed to accelerate; it can still reduce memory. AMP is *conditional* per CP6/G6.7 and must be measured (B1–B8).
3. **16 GiB system RAM, ~6 GiB free at idle.** `DataLoader` worker count and any uint8 cache strategy must be measured against real free RAM, not the nominal figure.
4. **Single SSD, no redundancy.** Dataset and run artefacts live on `D:`; a backup is required at the end (report §11 of the audit).
5. **Laptop thermals unknown under sustained load.** No throttling data exists yet → Task F.
6. **Driver is frozen at 512.78** by owner decision (D1): CUDA runtime available to any application is **11.6**, which is why the `cu118` wheel is the compatibility target (CUDA 11.8 app on an 11.x driver, subject to minor-version compatibility) — **to be proven empirically in Task B, not assumed**.

## 5. Explicitly NOT yet measured

| Item | Task |
|---|---|
| Images/s, step time, epoch time per architecture | E (B1–B8) |
| Peak allocated/reserved VRAM per configuration | E |
| OOM thresholds per resolution/batch | E |
| Sustained-load temperature, clocks, power, throttle onset | F |
| DataLoader throughput, RAM footprint, cache cost | D |
| Dataset size, class counts, corrupt files, dimension/aspect-ratio distribution | C |

## 6. Environment deviations from the handoff (documented, approved)

| Deviation | Status |
|---|---|
| `D:\projet_dl\.venv` created before formal Phase 0 start | approved (G5.1 satisfied) |
| `torch 2.12.1+cu126` installed | approved, but **incompatible with driver 512.78** → to be replaced by `torch 2.7.1+cu118` in Task B (decision D1) |
| `food-101.tar.gz` downloaded (4,996,278,331 B, byte-exact) | approved; **not extracted** |
| 11 science/UI libraries | **not installed** (deferred to Phase 1) |

## 7. Mapping to `OPEN_ITEMS.md`

| Open item | Status after Task A |
|---|---|
| 1. Verify GPU driver and CUDA availability | ✅ driver verified (512.78); CUDA availability **false** — pending Task B |
| 2. Resolve CPU-only PyTorch | 🔄 decision taken (D1: cu118) — installation pending Task B |
| 3. Free disk space on C:/D: | ✅ C: 20.82 GB, D: 62.48 GB |
| 4. Inspect actual Food-101 files | ⏳ Task C |
| 5. Resolution and geometry | ⏳ Task G |
| 6. Streaming vs memmap | ⏳ Task D |
| 7. Batch sizes and AMP policy | ⏳ Task E |
| 8. Thermal stability | ⏳ Task F |
| 9. Deadline and Git repository path | ⏳ **still not supplied by owner** |
