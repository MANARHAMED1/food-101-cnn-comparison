# DATASET_INSPECTION.md

**Phase 0 · Task 0.C — Food-101 extraction, integrity verification and split construction**

Project: Food-101 Image Classification (PyTorch)
Executed: 2026-11-17
Dataset root: `D:\datasets\food-101`
Archive (kept, per B2): `D:\datasets\food-101.tar.gz` — **4,996,278,331 B, unchanged**

Supporting artefacts: [`dataset_dimensions.csv`](dataset_dimensions.csv) (101,000 rows) · [`dataset_stats.txt`](dataset_stats.txt) (raw numeric log) · [`dataset_corrupt.txt`](dataset_corrupt.txt) · [`splits.csv`](splits.csv) · [`dataset_samples.png`](dataset_samples.png)

> Every number below was measured on this machine from the extracted files. Nothing is copied from the Food-101 paper.

---

## 1. Objective

Confirm that the dataset is complete, uncorrupted, correctly labelled and splittable — **before** any pipeline or training code is written. A silently missing class or one broken JPEG would otherwise surface hours into a training run.

## 2. Archive validation (performed BEFORE extraction)

`tar -tzf` listing only — no writes, no extraction:

| Check | Measured |
|---|---|
| `tar` exit code | **0** |
| Listing time | 15.9 s |
| Total entries | **101,112** |
| Directory entries | 104 (= root + `images/` + 101 class dirs + `meta/`) |
| File entries | 101,008 |
| Image files (`.jpg`) | **101,000** |
| Non-image files | **8** — `README.txt`, `license_agreement.txt`, `meta/{classes,labels,train,test}.txt`, `meta/{train,test}.json` |
| Paths matching `food-101/images/<class>/<id>.jpg` | **101,000 / 101,000** |
| Malformed paths | **0** |
| Distinct classes in the listing | **101** |
| Images-per-class histogram | **`{1000: 101}`** — every class has exactly 1,000 |
| Single top-level root | `food-101/` only |

**Verdict: the archive is structurally exactly the official Food-101 release. Extraction approved.**

## 3. Extraction

```powershell
tar -xzf "D:\datasets\food-101.tar.gz" -C "D:\datasets"
```

| Result | Value |
|---|---|
| Exit code | **0** |
| Duration | **71.8 s** |
| Files on disk | **101,008** |
| Size on disk | **4.769 GiB** (archive 4.653 GiB → ~2.5 % growth from 4 KiB cluster rounding) |
| `D:` free before → after | 58.71 GB → **53.63 GB** (−5.08 GB) |
| Archive after extraction | **4,996,278,331 B — untouched, kept per B2** |

## 4. Image integrity — full decode of all 101,000 files

Every JPEG was opened and **fully decoded** (`Image.open` + `load()`), which is the only way to detect truncation and mid-stream corruption. Run on 10 processes.

| Measurement | Result |
|---|---|
| Images discovered | **101,000** |
| Successfully decoded | **101,000** |
| **Corrupt / unreadable** | **0** |
| Classes with valid images | **101 / 101** |
| Per-class histogram | **`{1000: 101}`** |
| Throughput | 646 images/s |
| Wall clock | 156.4 s |
| Content type | **JPEG, 101,000 / 101,000** |
| Colour mode | **RGB 100,997** · **grayscale (`L`) 3** |

### ⚠️ Actionable finding: 3 grayscale images

| File | Mode | Size |
|---|---|---|
| `images/bread_pudding/1375816.jpg` | `L` | 412×512 |
| `images/lasagna/3787908.jpg` | `L` | 512×348 |
| `images/steak/1340977.jpg` | `L` | 510×512 |

A raw `ToTensor()` on these yields shape `(1,H,W)` instead of `(3,H,W)` and **would crash the batch** with a channel mismatch. The Phase 1 transform pipeline must call `ConvertRGB()` **before** `ToTensor()`. This is a concrete bug the inspection prevented.

## 5. Metadata consistency

| Check | Result |
|---|---|
| `classes.txt` entries | 101 |
| `labels.txt` entries | 101 (display names, e.g. `Apple pie`) |
| Class names unique | ✅ |
| Image folders on disk | 101 |
| Folders **==** `classes.txt` (as sets) | ✅ exact match, 0 missing, 0 extra |
| `train.txt` entries | **75,750** |
| `test.txt` entries | **25,250** |
| Overlap train/test | **0** |
| Union of official lists | **101,000** |
| Union **==** files on disk | ✅ exact match (0 orphans either way) |
| Per-class train histogram | **`{750: 101}`** |
| Per-class test histogram | **`{250: 101}`** |
| Classes in train / test | 101 / 101 |
| `train.json` vs `train.txt` | ✅ identical (75,750 ids) |
| `test.json` vs `test.txt` | ✅ identical (25,250 ids) |

> Note on method: my first comparison reported `json != txt`. That was **my bug** — Food-101's JSON values already contain the `class/id` prefix, so prefixing the class name again doubled it. Re-checked correctly: the two sources agree exactly, 0 differing ids. Recorded here so the error is not mistaken for a dataset defect.

## 6. Dimensions and geometry (measured from real files)

Full per-image data: [`dataset_dimensions.csv`](dataset_dimensions.csv) (6.66 MB, 101,000 rows: `relpath, class, width, height, format, mode, bytes, ok, error`).

| Statistic | Width | Height |
|---|---|---|
| min | **193** | **122** |
| p1 | 306 | 288 |
| p5 | 384 | 341 |
| **median** | **512** | **512** |
| mean | 495.8 | 475.4 |
| p95 | 512 | 512 |
| **max** | **512** | **512** |

**Distinct `(w,h)` pairs: 464.**

### Top exact resolutions

| Resolution | Count | Share |
|---|---|---|
| 512×512 | 62,206 | **61.59 %** |
| 512×384 | 14,791 | 14.64 % |
| 384×512 | 6,518 | 6.45 % |
| 382×512 | 2,879 | 2.85 % |
| 512×382 | 2,512 | 2.49 % |
| 512×341 | 1,508 | 1.49 % |
| 512×306 | 1,031 | 1.02 % |
| 512×289 | 911 | 0.90 % |
| 512×288 | 890 | 0.88 % |
| 511×512 | 543 | 0.54 % |

### Aspect ratio (w/h)

| Statistic | Value |
|---|---|
| min | **0.377** (tall portrait) |
| p5 | 0.750 |
| **median** | **1.000** |
| mean | 1.072 |
| p95 | 1.501 |
| max | **4.197** (extreme panorama) |

| Orientation | Count | Share |
|---|---|---|
| Landscape (ar > 1.02) | 25,683 | **25.43 %** |
| Square (0.98–1.02) | 63,485 | **62.86 %** |
| Portrait (ar < 0.98) | 11,832 | **11.71 %** |

### Short side — the number that decides whether we upscale

| Short side below | Images | Share |
|---|---|---|
| 112 px | 0 | 0.00 % |
| **128 px** | **1** | 0.00 % |
| **160 px** | **2** | 0.00 % |
| 180 px | 3 | 0.00 % |
| **224 px** | **14** | 0.01 % |
| 256 px | 44 | 0.04 % |
| 300 px | 2,787 | 2.76 % |
| 400 px | 36,450 | 36.09 % |

**Interpretation — directly relevant to the 128 vs 160 decision (Task 0.G):**
- At **128 px**, 1 image needs upscaling. At **160 px**, 2. At **224 px**, 14. In all three cases upscaling is *statistically irrelevant* — no candidate resolution is limited by source data.
- Therefore the resolution choice is a **pure compute/accuracy trade-off**, not a data-quality constraint. Neither 128 nor 160 is "lossy" in any meaningful sense.
- 62.86 % of images are already square, so random-crop-based augmentation at a square resolution introduces no structural distortion for the majority.
- 36 % of images have a short side under 400 px, so a 160 px pipeline is doing at most a ~2.5× downsample for those — cheap.

### File sizes

| Statistic | Value |
|---|---|
| Total | **4.765 GiB** |
| Mean | 49.5 KiB |
| Median | 48.4 KiB |
| min / max | 8.5 KiB / 210.6 KiB |

**Consequence for loading:** mean 49.5 KiB per JPEG means one image read from an NVMe is trivial; the cost is **JPEG decode**, not I/O. This is what Task 0.D must quantify.

## 7. Stratified split

Design: the official **test set is preserved untouched** (25,250, used once at the end). The official **train pool** (75,750) is split 90/10 **stratified per class** with seed 42.

| Split | Count | Per class |
|---|---|---|
| **train** | **68,175** | 675 |
| **val** | **7,575** | 75 |
| **test** (official, untouched) | **25,250** | 250 |
| **total** | **101,000** | 1,000 |

Ratio per class: exactly **9.0** in all 101 classes. All 101 classes present in both train and val.

### Procedure (deterministic, reproducible)

1. Read `meta/train.txt` → group ids by class.
2. **Sort** each class's ids (removes filesystem/JSON ordering as a variable).
3. Shuffle with `random.Random(42)`.
4. First `round(750 × 0.10) = 75` → **val**; remainder (675) → **train**.

### Determinism verified

The split was regenerated from scratch in a **second independent process** and compared entry by entry:

| Check | Result |
|---|---|
| Regenerated set size | 75,750 |
| On-disk set size | 75,750 |
| **Identical assignment** | ✅ **True** |
| Differing entries | **0** |
| `splits.csv` SHA-256 | `3897ff22099fe5ec2af5dbaa47263574f2119727cb19029c4dd4b0517b288fe2` |

## 8. Leakage and integrity checks

| Check | Result | Count |
|---|---|---|
| `train ∩ val` empty | ✅ **PASS** | 0 |
| `train ∩ test` empty | ✅ **PASS** | 0 |
| `val ∩ test` empty | ✅ **PASS** | 0 |
| All split ids exist on disk | ✅ **PASS** | 0 missing |
| All 101,000 disk ids are covered by a split | ✅ **PASS** | 0 uncovered |
| `train + val + test == 101,000` | ✅ **PASS** | 101,000 |
| Official `train.txt ∩ test.txt` empty | ✅ **PASS** | 0 |

**No leakage.** Every image belongs to exactly one split, and the official separation is respected.

### Caveat — a check I did NOT run
This verifies **identifier-level** leakage only. Food-101 is known to contain a small number of **near-duplicate images** (the same photo appearing under two ids, occasionally across the official train/test boundary). Detecting those requires perceptual hashing (pHash / embedding similarity) over all 101,000 images. That is **not** part of Task 0.C, and I did not do it. It is worth flagging because it inflates test accuracy slightly and could be raised as an optional extra check. Say the word if you want it added to a later task.

## 9. `splits.csv` format

`docs/splits.csv` — 4.97 MB, 101,000 data rows + header:

```csv
relpath,class,label,split
images/apple_pie/1005649.jpg,apple_pie,0,train
images/apple_pie/1011328.jpg,apple_pie,0,test
images/apple_pie/101251.jpg,apple_pie,0,test
```

| Column | Meaning |
|---|---|
| `relpath` | path relative to `D:\datasets\food-101` |
| `class` | folder name, matches `classes.txt` |
| `label` | integer index into `classes.txt` order (0–100) |
| `split` | `train` / `val` / `test` |

Composition re-read from the file itself: `{train: 68,175, val: 7,575, test: 25,250}` = 101,000. ✅

**Location note:** written to `docs/` because that is the approved Phase 0 output location (D3). `splits.csv` is a *data* artefact, not a report, so Phase 1 should move it to the project data directory (e.g. `data/splits/splits.csv`) and regenerate it deterministically from the same procedure. I will not move it without your instruction.

## 10. Visual sample

[`dataset_samples.png`](dataset_samples.png) — 4 random images from each of 12 classes, generated deterministically (seed 42) from the real files.

**Observed qualitative fact:** several sampled images are visibly **mislabeled or ambiguous** — e.g. a fried-chicken plate under `sushi`, what appears to be fish under `pizza`, and a chips-like plate under `caesar_salad`. This is a **known property of Food-101** (human-sourced, ~5–20 % label noise reported in the literature), not a defect of this download. Its practical consequence: **expect an accuracy ceiling well below 100 %, and do not treat E1–E6 differences of 1–2 points as meaningful without the S1 multi-seed protocol (CP6).**

## 11. Derived storage figures for the pipeline (arithmetic, not measured)

**[derived]** uint8 array size = `images × 3 × R × R` bytes:

| Representation | Size, all 101,000 | Size, train+val 75,750 |
|---|---|---|
| uint8 @128 | 4.96 GB (4.62 GiB) | 3.72 GB (3.47 GiB) |
| uint8 @160 | 7.76 GB (7.22 GiB) | 5.82 GB (5.42 GiB) |
| uint8 @224 | 15.20 GB (14.16 GiB) | 11.40 GB (10.62 GiB) |

Combined with the measured **~6 GB free RAM at idle**, an at-128 cache is *possible but tight*; at 160 it does not fit in RAM and must be a **disk** memmap. This is exactly what Task 0.D must trade off against JPEG decoding at 646 img/s/core-set measured here.

## 12. State after Task 0.C

| Item | Value |
|---|---|
| `D:\datasets\food-101\` | **101,008 files, 4.769 GiB**, 101 classes, complete |
| `D:\datasets\food-101.tar.gz` | **4,996,278,331 B — kept, untouched (B2)** |
| `D:` free | **53.63 GB** (was 58.71) |
| `C:` free | **20.84 GB** (untouched) |
| Corrupt files | **0** |
| `docs/` | 12 artefacts (see header) |

## 13. Conclusions

| Question | Answer |
|---|---|
| Is the archive exactly the official Food-101? | ✅ Yes — 101 classes × 1,000, 0 malformed paths |
| Is every image readable? | ✅ Yes — 101,000/101,000 fully decoded, 0 corrupt |
| Do the official lists match the files? | ✅ Exactly — 75,750 train / 25,250 test, 0 orphans, 0 overlap |
| Is the class mapping correct? | ✅ `classes.txt` == folders == `labels.txt` (101) |
| Is the split the required 68,175 / 7,575? | ✅ Yes, stratified 675/75 per class, seed 42 |
| Is the split reproducible? | ✅ Byte-identical on independent re-run |
| Is there leakage? | ✅ None at id level (near-duplicate check not performed — §8) |
| Does any resolution need upscaling? | ❌ Negligible — 1 image < 128 px, 2 < 160 px |
| Anything that will break the pipeline? | ⚠️ **3 grayscale JPEGs** → force `ConvertRGB()` |

## 14. Not done (by instruction)

| Item | Status |
|---|---|
| Task 0.D data ingestion benchmark | ⛔ not started |
| Any GPU benchmark (B1–B8) | ⛔ not started |
| Near-duplicate / perceptual-hash audit | ⛔ not requested |
| Moving `splits.csv` into a project data directory | ⛔ pending Phase 1 |
| Deleting the archive | ⛔ forbidden by B2 |
