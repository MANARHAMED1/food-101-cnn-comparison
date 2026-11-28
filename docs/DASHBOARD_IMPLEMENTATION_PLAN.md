# Dashboard Implementation Plan (Phase 2)

**Status:** audit complete, plan proposed, **no implementation started**.
**Date:** 2026-11-18
**Scope:** read-only visualisation of the frozen six-experiment Food-101 matrix.
**Authorisation:** this document is for review. Dashboard code will be written only
after explicit approval, and dependencies will be installed only after separate
explicit approval.

During this audit nothing was trained, evaluated, modified or installed. The only
file created is this plan. All reads were of existing artefacts.

---

## 1. Audit summary

| Question | Answer |
|---|---|
| Experiment artefacts complete? | Yes, all six official runs have summary, metrics, config, logs, checkpoints. |
| Training/validation curves available? | Yes, per epoch in `metrics.csv` / `summary.json`. |
| Test metrics available? | Yes, one JSON per model under `outputs/eval/test/<EXP>/`. |
| Per-class test metrics available? | Yes, 101-element precision/recall/F1/support arrays plus 101x101 confusion matrix. |
| Test predictions available? | Yes, 25,250-row CSV per model (top-1 + top-5 only). |
| Resource measurements available? | Yes per epoch for GPU/VRAM/throughput; RAM/disk for E2-E6, partial for E1. |
| Streamlit / Plotly / Pandas in project venv? | **No - all three missing.** Present in the system Python, not in `.venv`. |
| Any test re-evaluation needed? | **No.** Every required test visual can be built from stored artefacts. |

The dashboard therefore needs **no PyTorch import and no model instantiation**.
That is a design constraint, not an implementation detail: it guarantees the
dashboard cannot rerun inference by accident.

---

## 2. Environment and dependency audit

Project interpreter: `D:\projet_dl\.venv\Scripts\python.exe` (Python 3.12.0, 64-bit).
The venv was created with `include-system-site-packages = false`.

| Package | In `.venv` | Version | Needed by dashboard |
|---|---|---|---|
| numpy | yes | 2.5.4 | yes (confusion matrix) |
| Pillow | yes | 13.0.0 | no |
| torch | yes | 2.7.1+cu118 | **no - must not be imported** |
| torchvision | yes | 0.22.1+cu118 | **no** |
| streamlit | **no** | - | yes (UI) |
| plotly | **no** | - | yes (charts) |
| pandas | **no** | - | yes (tables) |
| pytest | no | - | no (stdlib `unittest` will be used) |
| PyYAML | yes | installed | optional only |

System Python (`C:\Users\user\AppData\Local\Programs\Python\Python312\python.exe`),
which is **not** the project environment, happens to have:

| Package | System version |
|---|---|
| streamlit | 1.59.2 |
| plotly | 6.9.0 |
| pandas | 3.0.3 |
| numpy | 2.4.2 |

**Recommendation:** install the three missing packages into the project venv so the
dashboard shares the audited environment. Using the system Python would split the
project across two environments with different numpy/torch stacks and is not
recommended. Nothing will be installed until approved.

Proposed command (after approval; `--upgrade-strategy only-if-needed` avoids
touching existing packages):

```powershell
D:\projet_dl\.venv\Scripts\python.exe -m pip install --upgrade-strategy only-if-needed `
  "streamlit==1.59.2" "plotly==6.9.0" "pandas==3.0.3"
```

Pinning to the versions already demonstrated on this machine reduces risk. If pip
reports a dependency conflict with numpy 2.5.4, the install stops and is reported;
no silent upgrade of torch/numpy will be accepted.

---

## 3. Relevant project structure (audited)

```
D:\projet_dl\
├── configs\                       E1.yaml ... E6_L3.yaml (frozen)
├── data\splits\splits.csv         protected manifest, 101,000 rows
├── docs\                          official reports + audit evidence
├── outputs\
│   ├── runs\<RUN>\                one directory per training run
│   │   ├── config_resolved.json
│   │   ├── env.json
│   │   ├── model.json
│   │   ├── run_settings.json
│   │   ├── metrics.csv
│   │   ├── train.log
│   │   ├── summary.json
│   │   ├── monitor_system.csv     (E1 only)
│   │   └── checkpoints\best.pt, last.pt, best.json, last.json
│   ├── monitors\<EXP>_monitor.csv (E2-E6, 2 s samples)
│   ├── queue\queue.log            start/finish timestamps
│   └── eval\test\<EXP>\
│       ├── eval_test.json
│       ├── eval_test.cm.npy
│       ├── predictions_test.csv
│       ├── eval_stdout.log
│       └── integrity_before/after.json
├── scripts\                       train/evaluate/queue/monitor/verify
└── src\food101\                   library code
```

The official six run directories (older exploratory runs also exist and are
ignored by the dashboard registry):

| Exp | Run directory |
|---|---|
| E1 | `E1_scratch_L0_20261117-223600_b441dc05` |
| E2 | `E2_scratch_L0_20261118-012258_b519db3e` |
| E3 | `E3_frozen_L0_20261118-033459_63bf0c67` |
| E4_L3 | `E4_finetune_L3_20261118-073016_abb4744f` |
| E5 | `E5_frozen_L0_20261118-082659_1fcb6b1d` |
| E6_L3 | `E6_finetune_L3_20261118-093917_d6dc9adc` |

---

## 4. Artefact inventory: exact paths and formats

### 4.1 Per-epoch training metrics

`outputs\runs\<RUN>\metrics.csv` - one row per completed epoch.

Columns (all six): `epoch, global_step, train_loss, train_top1, train_secs,
train_img_s, val_loss, val_top1, val_top5, val_macro_f1, val_secs, epoch_secs,
lr_head, lr_backbone, best_val_loss, improved, epochs_without_improvement,
peak_alloc_mib, peak_reserved_mib, gpu_max_temp_c, gpu_check_samples`.

Optional columns: `ram_used_gib, ram_total_gib, disk_free_gib` (E2-E6 only).
`lr_backbone` is populated only for two-group fine-tuning runs (E4_L3, E6_L3);
it is empty for single-group runs. E1 has 50 rows, E2 45, E3 30, E4_L3 19,
E5 30, E6_L3 12.

### 4.2 Run summary

`outputs\runs\<RUN>\summary.json`

Keys: `best_val_loss, epochs_run, global_step, stopped_early, history, thermal`.
`history` repeats every `metrics.csv` row. `thermal` holds `threshold_c`,
`max_temperature_c`, `samples`, `last` (timestamp and GPU state). This is the
authoritative source for early stopping and duration calculations.

`outputs\runs\<RUN>\checkpoints\best.json` - `epoch`, `global_step`,
`best_val_loss`, `experiment`, `config_hash`, `history`, `extra`. Used to confirm
that the selected epoch is the minimum-validation-loss epoch.

### 4.3 Frozen configuration and model metadata

- `config_resolved.json` - resolved config plus `_source` and `_hash`.
- `model.json` - parameter counts: `total`, `trainable`, `frozen`,
  `backbone_total`, `backbone_trainable`, `head_total`, `head_trainable`, `level`.
- `env.json` - Python/torch/CUDA/GPU metadata recorded at training time.
- `run_settings.json` - `smoke`, `epochs_override`, `resumed`, thermal settings.

### 4.4 Final test evaluation (authoritative, single pass)

`outputs\eval\test\<EXP>\eval_test.json` (~116 KB each).

Keys: `experiment, config_hash, split, checkpoint, checkpoint_epoch, global_step,
best_val_loss, metrics, confusion_matrix, class_names, memory, weights, env`.

`metrics` contains: `loss, top1, top5, n, secs, img_s, macro_f1, macro_precision,
macro_recall, per_class_precision[101], per_class_recall[101],
per_class_f1[101], per_class_support[101]`.

Confusion matrix is 101x101 row-major with true class as row, predicted class as
column; every matrix sums to 25,250. `eval_test.cm.npy` stores the same matrix as
int64. `class_names` order is identical to the manifest label order (verified for
all six).

`predictions_test.csv` - 25,250 rows plus header: `relpath, class, label,
pred_label, pred_class, top1_prob, top5_classes, correct`. Top-5 classes are a
pipe-separated string; there are no full 101-way probabilities.

### 4.5 Resource monitoring

- `outputs\runs\E1_scratch_L0_20261117-223600_b441dc05\monitor_system.csv`:
  1,542 samples, 2026-11-18T00:20:43 to 01:18:35 (late part of the run only).
- `outputs\monitors\<EXP>_monitor.csv` for E2-E6: 2 s sampling, 1,270-3,810
  samples each, covering the whole run.
- Columns: `timestamp, elapsed_s, temperature_c, utilization_pct,
  memory_used_mib, memory_total_mib, power_w, clock_mhz, above_threshold,
  ram_used_gib, ram_total_gib, disk_free_gib`.

### 4.6 Timing

`outputs\queue\queue.log` contains per-experiment `STARTING` and
`finished with exit code` timestamps for E2-E6. E1 predates the queue; its wall
clock is derived from the run-directory timestamp and the last thermal sample.
E4's `queue_status.json` entry is incomplete (known false-stop tooling bug), but
its run artefacts and the queue log finish line are complete.

### 4.7 Dataset facts

- `data\splits\splits.csv` - split, class, label, relpath; 68,175 train /
  7,575 val / 25,250 test; 675 / 75 / 250 per class.
- `D:\datasets\food-101\meta\train.txt` (75,750) and `test.txt` (25,250).
- `docs\dataset_dimensions.csv` - 101,000 rows with width, height, format, mode,
  bytes (clean CSV; suitable for an optional resolution profile).
- `docs\dataset_samples.png` - static sample grid (optional overview visual).

`docs\dataset_stats.txt` contains encoding artefacts in places; it will **not** be
parsed for UI text. Its facts are either recomputed from the manifest/meta files or
stated once with an explicit source citation.

---

## 5. Feature feasibility matrix

Legend: **Available** = direct from artefacts; **Derived** = computed from stored
artefacts without new inference; **Partial** = some experiments/fields missing;
**Unavailable** = no artefact, will be documented not fabricated.

### Page 1 - Project overview

| Feature | Status | Source |
|---|---|---|
| Dataset overview, classes, images | Available | manifest + meta lists |
| Split sizes and per-class balance | Available | manifest |
| Three architectures | Available | `model.json`, `config_resolved.json` |
| Six experimental configurations | Available | `config_resolved.json` |
| Best model and test metrics | Available | `eval_test.json` (E6_L3) |
| Methodology summary | Available | curated text from official reports |
| Dataset sample grid | Available | `docs/dataset_samples.png` (optional) |
| Resolution profile | Available | `docs/dataset_dimensions.csv` (optional, cached) |

### Page 2 - Training analysis

| Feature | Status | Source |
|---|---|---|
| Training / validation loss | Available | `metrics.csv` |
| Training / validation Top-1 | Available | `metrics.csv` |
| Learning rate (head) | Available | `metrics.csv: lr_head` |
| Learning rate (backbone) | Partial | E4_L3, E6_L3 only |
| Multi-experiment selection | UI feature | - |
| Best checkpoint vs final epoch | Available | `summary.json`, `best.json`, `metrics.csv` |

### Page 3 - Model comparison

| Feature | Status | Source |
|---|---|---|
| Validation loss / Top-1 / Top-5 / Macro-F1 | Available | `metrics.csv` at best epoch |
| Test loss / Top-1 / Top-5 / Macro-F1 | Available | `eval_test.json` |
| Separate validation and test sections | UI feature | - |

### Page 4 - Evaluation analysis

| Feature | Status | Source |
|---|---|---|
| Confusion matrix | Available | `eval_test.json`, `eval_test.cm.npy` |
| Per-class precision / recall / F1 / support | Available | `eval_test.json` arrays |
| Classification report table | Derived | per-class arrays (no images read) |
| Top-1 / Top-5 summary | Available | `eval_test.json` |
| Confidence distribution / calibration by decile | Derived | `predictions_test.csv` (optional) |
| Top confusions | Derived | confusion matrix |
| ROC / PR curves, full-probability calibration | **Unavailable** | only top-5 probs stored |
| Validation per-class metrics / confusion matrix | **Unavailable** | not saved during training |

### Page 5 - Training performance and resources

| Feature | Status | Source |
|---|---|---|
| Training duration | Available | sum of `epoch_secs` |
| Wall-clock duration | Derived | queue log timestamps; E1 derived |
| Epoch duration | Available | `epoch_secs` |
| GPU temperature per epoch | Available | `gpu_max_temp_c` |
| GPU utilisation | Partial | monitors (E2-E6 full, E1 late only) |
| VRAM allocated / reserved | Available | `peak_alloc_mib`, `peak_reserved_mib` |
| RAM used / total | Partial | E2-E6; E1 not in metrics |
| Disk free | Partial | E2-E6; E1 not in metrics |
| Throughput | Available | `train_img_s` |
| Early stopping details | Available | `summary.json`, `epochs_without_improvement` |
| Power draw / clock | Partial | monitor files (E1 late only) |

---

## 6. Missing artefacts and limitations (explicit)

1. **No Streamlit, Plotly or Pandas in the project venv.** Implementation is
   blocked until approved installation.
2. **No validation predictions or validation confusion matrix.** Training only
   stored aggregate validation metrics per epoch. Per-class validation analysis is
   impossible without re-running validation, which is out of scope.
3. **No full test probability vectors.** `predictions_test.csv` stores top-1
   confidence and the top-5 class names only. ROC, PR curves, full softmax
   calibration and entropy analysis cannot be produced.
4. **E1 resource gap.** `metrics.csv` and `summary.json` for E1 lack RAM and disk
   columns; its high-frequency monitor covers only 00:20:43-01:18:35 of a
   2 h 25 m run. Full-run RAM/disk/util for E1 will be shown as "not recorded",
   never estimated.
5. **Wall clock is not a stored field.** It is derived from queue-log timestamps
   (E2-E6) or run start plus last thermal sample (E1). The dashboard will label it
   "derived" and show measured training time separately.
6. **E3 has a 10,044 s epoch (epoch 23).** Mean epoch time is skewed; the UI will
   show median and maximum with an annotation rather than hiding the outlier.
7. **E4 queue_status entry is incomplete** because of the documented orchestrator
   false-stop. The run itself is complete; the dashboard reads the run artefacts and
   the queue log, not that partial status entry.
8. **No per-step time series with timestamps.** `train.log` has step losses but no
   timestamps; per-epoch data is the reliable time axis.
9. **No test-image access.** The dashboard will not read image files at all; a
   prediction demo is explicitly out of scope.
10. **No v2 cache of dataset dimensions in memory.** The 101k-row dimensions CSV
    will be read only if the optional resolution profile is enabled, and cached by
    file key.

---

## 7. Existing reusable utilities

| Utility | Path | Reuse decision |
|---|---|---|
| `metrics_from_confusion()` | `src\food101\evaluation\metrics.py` | **Reuse in tests** to recompute stored metrics from the confusion matrix (numpy only, no torch). |
| `load_manifest()` | `src\food101\data\splits.py` | Logic is reusable, but importing `food101.data` pulls torch. The dashboard will use a small stdlib CSV reader with the same semantics to keep torch out of the process. |
| `load_config()` | `src\food101\config.py` | Not used at page load; the recorded `config_resolved.json` is the frozen source. A test may call it once to confirm on-disk YAML hashes still match. |
| `integrity_before.json` / `integrity_after.json` | `outputs\eval\test\<EXP>\` | Reuse as recorded checkpoint/config/test baselines in the integrity panel and tests. |
| Verification contracts S16/S19 | `scripts\verify_phase1.py` | Reference for required metrics columns and prediction columns. |
| `docs\FINAL_EVALUATION_REPORT.md` | `docs\` | Authoritative narrative and test values cross-checked by tests. Not parsed at runtime. |

---

## 8. Proposed dashboard architecture

Separate top-level directory, no changes to `src/`, `scripts/`, `configs/`,
`data/`, `outputs/` or existing `docs/` reports.

```
dashboard\
├── app.py                     entry point, page config, navigation, global header
├── __init__.py
├── config.py                  project root, paths, experiment registry, design tokens
├── requirements.txt           3 runtime dependencies (pinned)
├── README.md                  usage + read-only guarantees
├── .gitignore                 ignores .cache/ and __pycache__/
├── data\
│   ├── __init__.py
│   ├── loader.py              read-only loaders, validation, caching
│   ├── models.py              dataclasses (RunBundle, TestBundle, DatasetOverview)
│   └── integrity.py           optional hash comparison against recorded baselines
├── components\
│   ├── __init__.py
│   ├── charts.py              Plotly figure builders (pure functions)
│   ├── tables.py              table formatting and highlighting
│   └── layout.py              page header, metric cards, section descriptions, badges
├── views\
│   ├── overview.py            Page 1
│   ├── training.py            Page 2
│   ├── comparison.py          Page 3
│   ├── evaluation.py          Page 4
│   └── resources.py           Page 5
├── assets\
│   └── style.css              minimal typography/spacing polish
├── tools\
│   └── snapshot.py            protected-tree SHA-256 snapshot before/after
└── tests\
    ├── __init__.py
    ├── test_loaders.py
    ├── test_metrics.py
    └── test_readonly.py
```

### 8.1 Data flow

```
CSV / JSON / NPY artefacts (read-only)
        |
        v
data/loader.py  -- schema checks, invariants, typed errors
        |  (st.cache_data keyed by path + mtime + size)
        v
data/models.py  -- immutable RunBundle / TestBundle / DatasetOverview
        |
        +--> components/tables.py  --> st.dataframe
        +--> components/charts.py  --> Plotly figures
        +--> views/*.py            --> page layout
```

No module imports `torch`, `torchvision`, `food101.data`, `food101.models` or
`food101.training`. A test asserts that `torch` is absent from `sys.modules` after
the data layer is imported and exercised.

### 8.2 Read-only guarantees

- Every artefact is opened with read mode only (`open(..., "r")`, `csv.DictReader`,
  `json.load`, `numpy.load`, `pandas.read_csv`).
- No writes outside `dashboard\.cache\` (snapshot/hash scratch) and Python bytecode.
- Streamlit cache is in-memory; no result cache is written under `outputs\`.
- The dashboard never enumerates or decodes `D:\datasets\food-101\images`.
- Running the app does not change any mtime in the protected tree (verified by
  `tools/snapshot.py` before/after and by `tests/test_readonly.py`).

---

## 9. Page specifications

### Shared shell

- `st.set_page_config(page_title="Food-101 | Model Comparison", layout="wide")`.
- Sidebar: project mark, five navigation entries, read-only badge, data-snapshot
  caption (latest artefact mtime), optional data-health indicator.
- Each page: eyebrow label, title, one-sentence description, then content sections.
- Metric formatting: percentages to 2 decimals, loss to 4, durations as `h m s`.
- Consistent experiment colours across every page:
  E1 `#6366F1`, E2 `#0891B2`, E3 `#059669`, E4 `#D97706`, E5 `#DC2626`,
  E6_L3 `#7C3AED`. E6 is emphasised (thicker line, star marker) as the selected
  best-validation model.

### Page 1 - Project overview

1. Hero with project title and four KPI cards: 101 classes, 101,000 images,
   6 experiments, 1 selected model.
2. "Best model" panel: E6_L3, checkpoint epoch 4, test loss 0.9172, Top-1 75.19%,
   Top-5 92.88%, Macro-F1 75.17%, plus a one-line caveat that epoch 10 had higher
   validation Top-1 but worse validation loss and is not selected.
3. Dataset section: split table (train 68,175 / val 7,575 / test 25,250), total,
   per-class balance (675/75/250), official pool 75,750 vs held-out 25,250, and a
   single horizontal composition bar (no pie chart).
4. Architectures: three cards - Custom CNN (1,199,173 params), MobileNetV2
   (2,353,253), EfficientNetB0 (4,136,929) - with role and parameter counts read
   from `model.json`.
5. Six configurations table: init, mode, level, epoch budget, epochs run, best
   epoch, early stop, config hash prefix.
6. Methodology: four concise steps (frozen protocol, validation-loss early
   stopping with restore-best, single authorised test pass, macro-F1 reporting).
7. Optional sample grid image and resolution profile, both collapsed by default.

### Page 2 - Training analysis

- Multiselect for experiments (default: all six; E6 highlighted). Toggle
  "show best-checkpoint markers" and "shade post-best region".
- Loss chart: train (dashed, lighter) and validation (solid) per experiment.
  Star + vertical dashed line at the best-validation epoch; hollow marker at the
  final epoch.
- Top-1 chart: same encoding, train vs validation.
- Learning-rate chart: `lr_head` for all; `lr_backbone` dashed only where recorded
  (E4_L3, E6_L3), log-scaled y-axis.
- Per-experiment annotation strip: best epoch, best val loss, stopped early or
  full budget, patience reached.
- Table: epoch, train/val loss, train/val Top-1, val Top-5, Macro-F1, LR, epoch
  seconds, improved flag; best row highlighted and final row labelled.
- Explicit caption: the selected checkpoint is the minimum-validation-loss epoch,
  not the last epoch.

### Page 3 - Model comparison

- Section A "Validation (model selection)": table and two charts (val loss;
  val Top-1/Top-5/Macro-F1 grouped bars). Values taken at each model's best epoch.
- Section B "Test (held-out, single authorised pass)": table sorted by Macro-F1
  with rank, test loss, Top-1, Top-5, Macro-F1; charts mirroring section A.
- Delta panel: test minus validation for Top-1 and Macro-F1, labelled as a
  descriptive difference, with the fixed split-composition note.
- Footnote: E6_L3 epoch 4 is selected; epoch 10's 0.7302 validation Top-1 is
  diagnostic only. No test value influences selection.

### Page 4 - Evaluation analysis

- Experiment selector (default E6_L3).
- KPI row: test loss, Top-1, Top-5, Macro-F1, macro precision/recall, n = 25,250.
- Confusion matrix: row-normalised heatmap (recall view) with count view toggle.
  101 classes; ticks reduced to every 10th class, full class names on hover.
  Optional zoom: top-20 classes by support or by error count.
- Top confusions table: true class, predicted class, count, percentage of true
  class; top 15.
- Per-class table: class, support, precision, recall, F1, sorted/filterable;
  download current view as CSV (in-memory).
- Top/bottom 10 classes by F1 bar chart.
- Optional "confidence" tab: histogram of `top1_prob` split by correct/incorrect;
  accuracy by confidence decile. Derived solely from the stored predictions CSV.
- Limitation callout: no full probability matrix, so no ROC/PR/calibration curves;
  no validation per-class data exists.

### Page 5 - Training performance and resources

- Summary table per experiment: epochs run, measured training time (sum of epoch
  seconds), wall clock (derived, marked), median and max epoch time, mean
  throughput, peak temperature, peak VRAM, peak RAM, min disk, early-stop flag.
- Epoch-duration chart with the E3 epoch-23 stall annotated (not truncated).
- GPU temperature per epoch (all six) plus optional high-frequency monitor chart
  (E2-E6 full; E1 partial, labelled with coverage window).
- VRAM allocated/reserved per epoch; RAM per epoch where recorded; disk where
  recorded.
- Throughput chart (`train_img_s`).
- Early-stopping panel: monitor metric, patience, best epoch, stop epoch,
  epochs without improvement, thermal threshold and observed maximum.
- Provenance legend: **Measured** (metrics/monitor), **Derived** (sums, wall
  clock), **Not recorded** (E1 RAM/disk, GPU util before 00:20:43).

---

## 10. Design system

- Font stack: `"Inter", "Segoe UI", system-ui, sans-serif`; monospace only for
  hashes and file paths.
- Background `#F7F8FA`; cards `#FFFFFF`; border `#E5E7EB`; primary text `#111827`;
  secondary `#6B7280`; accent `#2563EB`.
- Plotly template `plotly_white` with custom layout: no chart title duplication
  (section headings carry the title), light grid `#EEF0F3`, unified hover,
  horizontal legend above the plot, mode bar hidden.
- Max content width ~1400 px, responsive `st.columns` with `use_container_width`.
- No pie charts, no 3D, no gradients, no decorative icons beyond navigation.
- Every chart has an axis label with units and a one-line "what this shows" note.
- Tables use `st.dataframe` with explicit column configs and number formats.

---

## 11. Data validation strategy

`data/loader.py` performs these checks before returning a bundle; failure raises
`DashboardDataError(path, reason)` and the page renders a clear error block.

**Run bundle**
1. Run directory exists and matches the registry entry.
2. `metrics.csv`, `summary.json`, `config_resolved.json`, `model.json` exist.
3. Required metric columns present; optional columns handled as nulls.
4. Rows non-empty; epochs strictly increasing from 1.
5. `epochs_run` equals row count; `best_val_loss` equals minimum `val_loss`.
6. Best epoch equals `checkpoints/best.json:epoch`.
7. `config_resolved.json:_hash` equals the expected approved hash.

**Test bundle**
1. `eval_test.json`, `eval_test.cm.npy`, `predictions_test.csv` exist.
2. `split == "test"`, `n == 25250`.
3. `checkpoint_epoch` equals the registered best epoch.
4. `config_hash` equals the run config hash.
5. `class_names` length 101 and order identical to the manifest.
6. Matrix shape 101x101, integer, sum 25,250, diagonal <= row sums.
7. Per-class arrays length 101; support sums to 25,250.
8. Recomputed Top-1 / macro-F1 from the matrix match stored values within 1e-9.
9. Predictions row count 25,250; `correct` recomputation matches Top-1.

**Dataset overview**
1. Manifest has 101,000 rows, 101 classes, splits train/val/test.
2. Per-class counts 675/75/250; no duplicate relpaths.
3. Official meta lists contain 75,750 / 25,250 entries.

Any mismatch is shown, never silently repaired.

---

## 12. Tests (stdlib `unittest`, no pytest needed)

`dashboard\tests\test_loaders.py`
- All six registry entries resolve to existing run and eval directories.
- Required files present; metric columns valid; epoch counts 50/45/30/19/30/12.
- Epoch monotonicity; `epochs_run` == row count.
- Best epoch == argmin(val_loss) == `best.json` epoch, for all six.
- E1 optional RAM/disk columns are absent without raising.
- `lr_backbone` is null for E1/E2/E3/E5 and populated for E4_L3/E6_L3.
- Missing-file and malformed-column cases raise `DashboardDataError`.

`dashboard\tests\test_metrics.py`
- Stored Top-1 and macro-F1 recomputed from the 101x101 matrix with
  `food101.evaluation.metrics.metrics_from_confusion` agree within 1e-9.
- Stored Top-1 and macro-F1 recomputed from `predictions_test.csv` agree.
- Per-class support sums to 25,250; matrix sum is 25,250.
- Test metrics equal the values recorded in `integrity_after.json`.
- Test metrics equal the authoritative table in `FINAL_EVALUATION_REPORT.md`
  (six values, explicit assertion).
- Validation best-epoch metrics equal `summary.json` history at the best epoch.

`dashboard\tests\test_readonly.py`
- SHA-256 snapshot of the protected tree is identical before and after importing
  the data layer and loading every artefact.
- No file is created, deleted or modified under `outputs\`, `docs\`, `configs\`
  or `data\`.
- `torch` is not present in `sys.modules` after data-layer use.
- The dashboard registry contains exactly six experiments and no extra run.

Run command:

```powershell
D:\projet_dl\.venv\Scripts\python.exe -m unittest discover -s dashboard\tests -v
```

---

## 13. Read-only verification protocol

1. `python dashboard\tools\snapshot.py --out dashboard\.cache\before.json`
   hashes every file under `outputs\`, `docs\`, `configs\` and `data\`.
2. Run the tests and the Streamlit smoke test (headless, localhost health check).
3. `python dashboard\tools\snapshot.py --out dashboard\.cache\after.json`.
4. Compare snapshots; any added/removed/changed file outside
   `dashboard\.cache\` is a hard failure.
5. Record the comparison, dependency versions, test output and page smoke results
   in `docs\DASHBOARD_VERIFICATION_REPORT.md`.

The snapshot tool itself only reads the protected tree and writes its JSON inside
`dashboard\.cache\` (excluded by `dashboard\.gitignore`).

---

## 14. Implementation phases (after approval)

| Phase | Work | Verification |
|---|---|---|
| A | Scaffold `dashboard\`, registry, dataclasses, read-only loaders, validation | loader tests green |
| B | Add `components\` (layout, tables, charts) and shared design tokens | import/unit smoke |
| C | Implement Pages 1-3 | manual page review + metric cross-checks |
| D | Implement Pages 4-5 with limitation callouts | CM/metric consistency tests |
| E | Read-only snapshot, unittest suite, Streamlit headless smoke test | full suite + snapshot diff |
| F | Write README, dependency record, `DASHBOARD_VERIFICATION_REPORT.md` | final review |

Estimated effort: 1-2 working days, matching the Phase 0 dashboard feasibility
estimate. No GPU work is involved.

---

## 15. Proposed launch commands (after implementation)

```powershell
cd D:\projet_dl
.\.venv\Scripts\python.exe -m streamlit run dashboard\app.py
```

Optional deterministic/headless smoke check:

```powershell
.\.venv\Scripts\python.exe -m streamlit run dashboard\app.py `
  --server.headless true --server.port 8501
# health endpoint: http://localhost:8501/_stcore/health
```

No test image is served and no model is loaded by these commands.

---

## 16. Risks and mitigations

| Risk | Mitigation |
|---|---|
| Pandas/Streamlit conflicts with numpy 2.5.4 | Pin versions already validated on the machine; abort install on conflict rather than upgrading torch/numpy. |
| Accidental test-set access | No dataset paths in dashboard code; no torch import; no inference page; read-only snapshot test. |
| Streamlit writes into the repo | Only `dashboard\.cache\` is writable; snapshot test catches anything else. |
| 101x101 heatmap unreadable | Row-normalised view, reduced ticks, hover labels, top-confusion table, zoom selector. |
| E1 incomplete resource data misread | Explicit "not recorded" labels and partial-coverage annotation; no imputation. |
| Wall-clock ambiguity | Show measured training time and derived wall clock separately. |
| Wrong run directory selected | Registry pins the six official directory names; tests reject extra or missing runs. |

---

## 17. Decisions requested before implementation

1. **Approve dependency installation** in `.venv`: `streamlit==1.59.2`,
   `plotly==6.9.0`, `pandas==3.0.3`, with `--upgrade-strategy only-if-needed`.
2. **Approve the proposed `dashboard\` layout** and file list in section 8.
3. **Confirm optional scope** (default: all included unless declined):
   - dataset sample image on Page 1;
   - resolution profile from `dataset_dimensions.csv`;
   - confidence/decile analysis on Page 4;
   - on-demand checkpoint hash verification panel.
4. **Confirm exclusions**: no image prediction demo, no model inference, no test
   re-evaluation, no dashboard-triggered training.

Awaiting explicit approval. Until then, no dashboard code will be written, no
package will be installed, and no protected artefact will be touched.
