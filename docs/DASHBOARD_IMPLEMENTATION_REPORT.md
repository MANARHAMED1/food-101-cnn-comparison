# Dashboard implementation report

**Date:** 2026-11-18
**Scope:** Phase 2 read-only experiment dashboard for the completed Food-101 study.
**Location:** `D:\projet_dl\dashboard\`
**Interpreter:** `D:\projet_dl\.venv\Scripts\python.exe` (Python 3.12.0)
**Plan of record:** `docs/DASHBOARD_IMPLEMENTATION_PLAN.md`
**Dependency record:** `docs/DASHBOARD_DEPENDENCY_INSTALL_REPORT.md`

**Status: complete and verified.** The dashboard loads all six official runs, all
six stored test evaluations and all supporting artefacts, renders five pages with
zero exceptions, passes 34 unit tests, and leaves the protected experiment tree
byte-identical.

---

## 1. What was built

A Streamlit + Plotly + pandas application contained entirely inside `dashboard/`.
The data layer, the presentation layer and the page logic are separate modules;
`dashboard/app.py` is a thin entry point.

| File | Lines | Role |
|---|---:|---|
| `app.py` | 69 | Entry point: page config, CSS injection, load-once, `st.navigation`, error gate |
| `config.py` | 298 | Pinned registry of the six run directories, pinned config hashes, dataset constants, design tokens, report metric constants |
| `data/models.py` | 281 | Frozen dataclasses: `RunData`, `TestData`, `DatasetSummary`, `WallClock`, `DashboardData` |
| `data/loader.py` | 673 | Read-only loaders plus schema and invariant validation |
| `data/cache.py` | 129 | `st.cache_data` wrappers keyed by artefact mtime/size (memory only) |
| `data/integrity.py` | 107 | SHA-256 snapshot/compare and the checkpoint hash panel |
| `data/metrics_ref.py` | 32 | Loads the project's numpy-only `evaluation/metrics.py` by path, so `food101.data` (torch) is never imported |
| `data/errors.py` | 18 | `DashboardDataError` / `DashboardIntegrityError` |
| `components/charts.py` | 646 | All Plotly figure builders (pure functions, no I/O) |
| `components/layout.py` | 103 | Page shell, metric cards, callouts, provenance legend, sidebar |
| `components/tables.py` | 92 | Table and number formatting helpers |
| `views/overview.py` | 241 | Page 1 — Project Overview |
| `views/training.py` | 182 | Page 2 — Training Analysis |
| `views/comparison.py` | 232 | Page 3 — Model Comparison |
| `views/evaluation.py` | 277 | Page 4 — Evaluation Analysis |
| `views/resources.py` | 218 | Page 5 — Training Performance and Resources |
| `tests/test_loaders.py` | 149 | 18 loader / registry / schema tests |
| `tests/test_metrics.py` | 126 | 10 metric, confusion-matrix and per-class tests |
| `tests/test_readonly.py` | 70 | 6 read-only guarantee tests |
| `tools/snapshot.py` | 66 | Standalone protected-tree snapshot CLI |
| `assets/style.css` | 131 | Typography, spacing, metric cards, provenance chips |
| `README.md` | 95 | Usage, data sources, guarantees, limitations |
| `requirements.txt` | 12 | The three installed dashboard packages |

Total: **4,297 lines** across 28 text files. No file outside `dashboard/` was
created except this report.

### Pages

1. **Project Overview** — dataset composition from the manifest, best model and
   its stored test metrics, the E6_L3 checkpoint decision explained, three
   architectures with recorded parameter counts, the six-configuration matrix,
   methodology, and two optional panels (training-split sample images, measured
   resolution profile).
2. **Training Analysis** — train/validation loss and Top-1 curves, star markers at
   each selected checkpoint, learning-rate curves (head solid, backbone dashed
   where recorded), best-versus-final epoch table and the full per-epoch table.
3. **Model Comparison** — section A validation (model selection), section B test
   (single authorised pass), section C a clearly labelled descriptive delta. The
   two sources never share a table or a chart.
4. **Evaluation Analysis** — 101×101 confusion matrix (row-normalised or counts,
   with 20-class subsets), per-class precision/recall/F1 with search, ordering,
   CSV download and best/worst charts, most frequent confusions, and validated
   confidence and confidence-bin analysis from the stored predictions.
5. **Training Performance and Resources** — measured training time, derived wall
   clock and a timeline, per-epoch duration with the E3 epoch-23 stall annotated
   at full scale, high-frequency monitor traces, VRAM/RAM/disk per epoch, and the
   early-stopping and thermal-guard table.

---

## 2. Dependency state

Installed under the approved Option B and verified again at the end of this task.

| Check | Result |
|---|---|
| Installed distributions | 45 (16 pre-existing + 29 new); `pip` itself is the 46th `importlib` entry and is not counted by `pip freeze` |
| Packages changed by the install | **0** |
| Packages missing after the install | **0** |
| `pip check` | **No broken requirements found** |
| `streamlit` | **1.67.0** |
| `plotly` | **6.9.0** |
| `pandas` | **3.0.3** |
| `numpy` | **2.5.4** (unchanged) |
| `pillow` | **13.0.0** (unchanged) |
| `torch` | **2.7.1+cu118** (unchanged, unchanged CUDA 11.8 build) |
| `torchvision` | **0.22.1+cu118** (unchanged) |
| `altair` / `pyarrow` | 6.3.0 / 26.0.1 (pulled in by Streamlit) |

Streamlit 1.67.0 declares `pillow<14`, which is why it was chosen: the alternative
1.59.2 would have forced a Pillow downgrade from 13.0.0. No package was
uninstalled, downgraded or upgraded during this task, and nothing was installed by
the dashboard at runtime.

---

## 3. How the read-only guarantee is enforced

The guarantee is structural, not editorial.

- Every artefact is opened in read mode (`pd.read_csv`, `json.load`,
  `csv.DictReader`, `np.load(..., allow_pickle=False)`, `open(..., "r")`).
- The predicates that could write are outside the protected tree and were audited:
  - `tools/snapshot.py` writes only to the `--out` path it is given;
  - `views/evaluation.py` builds the CSV download in memory for the browser;
  - the two `write_text` calls in `tests/test_loaders.py` are inside
    `tempfile.TemporaryDirectory()`.
- No `torch`, `torchvision`, `food101.models` or `food101.training` import exists
  anywhere in `dashboard/`; a test asserts this against `sys.modules` after a full
  load.
- Caching is in memory only. `st.cache_data` entries are keyed by a signature built
  from the mtime and size of every consumed artefact, so a replaced file
  invalidates the entry without anything being written to disk.
- Integrity is checked before anything is displayed:
  - each `config_resolved.json` `_hash` must equal the value pinned in
    `config.py`, and the evaluation's `config_hash` must equal it too;
  - `checkpoints/best.json` must point at the minimum-validation-loss epoch;
  - `metrics.csv` epochs must be a contiguous `1..N` sequence and must agree with
    `summary.json` (`epochs_run`, `best_val_loss`, history length and epochs);
  - each confusion matrix must be `(101, 101)` integer, sum to 25,250, and match
    the JSON copy in `eval_test.json` exactly;
  - Top-1, macro-F1, macro-precision, macro-recall and every per-class array are
    recomputed from the confusion matrix and must match the stored values to
    1e-9;
  - per-class support must equal both the confusion-matrix row sums and 25,250;
  - `predictions_test.csv` must reproduce the stored Top-1 exactly and the stored
    Top-5 within 1e-9, and its `correct` flag must equal `label == pred_label`.
- If any check fails the app shows the offending path and reason and calls
  `st.stop()`. It never imputes, repairs or regenerates a value.
- The only image reads are the optional sample grid, and that grid is built solely
  from manifest rows whose `split` is `"train"` (asserted by a test). No test image
  is opened or decoded anywhere.

---

## 4. Data verification results

All six runs load from their pinned directories with the recorded epoch counts and
minimum-validation-loss checkpoints.

| Experiment | Run directory | Epochs run | Best epoch | Test loss | Test Top-1 | Test Top-5 | Test Macro-F1 |
|---|---|---:|---:|---:|---:|---:|---:|
| E1 | `E1_scratch_L0_20261117-223600_b441dc05` | 50 | 46 | 1.151234 | 69.44% | 90.04% | 69.25% |
| E2 | `E2_scratch_L0_20261118-012258_b519db3e` | 45 | 37 | 1.145279 | 69.55% | 90.51% | 69.41% |
| E3 | `E3_frozen_L0_20261118-033459_63bf0c67` | 30 | 27 | 1.586038 | 58.62% | 83.44% | 57.94% |
| E4_L3 | `E4_finetune_L3_20261118-073016_abb4744f` | 19 | 11 | 1.087235 | 70.86% | 91.24% | 70.82% |
| E5 | `E5_frozen_L0_20261118-082659_1fcb6b1d` | 30 | 30 | 1.379807 | 63.39% | 86.80% | 63.08% |
| E6_L3 | `E6_finetune_L3_20261118-093917_d6dc9adc` | 12 | 4 | 0.917208 | 75.19% | 92.88% | 75.17% |

Test columns are the authoritative values from
`outputs/eval/test/<EXP>/eval_test.json` and match
`docs/FINAL_EVALUATION_REPORT.md` to within 5e-7 (asserted by a test).

Verified artefacts:

- six `metrics.csv` files (186 epoch rows in total) with contiguous epochs;
- six `summary.json`, six `config_resolved.json` (hashes match the pinned values
  and the evaluation hashes), six `model.json`, six `run_settings.json`, six
  `checkpoints/best.json`;
- six `eval_test.json` plus six `eval_test.cm.npy`, each summing to 25,250 and
  consistent with its JSON matrix;
- six `predictions_test.csv` (25,250 rows each) reproducing the stored Top-1 and
  Top-5;
- six monitor CSVs (12,391 samples in total), with E1 flagged as partial coverage;
- `outputs/queue/queue.log` for the derived wall clock, `data/splits/splits.csv`
  for class order and split counts, `docs/dataset_dimensions.csv` for the optional
  resolution profile.

Selected model: **E6_L3**, the lowest recorded validation loss. Its selected
checkpoint is epoch 4. Epoch 10 reached a higher validation Top-1 (73.02%) but a
worse validation loss (1.2927 versus 1.1813), so it is presented as diagnostic
only — the overview and comparison pages say so explicitly.

### Specified edge cases

| Requirement | Implementation | Verified |
|---|---|---|
| E1 missing RAM/disk must read "Not recorded" | `RunData.has_ram` / `has_disk` are `False` because the columns are absent; the resource table and the RAM callout render "Not recorded" | Yes — table cell and warning both checked |
| E3 epoch-23 stall visible and annotated | Epoch duration is never clipped; the point is annotated "E3 epoch 23 stall · 10,044.4 s ≈ 72× median" and a callout repeats it | Yes — annotation and number present in the rendered figure spec |
| Measured versus derived distinguished | Provenance chips (Measured / Derived / Not recorded / Annotated outlier), column names such as "Training time (measured)" and "Wall clock (derived)", and source lines | Yes |
| Validation and test kept separate | Separate page sections, separate tables, separate charts; no combined table exists | Yes |
| Confidence analysis descriptive only | Banner states no model is loaded and no inference is run; footnote states full probability vectors were not saved, so ROC/PR/calibration are impossible | Yes |
| Sample images training split only | Manifest filter `split == "train"`, asserted by a test | Yes |

---

## 5. Test results

Command:

```powershell
cd D:\projet_dl
.\.venv\Scripts\python.exe -m unittest discover -s dashboard\tests -v
```

Result: **34 tests, all pass, 6.8 s** (`Ran 34 tests in 6.757s` / `OK`, exit code 0).
`unittest` is used deliberately; pytest was not installed.

### Loaders, registry and schema (18)

- `test_registry_has_exactly_six_official_experiments`
- `test_run_and_eval_directories_exist`
- `test_epoch_counts` — 50/45/30/19/30/12
- `test_epochs_are_contiguous`
- `test_best_epoch_is_minimum_validation_loss`
- `test_required_metric_columns_present`
- `test_e1_has_no_ram_or_disk_measurements`
- `test_e2_to_e6_record_ram_and_disk`
- `test_backbone_learning_rate_only_for_two_group_runs` — exactly `{E4_L3, E6_L3}`
- `test_config_hashes_are_pinned_and_match_evaluations`
- `test_test_checkpoint_is_the_selected_best_epoch`
- `test_class_order_matches_manifest`
- `test_monitor_coverage`
- `test_wall_clock_is_derived_and_plausible`
- `test_missing_run_directory_raises`
- `test_malformed_metrics_raises`
- `test_non_contiguous_epochs_raise`
- `test_dataset_summary_counts` — 68,175 / 7,575 / 25,250

### Metrics, confusion matrices and per-class data (10)

- `test_confusion_matrix_shape_dtype_and_total`
- `test_npy_matrix_matches_json_matrix`
- `test_recomputed_metrics_match_stored_values`
- `test_per_class_frame_matches_arrays`
- `test_predictions_reproduce_top1_and_top5`
- `test_test_metrics_match_final_evaluation_report`
- `test_integrity_recorded_metrics_match_evaluation`
- `test_validation_best_row_matches_summary_history`
- `test_selected_model_has_lowest_validation_loss`
- `test_dataset_summary_is_a_dataset_summary`

### Read-only guarantees (6)

- `test_protected_tree_unchanged_by_full_load` — hashes 283 files before and after
- `test_no_torch_import`
- `test_registry_is_exactly_the_six_official_runs`
- `test_recorded_checkpoint_hashes_still_match`
- `test_sample_grid_uses_training_split_only`
- `test_resolution_profile_is_measured`

---

## 6. Application verification

### Component-level (Streamlit `AppTest`)

All five views were rendered through `AppTest` with the real data layer.

| View | Exceptions | Errors | Charts | Tables | Tabs | Widgets |
|---|---:|---:|---:|---:|---:|---|
| Project Overview | 0 | 0 | 2 | 2 | – | 8 sample images |
| Training Analysis | 0 | 0 | 3 | 2 | – | multiselect, 2 toggles, selectbox |
| Model Comparison | 0 | 0 | 10 | 3 | – | – |
| Evaluation Analysis | 0 | 0 | 5 | 3 | 3 | 3 selectboxes, segmented control, download button |
| Training Performance & Resources | 0 | 0 | 9 | 2 | – | selectbox, toggle |

Widget variants exercised: single-experiment training view with post-best
shading, confusion matrix switched to counts with the 20-most-confused subset,
experiment switched to E1, logarithmic duration axis. Each produced 0 exceptions.

### Live server (headless)

```powershell
.\\.venv\\Scripts\\python.exe -m streamlit run dashboard\app.py `
  --server.headless true --server.port 8501 --browser.gatherUsageStats false
```

- `GET /_stcore/health` → **200** with body `ok`
- `GET /` → **200**, 7,863-byte shell
- Sidebar reported "6/6 experiments loaded", selected model `E6_L3`, "READ-ONLY"
- All five pages were navigated in the in-app browser: page titles appeared, zero
  `stException` elements, zero console errors
- Confirmed on screen: 8 training-split sample images in the Overview vault, the
  E6_L3 checkpoint-decision note, the E3 epoch-23 stall callout, and
  "Not recorded" for E1 RAM and disk
- The server was stopped afterwards: port 8501 has no listener and the health
  endpoint is unreachable

`AppTest.switch_page` cannot resolve the callable `st.Page(...)` entries used by
`st.navigation`, so page switching was verified twice: by rendering each view
directly through `AppTest.from_string`, and by real navigation clicks against the
running server.

---

## 7. Protected-tree verification

```powershell
.\\.venv\\Scripts\\python.exe dashboard\tools\snapshot.py --out dashboard\.cache\final_before.json
# 34 tests + five page renders
.\\.venv\\Scripts\\python.exe dashboard\tools\snapshot.py --out dashboard\.cache\final_after.json `
  --compare dashboard\.cache\final_before.json
```

Output:

```
283 protected files hashed -> D:\projet_dl\dashboard\.cache\final_before.json
283 protected files hashed -> D:\projet_dl\dashboard\.cache\final_after.json
Protected tree unchanged: no added, removed or modified files.
```

Exit code 0. The snapshot covers `outputs/`, `docs/`, `configs/` and `data/` by
SHA-256. Both snapshot JSON files live in `dashboard/.cache/`, which is inside the
dashboard directory and git-ignored.

Re-running the comparison after this report was written gives exactly one
difference, and it is the authorised one:

```
284 protected files hashed -> D:\projet_dl\dashboard\.cache\final_post_report.json
PROTECTED TREE CHANGED:
  added: docs/DASHBOARD_IMPLEMENTATION_REPORT.md
```

No other file differs by content, size or path.

Consequently: no checkpoint, configuration, split manifest, run directory, monitor
file, queue log, evaluation artefact or previously written official report was
added to, removed, or modified. The only protected-tree change made by this task is
this report file itself, which the task explicitly requested.

Explicitly not done: no training, no validation run, no inference, no re-scoring,
no test-image access, no prediction regeneration, no checkpoint rewrite, no config
edit, no package installation.

---

## 8. Launch command

Run from the project root with the project virtual environment:

```powershell
cd D:\projet_dl
.\.venv\Scripts\python.exe -m streamlit run dashboard\app.py
```

Streamlit serves `http://localhost:8501` and opens a browser tab.

Headless variant (as used for verification):

```powershell
cd D:\projet_dl
.\.venv\Scripts\python.exe -m streamlit run dashboard\app.py `
  --server.headless true --server.port 8501 --browser.gatherUsageStats false
```

Re-run the checks:

```powershell
cd D:\projet_dl
.\.venv\Scripts\python.exe -m unittest discover -s dashboard\tests -v
```

---

## 9. Known limitations

1. **No validation predictions were recorded.** Per-class validation analysis,
   a validation confusion matrix or validation confidence curves cannot be built
   without re-running validation, which is out of scope. Only the test split has
   per-class artefacts.
2. **No full test probability matrix.** `predictions_test.csv` stores only the
   top-1 probability and the top-5 class names, so ROC, precision-recall and
   calibration curves are impossible. The dashboard says so on the page rather
   than approximating them.
3. **E1 instrumentation gap.** E1's `metrics.csv` has no `ram_used_gib`,
   `ram_total_gib` or `disk_free_gib` columns, and its monitor covers only
   00:20:43–01:18:35. Every affected cell reads "Not recorded"; nothing is
   interpolated.
4. **Derived wall clock.** E1's wall clock (8,730 s ≈ 2 h 25 m 30 s) is derived
   from the `env.json` start timestamp and the last thermal sample, because the
   queue log format differed for that run; E2–E6 use the queue log's
   STARTING/finished timestamps. Both are labelled derived, not measured.
5. **E3 epoch-23 stall.** 10,044.4 s against a 139.1 s median inflates E3's mean
   epoch time. The dashboard keeps the value at full scale, annotates it, and
   reports the median alongside the mean rather than trimming the outlier.
6. **`queue_status.json` for E4 is incomplete** because of a documented
   orchestrator false stop. The run directory and queue log are complete, and they
   are the only sources used.
8. **Single test pass.** The test split is consumed and was evaluated exactly once
   per model. The dashboard reads those stored values; it cannot produce new ones,
   and no uncertainty interval is claimed beyond what the stored artefacts
   support.
