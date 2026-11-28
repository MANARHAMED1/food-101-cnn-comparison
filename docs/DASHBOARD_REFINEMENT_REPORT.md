# Dashboard refinement report

**Date:** 2026-11-18
**Scope:** Refinement of the Food-101 dashboard to the two course requirements
(`Évaluation des Performances`, `Comparaison des Modèles`).
**Plan of record:** the approved refinement plan in the conversation.
**Interpreter:** `D:\projet_dl\.venv\Scripts\python.exe` (Python 3.12.0)

**Status: complete and verified.** The dashboard now exposes three main pages aligned
with the course requirements plus a clearly secondary appendix. All 41 unit tests pass,
all six pages render with zero exceptions, and the protected experiment tree is
byte-identical.

---

## 1. Files changed

### Modified
- `dashboard/app.py` — navigation reorganised into two sections:
  `Course requirements` (Project Overview, Test Evaluation, Model Comparison) and
  `Appendix (optional)` (Training dynamics, Performance & resources,
  Methodological notes). `expanded=True` on the main section.
- `dashboard/views/comparison.py` — rewritten as the in-depth comparison page:
  design/strategy matrix, official test metrics, scratch-vs-frozen-vs-fine-tuned
  comparison with within-architecture deltas, per-experiment strengths and
  limitations, evidence-based conclusion for E6_L3, descriptive validation-vs-test
  panel.
- `dashboard/views/overview.py` — unchanged in structure; sample-image grid and
  resolution profile remain collapsed optional detail. (No content removed.)
- `dashboard/views/training.py`, `dashboard/views/resources.py` — page titles
  adjusted to `Training dynamics` and `Performance & resources` (content preserved).
- `dashboard/views/__init__.py` — updated export list.
- `dashboard/README.md` — page table rewritten to reflect the new navigation.
- `dashboard/tests/test_views.py` — new (7 tests: view imports, ranking order,
  best-model identity, strategy groups, finetuning improvement, artefact coverage,
  lowest validation loss).

### Added
- `dashboard/views/test_evaluation.py` — new Test Evaluation page: summary table of
  all six experiments with rank and a best-model marker, metric-selectable ranking
  chart, KPIs, selectable confusion matrix (experiment + normalised/counts +
  subset), most frequent confusions, per-class analysis in an expander, confidence
  analysis in a collapsed optional expander, methodological notes in a collapsed
  expander.
- `dashboard/views/notes.py` — new Appendix page with the methodological notes.
- `docs/DASHBOARD_REFINEMENT_REPORT.md` — this report.

### Removed
- `dashboard/views/evaluation.py` — migrated into `test_evaluation.py`; no
  re-export retained. All references updated (`app.py`, `views/__init__.py`).

### Unchanged
- `dashboard/config.py`, `dashboard/data/*`, `dashboard/components/charts.py`,
  `dashboard/components/layout.py`, `dashboard/components/tables.py`,
  `dashboard/assets/style.css`, `dashboard/requirements.txt`, and every artefact
  under `outputs/`, `data/`, `configs/`, `docs/` (except this report).

---

## 2. Requirement mapping

| Course requirement | Where it lives now |
|---|---|
| Évaluation des Performances — evaluate on the test set and summarise in comparative tables | Test Evaluation (page 2): summary table of all six with rank, loss, Top-1, Top-5, Macro-F1; best model highlighted; selectable confusion matrix; per-class analysis |
| Comparaison des Modèles — in-depth comparison, advantages/disadvantages, strengths/weaknesses | Model Comparison (page 3): design/strategy matrix, strategy comparison, strengths/limitations table, evidence-based conclusion for E6_L3 |
| Project objective, dataset overview, architectures, configurations, best model | Project Overview (page 1) |
| Hardware, epoch logs, confidence stay secondary | Appendix (3 pages) + collapsed expanders |

---

## 3. Tests executed and results

Command:

```powershell
cd D:\projet_dl
.\.venv\Scripts\python.exe -m unittest discover -s dashboard\tests -v
```

Result: **41 tests, all pass, 8.5 s** (`Ran 41 tests in 8.534s` / `OK`, exit code 0).

Breakdown:
- `test_loaders.py` — 18 (registry, schema, invariants, E1 gaps, monitors, wall clock, failure modes)
- `test_metrics.py` — 10 (confusion matrices, recomputed metrics, predictions, report values, validation source)
- `test_readonly.py` — 6 (protected tree, no torch, registry, checkpoint hashes, sample grid, resolution profile)
- `test_views.py` — 7 (view imports, ranking order `E6_L3, E4_L3, E2, E1, E5, E3`, best model identity, strategy groups, fine-tuning improvement, artefact coverage, lowest validation loss)

New tests added in this refinement:
- `test_view_imports` (all six pages import and expose `render`)
- `test_ranking_order_by_test_top1`
- `test_best_model_is_e6_l3`
- `test_strategy_groups_are_complete_and_disjoint`
- `test_finetuning_improves_over_frozen_within_architecture`
- `test_all_six_experiments_have_test_artefacts`
- `test_e6_has_lowest_validation_loss`

---

## 4. Page-by-page visual review (AppTest + live browser)

All six pages rendered through `AppTest` with the real data layer, zero exceptions
and zero errors:

| Page | Exceptions | Errors | Charts | Tables | Tabs | Expanders |
|---|---:|---:|---:|---:|---:|---:|
| Project Overview | 0 | 0 | 2 | 2 | — | 2 |
| Test Evaluation | 0 | 0 | 6 | 4 | 2 | 2 |
| Model Comparison | 0 | 0 | 1 | 5 | — | 0 |
| Training dynamics | 0 | 0 | 3 | 2 | — | 0 |
| Performance & resources | 0 | 0 | 9 | 2 | — | 0 |
| Methodological notes | 0 | 0 | 0 | 0 | — | 0 |

Live server (port 8502) verification:
- `GET /_stcore/health` → **200** `ok`
- All six sidebar entries clicked successfully; each page's title and key content
  appeared; zero `stException` elements; zero console errors.
- Test Evaluation summary table renders with `★ Best` on the E6_L3 row; confusion
  matrix (20-class subset) and per-class download button present; confidence and
  methodological-notes expanders present and collapsed by default.
- Model Comparison renders the design matrix, test-metrics table, strategy table
  with within-architecture deltas, strengths/limitations table and the E6_L3
  conclusion.
- The only on-page alert is the intended E6_L3 checkpoint-decision note on the
  overview.

Server stopped after verification (port 8502 closed).

---

## 5. Protected-artifact integrity verification

```powershell
.\.venv\Scripts\python.exe dashboard\tools\snapshot.py --out dashboard\.cache\refine_before.json
# 41 tests + 6 page renders + browser verification
.\.venv\Scripts\python.exe dashboard\tools\snapshot.py --out dashboard\.cache\refine_after.json `
  --compare dashboard\.cache\refine_before.json
```

Output:

```
284 protected files hashed -> dashboard\.cache\refine_before.json
284 protected files hashed -> dashboard\.cache\refine_after.json
Protected tree unchanged: no added, removed or modified files.
```

Exit code 0. No checkpoint, configuration, split manifest, run directory, monitor
file, queue log, evaluation artefact or prior report was added, removed or modified.
The only protected-tree change made by this task is this report file itself.

Re-running the comparison after this report was written gives exactly one
difference, and it is the authorised one:

```
285 protected files hashed -> dashboard\.cache\refine_final.json
PROTECTED TREE CHANGED:
  added: docs/DASHBOARD_REFINEMENT_REPORT.md
```

No other file differs by content, size or path.

---

## 6. Scientific guardrails honoured

- Read-only: no training, no validation inference, no test evaluation, no
  prediction regeneration, no checkpoint or config write.
- No test image decoded; the sample grid still uses `split == 'train'` rows only.
- No torch import anywhere in `dashboard/` (asserted by a test).
- Validation and test results remain in separate sections and tables; the
  validation-vs-test panel is labelled descriptive.
- Ranking is derived from stored test metrics; strengths/limitations statements
  reference recorded quantities (parameters, epochs, metrics, training time,
  early stopping). No inference-speed, efficiency or generalisation claims are made.
- Missing measurements (E1 RAM/disk) still read "Not recorded".
- E3 epoch-23 stall (10,044.4 s vs 139.1 s median) remains visible and annotated.
- All six experiments represented accurately in every summary table.

---

## 7. Launch command

```powershell
cd D:\projet_dl
.\.venv\Scripts\python.exe -m streamlit run dashboard\app.py
```

Re-run the checks:

```powershell
cd D:\projet_dl
.\.venv\Scripts\python.exe -m unittest discover -s dashboard\tests -v
```