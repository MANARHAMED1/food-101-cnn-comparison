# Food-101 Experiment Dashboard (Phase 2)

Read-only Streamlit dashboard for the completed Food-101 experiment matrix
(E1–E6). It visualises recorded artefacts only: no training, no inference, no
test-set access and no PyTorch import.

## Launch

From the project root, using the project virtual environment:

```powershell
cd D:\projet_dl
.\.venv\Scripts\python.exe -m streamlit run dashboard\app.py
```

Streamlit opens `http://localhost:8501` in the browser.

Headless smoke check:

```powershell
.\.venv\Scripts\python.exe -m streamlit run dashboard\app.py `
  --server.headless true --server.port 8501
# health: http://localhost:8501/_stcore/health
```

## Pages

### Course requirements (main navigation)

| Page | Contents |
|---|---|
| Project Overview | Objective, dataset overview, three architectures, six configurations, best model and its official test performance. |
| Test Evaluation | Summary table of all six experiments (loss, Top-1, Top-5, Macro-F1), model ranking, best model highlighted, selectable confusion matrix, per-class analysis and optional confidence analysis. |
| Model Comparison | Design/strategy matrix, official test metrics, scratch vs frozen vs fine-tuned comparison, per-experiment strengths and limitations, evidence-based conclusion for E6_L3. |

### Appendix (secondary)

| Page | Contents |
|---|---|
| Training dynamics | Training/validation curves, learning rates, best-vs-final epoch, per-epoch table. |
| Performance & resources | Durations, wall clock, epoch stalls (E3 epoch 23 annotated), monitors, VRAM/RAM/disk, early stopping, thermal guard. |
| Methodological notes | What was and was not recorded; read-only statement. |

## Data sources

Everything is read from the existing project tree:

- `outputs/runs/<RUN>/metrics.csv`, `summary.json`, `config_resolved.json`, `model.json`, `run_settings.json`, `checkpoints/best.json`, `env.json`
- `outputs/eval/test/<EXP>/eval_test.json`, `eval_test.cm.npy`, `predictions_test.csv`, `integrity_after.json`
- `outputs/monitors/<EXP>_monitor.csv` and E1's `outputs/runs/.../monitor_system.csv`
- `outputs/queue/queue.log` (derived wall clock)
- `data/splits/splits.csv` (class order, split counts)
- `docs/dataset_dimensions.csv` (optional resolution profile)

Test metrics always come from `eval_test.json`. Validation metrics always come
from the training artefacts. The two sources never share a table or chart.

## Read-only guarantees

- Only read modes are used (`open(..., "r")`, `csv.DictReader`, `json.load`, `numpy.load`, `pandas.read_csv`).
- The only optional image reads are training-split sample images (`split == "train"` in the manifest).
- No test image is opened or decoded.
- No model, checkpoint or dataset is written; no prediction is regenerated.
- Caching is in memory only (`st.cache_data`, keyed by artefact mtime/size).
- `torch` is never imported; a unit test asserts this.
- A unit test hashes the protected tree before and after loading every artefact and fails on any change.

## Tests

```powershell
cd D:\projet_dl
.\.venv\Scripts\python.exe -m unittest discover -s dashboard\tests -v
```

The suite covers:

- all six experiments load with the recorded epoch counts and best epochs;
- config hashes match the pinned values and the evaluation hashes;
- confusion matrices match their `.npy` copies, sum to 25,250 and reproduce the stored Top-1 and macro-F1;
- per-class arrays reproduce the confusion matrix and support;
- predictions reproduce the stored Top-1 and Top-5;
- reported test metrics match `docs/FINAL_EVALUATION_REPORT.md`;
- E1's missing RAM/disk columns are handled without imputation;
- `torch` is absent from `sys.modules`;
- the protected tree is byte-identical after a full load.

## Protected-tree snapshot

```powershell
.\.venv\Scripts\python.exe dashboard\tools\snapshot.py --out dashboard\.cache\before.json
# ... run the dashboard / tests ...
.\.venv\Scripts\python.exe dashboard\tools\snapshot.py --out dashboard\.cache\after.json `
  --compare dashboard\.cache\before.json
```

Exit code 1 means a protected file was added, removed or modified.

## Known limitations

- No validation predictions or validation confusion matrix were recorded, so per-class validation analysis is not possible.
- Only top-1 probability and top-5 class names are stored, so ROC/PR/calibration curves cannot be produced.
- E1 has no RAM/disk columns and only partial monitor coverage; these cells read "Not recorded".
- E4's `queue_status.json` entry is incomplete due to a documented orchestrator false stop; the run artefacts and queue log are complete and are what the dashboard uses.
