# Project Directory Map

**Project:** Food-101 CNN comparison (E1-E6)
**Documented snapshot:** `main`, commit `62728c1`
**Map date:** 2026-11-30
**Scope:** every directory and file that matters, with the distinction between
versioned evidence and local-only artefacts.

---

## 1. How to read this map

Two labels are used throughout:

| Label | Meaning |
|---|---|
| **Committed** | Tracked by git at commit `62728c1`; present in a fresh clone |
| **Local-only** | Present on the reference machine but deliberately not tracked |

The repository contains **146 tracked files** at the documented commit. The
working tree on the reference machine additionally contains the virtual
environment, the Food-101 images, training outputs and two PDF exports that
embed local absolute paths.

`outputs/` and the dataset are **not** in git. The dashboard and the result
reproduction steps therefore need the local artefacts described in Section 8.

---

## 2. Root tree

```text
D:\projet_dl\
├── .git\                          git metadata (not part of the snapshot)
├── .gitignore                     committed; excludes outputs, caches, secrets, PDFs
├── .pip-cache\                    local-only pip cache
├── .streamlit\
│   └── config.toml                committed; Streamlit server/theme settings
├── .tmp\                          local-only scratch space (probes, verification)
├── .venv\                         local-only Python 3.12 environment
├── Food101_Hardware_Feasibility_Audit.pdf   local-only PDF export (gitignored)
├── README.md                      committed; project overview, results, quick start
├── requirements.txt               committed; full Python dependency set
├── configs\                       committed; 10 YAML experiment definitions
├── dashboard\                     committed; read-only Streamlit application
├── data\
│   └── splits\
│       └── splits.csv             committed; canonical 101,000-row manifest
├── docs\                          committed reports, evidence CSVs, figures, this map
├── food101_claude_code_handoff\   committed; design and decision documents
├── outputs\                       local-only; runs, evaluations, monitors, queue logs
├── reports\
│   └── food101_audit_report.html  committed; standalone HTML audit report
├── scripts\                       committed; train, evaluate, queue, monitor, verify
└── src\
    └── food101\                   committed; the library
```

The Food-101 images themselves live outside the repository at
`D:\datasets\food-101` (path configured through `data.root`). They are never
copied into the project tree.

---

## 3. `configs/` - experiment definitions

All ten YAML files are committed.

| File | Official | Family | Initialisation | Strategy |
|---|---|---|---|---|
| `E1.yaml` | Yes | `e1` | random | scratch, L0 |
| `E2.yaml` | Yes | `mobilenet_v2` | random | scratch, L0 |
| `E3.yaml` | Yes | `mobilenet_v2` | ImageNet-1k | frozen, L0 |
| `E4_L1.yaml` | No | `mobilenet_v2` | ImageNet-1k | partial fine-tune, L1 |
| `E4_L2.yaml` | No | `mobilenet_v2` | ImageNet-1k | partial fine-tune, L2 |
| `E4_L3.yaml` | Yes | `mobilenet_v2` | ImageNet-1k | full fine-tune, L3 |
| `E5.yaml` | Yes | `efficientnet_b0` | ImageNet-1k | frozen, L0 |
| `E6_L1.yaml` | No | `efficientnet_b0` | ImageNet-1k | partial fine-tune, L1 |
| `E6_L2.yaml` | No | `efficientnet_b0` | ImageNet-1k | partial fine-tune, L2 |
| `E6_L3.yaml` | Yes | `efficientnet_b0` | ImageNet-1k | full fine-tune, L3 |

The six official names are enforced by `OFFICIAL_CONFIGS` in
`src/food101/config.py`. `scripts/train.py` refuses the four exploratory files
unless `--allow-nonofficial` is passed.

---

## 4. `src/food101/` - library

18 committed Python files.

```text
src/food101/
├── __init__.py
├── config.py                 YAML merge, approved constants, guard rails, hashing
├── data/
│   ├── __init__.py           public exports
│   ├── dataset.py            Food101Dataset: lazy JPEG, forced RGB
│   ├── loaders.py            DataLoader policy and worker seeding
│   ├── splits.py             manifest build/reproduce/load/hash
│   └── transforms.py         train and evaluation transforms
├── evaluation/
│   ├── __init__.py
│   └── metrics.py            confusion matrix, Top-k, macro metrics
├── models/
│   ├── __init__.py
│   ├── e1.py                 CustomCNN (1,199,173 parameters)
│   └── factories.py          build_model, freezing, BN policy, optimizer, scheduler
├── training/
│   ├── __init__.py
│   ├── checkpoint.py         save/load/restore, RNG state
│   └── engine.py             train_one_epoch, evaluate, fit
└── utils/
    ├── __init__.py
    ├── runctx.py             seeding, run directories, env metadata, CSV/log
    └── thermal.py            GPU/RAM/disk sampling, ThermalStop
```

### Key symbols by file

| File | Main symbols |
|---|---|
| `config.py` | `load_config`, `resolve_config`, `validate_config`, `describe`, `OFFICIAL_CONFIGS`, `OFFICIAL_SIGNATURES`, `APPROVED`, `DEFAULTS` |
| `data/dataset.py` | `Food101Dataset` |
| `data/loaders.py` | `make_loader`, worker seed helper |
| `data/splits.py` | `build_manifest`, `write_manifest`, `load_manifest`, `verify_reproduction`, `subset`, `sha256_file`, `EXPECTED_COUNTS`, `EXPECTED_SHA256` |
| `data/transforms.py` | `build_train_transform`, `build_eval_transform` |
| `evaluation/metrics.py` | `confusion_matrix`, `topk_correct`, `macro_f1`, metric aggregation |
| `models/e1.py` | `CustomCNN` |
| `models/factories.py` | `build_model`, `configure_trainable`, `apply_bn_policy`, `set_train_mode`, `build_optimizer`, `build_scheduler`, `param_report`, `bn_report`, `weights_provenance`, `UNFREEZE_SLICES`, `WEIGHTS` |
| `training/checkpoint.py` | `save_checkpoint`, `load_checkpoint`, `restore` |
| `training/engine.py` | `train_one_epoch`, `evaluate`, `fit`, `gpu_peak_mib` |
| `utils/runctx.py` | `seed_all`, `create_run_dir`, `env_metadata`, `write_json`, `CsvLogger`, `Tee` |
| `utils/thermal.py` | `ThermalMonitor`, `ThermalStop`, `query_system` |

---

## 5. `scripts/` - executable entry points

8 committed files.

| File | Purpose | Main guard |
|---|---|---|
| `train.py` | Train one YAML config; resume; thermal handling; summary | official-config check, AC power check, checkpoint hash check |
| `evaluate.py` | Validation or final test evaluation; predictions CSV | `--confirm-final-test` for `--split test` |
| `run_queue.py` | Sequential E2 -> E3 -> E4_L3 -> E5 -> E6_L3 queue | pre-flight, cooldown, watcher, stop-on-failure |
| `monitor_gpu.py` | Standalone 1 Hz GPU/RAM/disk CSV logger | warns below 5 GiB free |
| `verify_phase1.py` | S0-S19 pipeline verification suite | sections can be selected |
| `post_e1_checks.py` | Post-E1 integrity checks | read-only |
| `_audit_collect.py` | Helper that collects audit data | internal |
| `_postrestart_check.py` | Post-restart environment check | internal |

`scripts/run_queue.py` is the orchestrator used for the real E2-E6 block. It
runs one experiment at a time and never retries or resumes automatically.

---

## 6. `dashboard/` - read-only Streamlit application

35 committed files plus a local Chrome cache.

```text
dashboard/
├── .gitignore                 excludes .cache/
├── README.md                  dashboard-specific notes
├── __init__.py
├── app.py                     entry point, st.navigation, integrity gate
├── config.py                  paths, experiment registry, expected hashes, constants
├── requirements.txt
├── assets/
│   ├── style.css
│   └── figures/
│       ├── architecture_info.json    extracted from real constructors
│       └── e1_layers.json            E1 layer table
├── components/
│   ├── __init__.py
│   ├── charts.py
│   ├── layout.py
│   └── tables.py
├── data/
│   ├── __init__.py
│   ├── cache.py               in-memory cache keyed by artefact mtime/size
│   ├── errors.py              DashboardDataError
│   ├── integrity.py           SHA-256 snapshots, protected roots
│   ├── loader.py              read-only artefact loaders and schema checks
│   ├── metrics_ref.py         independent metric reconstruction
│   └── models.py              immutable data containers
├── tests/
│   ├── __init__.py
│   ├── test_loaders.py        18 tests
│   ├── test_metrics.py        10 tests
│   ├── test_readonly.py       6 tests
│   └── test_views.py          16 tests
├── tools/
│   ├── make_figures.py        writes JSON architecture data (name is historical)
│   └── snapshot.py            renders page snapshots for review
└── views/
    ├── __init__.py
    ├── comparison.py          model comparison
    ├── models.py              architecture and strategy cards
    ├── notes.py               method and caveats
    ├── overview.py            project overview
    ├── resources.py           GPU/RAM/disk and thermal evidence
    ├── test_evaluation.py     final test results
    └── training.py            per-epoch training curves
```

`dashboard/app.py` registers exactly **seven** pages through `st.navigation`.
The Models page uses native Streamlit widgets only; it does not embed SVG,
HTML or images.

`dashboard/.cache/` is local-only. It contains Chrome profile data created while
rendering snapshots and is excluded by `dashboard/.gitignore`.

---

## 7. `docs/` - reports, evidence and documentation

### 7.1 Documentation created for this task

| File | Content |
|---|---|
| `PROJECT_COMPLETE_DOCUMENTATION.md` | 13-chapter main report |
| `PROJECT_DIRECTORY_MAP.md` | this file |
| `EXECUTION_GUIDE.md` | verified command reference |
| `DEEP_LEARNING_GLOSSARY.md` | definitions and learning path |
| `PROJECT_ARCHITECTURE.md` | Mermaid architecture and execution diagrams |

These five files are added to the working tree on 2026-11-30. They are not part
of commit `62728c1` until they are committed.

### 7.2 Phase 0 reports and evidence

| File | Content |
|---|---|
| `HARDWARE_INSPECTION.md` | machine, CPU, RAM, GPU, OS audit |
| `machine_info.txt` | raw hardware command output |
| `CUDA_RECOVERY.md` | cu126 failure and cu118 recovery |
| `cuda_test_output.txt` | CUDA smoke output |
| `env_before_cu118.txt`, `env_after_cu118.txt` | environment before/after |
| `DATASET_INSPECTION.md` | archive, decode, geometry and split audit |
| `dataset_dimensions.csv` | 101,000-row image metadata |
| `dataset_corrupt.txt` | corrupt-file scan result |
| `dataset_stats.txt` | raw numeric dataset log |
| `dataset_samples.png` | sample image grid |
| `splits.csv` | Phase 0 canonical manifest copy |
| `DATA_INGESTION.md` | loader and cache benchmark |
| `ingest_bench.csv`, `ingest_confirm.csv` | ingestion measurements |
| `GPU_PERFORMANCE_REPORT.md` | B1-B8 benchmark matrix |
| `gpu_bench.csv` | 39 benchmark rows |
| `gpu_batch_probe.csv`, `gpu_batch_probe2.csv` | OOM probes |
| `gpu_batch_curve.csv` | throughput vs batch |
| `gpu_pin_nb.csv` | pin_memory/non_blocking measurements |
| `GPU_STABILITY_REPORT.md` | sustained Task 0.F test |
| `sustain_attempt1_summary.txt` | aborted battery attempt |
| `sustain_attempt2_ac_windows.csv` | 36 AC windows |
| `sustain_attempt2_ac_samples.csv` | 1,137 telemetry samples |
| `sustain_attempt2_ac_gpu_mem.csv` | 1,719 memory samples |
| `sustain_windows.csv`, `sustain_samples.csv`, `sustain_gpu_mem.csv` | earlier attempt data |
| `PHASE0_REVIEW.md` | Phase 0 decision review |

### 7.3 Phase 1, training and evaluation reports

| File | Content |
|---|---|
| `PHASE1_IMPLEMENTATION_REPORT.md` | pipeline verification summary |
| `phase1_verification.json` | machine-readable S0-S19 report |
| `phase1_smoke_throughput.json` | smoke throughput measurements |
| `env_phase1_before.txt`, `env_phase1_after.txt` | Phase 1 environment |
| `post_e1_checks.json` | post-E1 integrity evidence |
| `OVERNIGHT_QUEUE_REPORT.md` | E2-E6 queue narrative |
| `QUEUE_FINAL_REPORT.json` | queue results, durations, hashes, resources |
| `PRE_EVALUATION_REPORT.md` | pre-test protocol checks |
| `FINAL_EVALUATION_REPORT.md` | final test metrics and integrity |
| `SCIENTIFIC_AUDIT_REPORT.md` | independent scientific audit |
| `SCIENTIFIC_AUDIT_DATA.json` | audit data |
| `E6_SCIENTIFIC_REVIEW.md` | focused E6 review |
| `ERRATA.md` | corrections to earlier reports |
| `CHANGE_LOG.md` | chronological project log |

### 7.4 Dashboard reports

| File | Content |
|---|---|
| `DASHBOARD_IMPLEMENTATION_PLAN.md` | page and data plan |
| `DASHBOARD_IMPLEMENTATION_REPORT.md` | implementation summary |
| `DASHBOARD_REFINEMENT_REPORT.md` | Models-page rebuild and native-widget decision |
| `DASHBOARD_DEPENDENCY_INSTALL_REPORT.md` | dashboard environment |
| `DASHBOARD_FULL_REPORT.md` | full dashboard report (Markdown source) |
| `DASHBOARD_FULL_REPORT.pdf` | PDF export, local-only, embeds local paths |
| `dashboard_models.png` | committed screenshot used by the README |

### 7.5 Figures

| File | Content |
|---|---|
| `figures/e1_architecture.svg` | historical E1 diagram |
| `figures/mobilenetv2.svg` | historical MobileNetV2 diagram |
| `figures/efficientnetb0.svg` | historical EfficientNetB0 diagram |
| `figures/pipeline.svg` | historical pipeline diagram |
| `figures/strategies.svg` | historical strategy diagram |
| `figures/backbone_info.json` | historical backbone data |
| `figures/e1_layers.json` | historical E1 layer data |

The dashboard no longer reads these SVGs. Its Models page uses
`dashboard/assets/figures/architecture_info.json` and `e1_layers.json`, which are
extracted from the real constructors. The SVG files are kept as historical
evidence, not as live UI assets.

---

## 8. `outputs/` - local-only experiment artefacts

`outputs/` is excluded by `.gitignore`. It is required for the dashboard's
results pages and for reproducing the reported numbers.

```text
outputs/
├── runs/          one directory per training run
├── eval/
│   ├── test/      one directory per official test evaluation
│   └── val_check/ validation evaluation checks
├── monitors/      independent 1 Hz GPU/RAM/disk CSVs
├── queue/         queue log, per-experiment logs, queue_status.json
└── checks/
    ├── dryruns/   dry-run metadata
    ├── smoke/     smoke-run metadata
    └── post_e1_checks.log
```

### 8.1 Run directory contents

A completed official run contains:

```text
outputs/runs/<RUN>/
├── config_resolved.json     resolved config plus _source and _hash
├── env.json                 host, platform, Python, torch, CUDA, GPU
├── model.json               parameter, BN and weights-provenance report
├── run_settings.json        smoke flags, limits, thermal threshold, resume flag
├── train.log                append-only human-readable log
├── metrics.csv              one row per epoch
├── summary.json             final summary and history
├── monitor_system.csv       E1 only: mid-run system monitor
├── resume_events.jsonl      only if resumed
├── thermal_stop.json        only if a thermal stop occurred
└── checkpoints/
    ├── best.pt / best.json
    └── last.pt / last.json
```

### 8.2 Run inventory (reference machine)

| Run directory | Status |
|---|---|
| `E1_scratch_L0_20261117-223600_b441dc05` | **Official E1** |
| `E1_scratch_L0_20261117-210912_dfd3faac` | earlier/smoke attempt |
| `E1_scratch_L0_20261117-210938_dfd3faac` | earlier/smoke attempt |
| `E1_scratch_L0_20261117-211106_dfd3faac` | earlier/smoke attempt |
| `E1_scratch_L0_20261117-213300_b441dc05` | earlier attempt |
| `E1_scratch_L0_20261117-220017_b441dc05` | earlier attempt |
| `E1_scratch_L0_20261117-221006_b441dc05` | earlier attempt |
| `E1_scratch_L0_20261117-221633_b441dc05` | earlier attempt |
| `E2_scratch_L0_20261118-012258_b519db3e` | **Official E2** |
| `E3_frozen_L0_20261118-033459_63bf0c67` | **Official E3** |
| `E3_frozen_L0_20261117-211226_cd030ca8` | earlier/smoke attempt |
| `E4_finetune_L3_20261118-073016_abb4744f` | **Official E4_L3** |
| `E4_finetune_L1_20261117-211334_383a8d22` | exploratory L1 |
| `E5_frozen_L0_20261118-082659_1fcb6b1d` | **Official E5** |
| `E6_finetune_L3_20261118-093917_d6dc9adc` | **Official E6_L3** |
| `E6_finetune_L3_20261117-211445_565270c4` | earlier/smoke attempt |

The six **Official** rows are the only runs used for the reported results. The
dashboard pins exactly those six directories in `dashboard/config.py`.

### 8.3 Evaluation directory contents

`outputs/eval/test/<EXP>/` contains:

```text
eval_test.json          metrics, per-class metrics, confusion matrix, environment
eval_test.cm.npy        confusion matrix as a NumPy array
predictions_test.csv    one row per image (relpath, class, label, pred, top-5)
integrity_before.json   hashes before the evaluation
integrity_after.json    hashes after the evaluation
eval_stdout.log         captured console output
```

`outputs/eval/val_check/<EXP>/` contains the corresponding validation artefacts
and was used to verify the evaluation path before the final test pass.

### 8.4 Monitor and queue files

| Path | Content |
|---|---|
| `outputs/monitors/E2_monitor.csv` ... `E6_L3_monitor.csv` | 1 Hz GPU/RAM/disk telemetry during the queue |
| `outputs/queue/queue.log` | orchestrator log |
| `outputs/queue/queue_status.json` | machine-readable queue state |
| `outputs/queue/E2_train.log` ... `E6_L3_train.log` | per-run console captures |
| `outputs/checks/dryruns/<RUN>/` | dry-run metadata |
| `outputs/checks/smoke/E2_scratch_L0_20261118-010348_b519db3e/` | smoke metadata |
| `outputs/checks/post_e1_checks.log` | post-E1 check log |

---

## 9. `food101_claude_code_handoff/` - design record

11 committed files. These are the design and decision documents written before
and during implementation.

| File | Content |
|---|---|
| `README.md` | handoff index |
| `PROJECT_CONTEXT.md` | problem, constraints, goals |
| `CLAUDE_CODE_INSTRUCTIONS.md` | working rules |
| `DECISION_REGISTER.md` | numbered decisions (D1-D5, D-Q1-D-Q6, G4.x, CPx) |
| `PHASE0_AND_CP3.md` | Phase 0 plan and checkpoint 3 |
| `EXPERIMENTAL_DESIGN.md` | six-experiment design |
| `MODEL_ARCHITECTURE.md` | architecture choices |
| `TRAINING_EVALUATION.md` | training and evaluation protocol |
| `IMPLEMENTATION_PLAN.md` | build plan |
| `ENGINEERING_AND_REPRODUCIBILITY.md` | reproducibility rules |
| `OPEN_ITEMS.md` | unresolved items |

The handoff is a historical design record. Where it disagrees with the code or
with `docs/ERRATA.md`, the code and the errata are authoritative.

---

## 10. `data/` - committed manifest, external images

| Path | Status | Content |
|---|---|---|
| `data/splits/splits.csv` | Committed | 101,000 rows: `relpath,class,label,split` |
| `D:\datasets\food-101\` | Local-only, outside repo | Food-101 images and metadata |
| `D:\datasets\food-101.tar.gz` | Local-only, outside repo | original archive, kept unchanged |

The manifest SHA-256 is
`3897ff22099fe5ec2af5dbaa47263574f2119727cb19029c4dd4b0517b288fe2`.
`src/food101/data/splits.py` pins it in `EXPECTED_SHA256`, and the dashboard
loader checks it.

The manifest is the single source of truth for split membership. The dataset
class reads image files lazily and never scans folders.

---

## 11. `reports/` and `.streamlit/`

| Path | Status | Content |
|---|---|---|
| `reports/food101_audit_report.html` | Committed | standalone HTML audit report |
| `.streamlit/config.toml` | Committed | Streamlit server/theme configuration |
| `.streamlit/secrets.toml` | Ignored | never committed |

---

## 12. Where to find a specific thing

| Question | File |
|---|---|
| What values are approved? | `src/food101/config.py` |
| How is the split built? | `src/food101/data/splits.py` |
| How is an image loaded? | `src/food101/data/dataset.py` |
| What augmentation is used? | `src/food101/data/transforms.py` |
| How is a model built? | `src/food101/models/factories.py` |
| How is E1 defined? | `src/food101/models/e1.py` |
| How does one epoch run? | `src/food101/training/engine.py` |
| How is a run resumed? | `scripts/train.py`, `src/food101/training/checkpoint.py` |
| How is the test set protected? | `scripts/evaluate.py` |
| How is the queue orchestrated? | `scripts/run_queue.py` |
| How is the GPU guarded? | `src/food101/utils/thermal.py`, `scripts/monitor_gpu.py` |
| How is the pipeline verified? | `scripts/verify_phase1.py` |
| How does the dashboard read data? | `dashboard/data/loader.py`, `dashboard/data/cache.py` |
| Where are the expected hashes? | `dashboard/config.py` |
| What are the final metrics? | `docs/FINAL_EVALUATION_REPORT.md`, `outputs/eval/test/<EXP>/eval_test.json` |
| What are the training durations? | `docs/QUEUE_FINAL_REPORT.json`, `outputs/runs/<RUN>/metrics.csv` |
| What was measured in Phase 0? | `docs/GPU_PERFORMANCE_REPORT.md`, `docs/GPU_STABILITY_REPORT.md`, `docs/*.csv` |
| What changed over time? | `docs/CHANGE_LOG.md` |
| What is corrected? | `docs/ERRATA.md` |

---

## 13. Integrity rules for this tree

The following rules are part of the project, not just documentation advice:

1. **Do not edit `outputs/` artefacts by hand.** The dashboard verifies hashes
   and refuses to display data that does not match.
2. **Do not edit `data/splits/splits.csv`.** Its hash is pinned in code.
3. **Do not edit a YAML config to make a resume pass.** The config hash is part
   of the run identity; use the original file.
4. **Do not evaluate the test split for model selection.** The test pass is a
   one-time event guarded by `--confirm-final-test`.
5. **Do not commit `outputs/`, the dataset, `.venv/`, caches or PDF exports.**
   `.gitignore` already excludes them.
6. **Treat the handoff as history.** It explains intent; the code and the
   recorded artefacts define behaviour.

---

## 14. Summary counts

| Area | Committed files |
|---|---:|
| `docs/` | 58 |
| `dashboard/` | 35 |
| `src/` | 18 |
| `food101_claude_code_handoff/` | 11 |
| `configs/` | 10 |
| `scripts/` | 8 |
| root files (`README.md`, `requirements.txt`, `.gitignore`) | 3 |
| `.streamlit/` | 1 |
| `data/` | 1 |
| `reports/` | 1 |
| **Total** | **146** |

The five documentation files created on 2026-11-30 will raise the tracked count
to 151 once committed.
