# Project Architecture

**Project:** Food-101 CNN comparison (E1-E6)
**Documented snapshot:** `main`, commit `62728c1`
**Diagram date:** 2026-11-30
**Diagram language:** Mermaid (renders on GitHub and in most Markdown viewers)

This document shows how the project is put together: the runtime components, the
data path, the training and evaluation lifecycles, the queue, and the read-only
dashboard. Each diagram is followed by the exact files it represents.

In the diagrams, `RUN`, `EXP` and `SPLIT` are placeholders for a concrete run
directory, experiment ID and split name.

---

## 1. System context

The project has two entry surfaces: command-line scripts that train and evaluate,
and a Streamlit dashboard that only reads recorded artefacts.

```mermaid
flowchart LR
    U["User"] -->|"PowerShell"| S["scripts/*.py"]
    U -->|"browser"| D["dashboard/app.py"]
    S --> L["src/food101"]
    L --> DS[("Food-101 JPEGs<br/>D:/datasets/food-101")]
    L --> M[("data/splits/splits.csv")]
    S --> O[("outputs/")]
    O --> D
    D --> J[("dashboard/assets/figures/*.json")]
    S --> G["NVIDIA GTX 1650<br/>4,096 MiB"]
```

| Component | Responsibility |
|---|---|
| `scripts/` | Entry points: train, evaluate, queue, monitor, verify |
| `src/food101/` | Library: config, data, models, training, metrics, utilities |
| `data/splits/splits.csv` | Canonical split manifest, hash-pinned |
| `D:/datasets/food-101` | External dataset, never copied into the repo |
| `outputs/` | Local-only runs, evaluations, monitors, queue logs |
| `dashboard/` | Read-only viewer; no torch, no inference, no test images |
| `dashboard/assets/figures/` | Committed architecture JSON extracted from constructors |

The dashboard never writes to `outputs/`, `docs/`, `configs/` or `data/`. This is
enforced by `dashboard/tests/test_readonly.py`.

---

## 2. Layered component view

```mermaid
flowchart TB
    subgraph Entry["Entry points (scripts/)"]
        T["train.py"]
        E["evaluate.py"]
        Q["run_queue.py"]
        MON["monitor_gpu.py"]
        V["verify_phase1.py"]
    end

    subgraph Lib["Library (src/food101/)"]
        CFG["config.py"]
        subgraph Data["data/"]
            DS["dataset.py"]
            SP["splits.py"]
            TR["transforms.py"]
            LD["loaders.py"]
        end
        subgraph Models["models/"]
            E1["e1.py"]
            FA["factories.py"]
        end
        subgraph Training["training/"]
            EN["engine.py"]
            CK["checkpoint.py"]
        end
        subgraph Utils["utils/"]
            RC["runctx.py"]
            TH["thermal.py"]
        end
        MET["evaluation/metrics.py"]
    end

    subgraph Evidence["Evidence"]
        MAN[("data/splits/splits.csv")]
        OUT[("outputs/")]
        DOC[("docs/ evidence")]
    end

    T --> CFG
    T --> DS
    T --> FA
    T --> EN
    T --> CK
    T --> TH
    T --> RC

    E --> CFG
    E --> DS
    E --> FA
    E --> EN
    E --> CK
    E --> MET
    E --> OUT

    Q --> T
    Q --> MON
    Q --> OUT

    V --> CFG
    V --> DS
    V --> FA
    V --> CK
    V --> TH
    V --> MET

    SP --> MAN
    T --> OUT
    MON --> OUT
    OUT --> DOC
```

Key boundaries:

- `config.py` is the only place that defines approved constants and guard rails.
- `data/` owns the manifest, the dataset reader, transforms and loaders.
- `models/` owns architecture construction, freezing and BatchNorm policy.
- `training/` owns the epoch loop and checkpoint state.
- `utils/` owns seeding, run directories, environment metadata and thermal
  sampling.
- `evaluation/metrics.py` owns confusion-matrix and Top-k logic.

---

## 3. Module dependency graph

```mermaid
flowchart BT
    CFG["config.py"]
    SPL["data/splits.py"]
    DST["data/dataset.py"]
    TRF["data/transforms.py"]
    LDR["data/loaders.py"]
    E1M["models/e1.py"]
    FAC["models/factories.py"]
    MET["evaluation/metrics.py"]
    ENG["training/engine.py"]
    CHK["training/checkpoint.py"]
    RUN["utils/runctx.py"]
    THM["utils/thermal.py"]
    TRAIN["scripts/train.py"]
    EVAL["scripts/evaluate.py"]
    QUEUE["scripts/run_queue.py"]
    VER["scripts/verify_phase1.py"]

    CFG --> TRAIN
    CFG --> EVAL
    CFG --> VER

    SPL --> DST
    SPL --> LDR
    SPL --> TRAIN
    SPL --> EVAL

    DST --> TRAIN
    DST --> EVAL
    TRF --> TRAIN
    TRF --> EVAL
    LDR --> TRAIN
    LDR --> EVAL

    E1M --> FAC
    FAC --> TRAIN
    FAC --> EVAL
    FAC --> VER

    MET --> ENG
    MET --> EVAL
    CHK --> ENG
    CHK --> TRAIN
    CHK --> EVAL
    ENG --> TRAIN
    ENG --> EVAL
    RUN --> TRAIN
    RUN --> EVAL
    THM --> ENG
    THM --> TRAIN
    THM --> VER

    TRAIN --> QUEUE
    TRAIN --> VER
    EVAL --> VER
```

This is a dependency view, not an import dump. The important property is that
`config.py` sits at the bottom: every entry point validates against the same
approved constants.

---

## 4. Data path: one image to one prediction

```mermaid
flowchart TD
    A["JPEG file<br/>images/class/id.jpg"] --> B["Image.open<br/>convert RGB"]
    B --> C{"Training or evaluation?"}
    C -->|"train"| D["RandomResizedCrop<br/>128, scale 0.6-1.0"]
    D --> E["RandomHorizontalFlip<br/>p = 0.5"]
    E --> F["ColorJitter<br/>0.2 / 0.2 / 0.2 / 0.02"]
    F --> G["ToTensor"]
    C -->|"val / test"| H["Resize short side 147"]
    H --> I["CenterCrop 128"]
    I --> G
    G --> J["Normalize<br/>ImageNet mean/std"]
    J --> K["Batch tensor<br/>64 x 3 x 128 x 128"]
    K --> L["Model forward"]
    L --> M["Logits<br/>64 x 101"]
    M --> N["Cross-entropy<br/>training"]
    M --> O["Softmax + Top-k<br/>evaluation"]
```

Exact files:

| Step | File |
|---|---|
| Read and convert | `src/food101/data/dataset.py` |
| Training transform | `src/food101/data/transforms.py` |
| Evaluation transform | `src/food101/data/transforms.py` |
| Batching and workers | `src/food101/data/loaders.py` |
| Forward pass | `src/food101/models/factories.py` |
| Loss and metrics | `src/food101/training/engine.py`, `src/food101/evaluation/metrics.py` |

The three grayscale Food-101 files are handled by the unconditional
`convert("RGB")`. Without it, a `(1, H, W)` tensor would break a batch expecting
`(3, H, W)`.

---

## 5. Training sequence

```mermaid
sequenceDiagram
    autonumber
    participant U as User
    participant T as scripts/train.py
    participant C as config.py
    participant S as data/splits.py
    participant F as models/factories.py
    participant E as training/engine.py
    participant K as training/checkpoint.py
    participant H as utils/thermal.py

    U->>T: --config configs/E6_L3.yaml
    T->>C: load_config(path)
    C-->>T: resolved cfg + hash
    T->>T: official-config and AC-power guards
    T->>T: create_run_dir + write metadata
    T->>S: load_manifest(splits.csv)
    S-->>T: rows + classes
    T->>F: build_model(cfg)
    F-->>T: model + parameter report
    T->>F: build_optimizer / build_scheduler
    T->>H: pre-flight thermal check
    H-->>T: temperature and utilisation
    T->>E: fit(cfg, model, loaders, optimizer, scheduler, ...)
    loop each epoch
        E->>E: train_one_epoch
        E->>E: validate
        E->>E: scheduler.step(val_loss)
        E->>K: save last.pt
        alt validation loss improved
            E->>K: save best.pt
        end
        E-->>T: metrics row
    end
    E->>K: restore best.pt
    E-->>T: summary
    T->>T: write summary.json
    T-->>U: exit 0
```

The sequence is implemented across `scripts/train.py` and
`src/food101/training/engine.py`. The thermal monitor is checked at every epoch
start and every 100 optimizer steps; a `ThermalStop` exits with code 4 and writes
`thermal_stop.json`.

---

## 6. Run lifecycle

```mermaid
stateDiagram-v2
    [*] --> ConfigLoaded
    ConfigLoaded --> RefusedConfig: non-official without override
    ConfigLoaded --> RefusedBattery: battery without override
    ConfigLoaded --> RunDirCreated: guards pass
    RunDirCreated --> DataBuilt
    DataBuilt --> ModelBuilt
    ModelBuilt --> ThermalPreflight
    ThermalPreflight --> RefusedThermal: at or above threshold
    ThermalPreflight --> Training: below threshold
    Training --> EpochCompleted
    EpochCompleted --> Training: budget not reached
    EpochCompleted --> BestRestored: early stop or budget reached
    BestRestored --> SummaryWritten
    SummaryWritten --> [*]
    RefusedConfig --> [*]
    RefusedBattery --> [*]
    RefusedThermal --> [*]
```

State meanings:

| State | Evidence written |
|---|---|
| `ConfigLoaded` | nothing yet |
| `RunDirCreated` | `config_resolved.json`, `env.json`, `run_settings.json` |
| `DataBuilt` | manifest loaded; dataset objects in memory |
| `ModelBuilt` | `model.json` |
| `ThermalPreflight` | optional `thermal_stop.json` on refusal |
| `Training` | `metrics.csv`, `train.log`, checkpoints |
| `BestRestored` | model holds best-validation-loss weights |
| `SummaryWritten` | `summary.json` |

Exit codes: `0` success, `2` battery, `3` checkpoint/config mismatch, `4`
thermal, `5` non-official, `130` interrupt.

---

## 7. Resume sequence

```mermaid
sequenceDiagram
    autonumber
    participant U as User
    participant T as scripts/train.py
    participant C as config.py
    participant K as training/checkpoint.py
    participant E as training/engine.py

    U->>T: --resume run/checkpoints/last.pt
    T->>T: derive run dir from checkpoint path
    T->>C: load_config(current config)
    C-->>T: cfg + hash
    T->>T: read last.json sidecar
    alt sidecar missing or hash mismatch
        T-->>U: REFUSED, exit 3
    else hash matches
        T->>T: append resume_events.jsonl
        T->>K: restore(last.pt)
        K-->>T: model, optimizer, scheduler, epoch, step, RNG
        T->>E: fit(start_epoch, start_global_step, best)
        E-->>T: continue training
    end
```

Resume reuses the original run directory. `train.log` and `metrics.csv` are
appended; `config_resolved.json` and `model.json` are not rewritten. With
`persistent_workers=True`, the augmentation stream is not bit-identical to an
uninterrupted run; the sample order is preserved.

---

## 8. Evaluation and test protection

```mermaid
flowchart TD
    A["scripts/evaluate.py"] --> B{"--split"}
    B -->|"val"| C["load validation rows"]
    B -->|"test"| D{"--confirm-final-test?"}
    D -->|"no"| E["print refusal<br/>exit 2"]
    D -->|"yes"| F["load official test rows"]
    C --> G["load checkpoint + config"]
    F --> G
    G --> H["restore model weights"]
    H --> I["model.eval + torch.no_grad"]
    I --> J["batch forward"]
    J --> K["Top-1, Top-5, loss"]
    K --> L["confusion matrix"]
    L --> M["macro-F1 and per-class metrics"]
    M --> N["eval_SPLIT.json"]
    M --> O["eval_SPLIT.cm.npy"]
    M --> P["predictions_SPLIT.csv"]
```

The test branch is the one-time gate. The script refuses `--split test` without
`--confirm-final-test` and returns exit code 2. The recorded study consumed the
test split once per model; do not use it for model selection.

Outputs are written next to the checkpoint, or to `--output-dir`:

| File | Content |
|---|---|
| `eval_<split>.json` | aggregate, per-class metrics, confusion matrix, environment |
| `eval_<split>.cm.npy` | confusion matrix as a NumPy array |
| `predictions_<split>.csv` | one row per image, including Top-5 classes |

---

## 9. Queue orchestration

```mermaid
flowchart TD
    S["run_queue.py --start E2"] --> P["Pre-flight<br/>AC, GPU <= 85 C, disk >= 5 GiB,<br/>RAM, config hash, official flag, budget"]
    P -->|"fail"| X["write failure report<br/>stop queue"]
    P -->|"pass"| C["Cooldown to <= 82 C<br/>max 15 min"]
    C --> L["Launch train.py"]
    L --> M["Start monitor_gpu.py<br/>1 Hz telemetry"]
    M --> W["Watcher thread<br/>disk, battery, GPU >= 95 C"]
    W --> R{"exit 0 and<br/>summary.json exists?"}
    R -->|"no"| X
    R -->|"yes"| N{"more experiments?"}
    N -->|"yes"| P
    N -->|"no"| Z["write final report<br/>queue complete"]
```

The queue order is fixed:

```text
E2 -> E3 -> E4_L3 -> E5 -> E6_L3
```

E1 is not in the queue; it was trained separately before the queue started. The
orchestrator never retries, never resumes, never edits configs and never deletes
files. A watcher thread kills the current run on disk below 5 GiB, battery power,
or GPU at or above 95 degC; `train.py`'s own 94 degC guard handles the normal
case.

---

## 10. Dashboard data flow

```mermaid
flowchart LR
    subgraph Sources["Read-only sources"]
        R[("outputs/runs/RUN")]
        V[("outputs/eval/test/EXP")]
        Q[("outputs/queue")]
        M[("outputs/monitors")]
        F[("dashboard/assets/figures/*.json")]
        S[("data/splits/splits.csv")]
    end

    subgraph Loader["dashboard/data/"]
        L["loader.py"]
        CA["cache.py"]
        IN["integrity.py"]
        MR["metrics_ref.py"]
    end

    subgraph UI["dashboard/"]
        APP["app.py"]
        VIEWS["views/*.py"]
        COMP["components/*.py"]
    end

    R --> L
    V --> L
    Q --> L
    M --> L
    F --> L
    S --> L
    L --> CA
    L --> IN
    L --> MR
    CA --> VIEWS
    IN --> APP
    MR --> VIEWS
    APP --> VIEWS
    VIEWS --> COMP
    COMP --> OUT["Streamlit UI"]
```

Properties enforced by tests:

- no `torch` import anywhere in the dashboard;
- no model instantiation and no image inference;
- no writes to `outputs/`, `docs/`, `configs/` or `data/`;
- missing artefacts produce a clear error, never a guessed value;
- hashes and metrics are checked against the recorded values.

The Models page reads committed JSON extracted from the real constructors. The
results pages need the local `outputs/` tree.

---

## 11. Runtime topology

```mermaid
flowchart LR
    subgraph Laptop["Windows 11 laptop"]
        subgraph Repo["D:/projet_dl"]
            VENV[".venv<br/>Python 3.12.0"]
            SRC["src/food101"]
            SCR["scripts"]
            DASH["dashboard"]
            OUT["outputs"]
            MAN["data/splits/splits.csv"]
        end
        DS[("D:/datasets/food-101<br/>101,000 JPEGs")]
        GPU["NVIDIA GTX 1650 Mobile<br/>4,096 MiB, CC 7.5"]
        CPU["Intel i7-9750H<br/>6C / 12T"]
        RAM["16 GiB RAM"]
        SSD["NVMe SSD"]
    end

    SCR --> SRC
    SCR --> DS
    SCR --> MAN
    SCR --> GPU
    SCR --> CPU
    SCR --> RAM
    SCR --> SSD
    SCR --> OUT
    DASH --> OUT
    DASH --> MAN
    VENV --> SRC
    VENV --> SCR
    VENV --> DASH
```

The runtime is a single Windows laptop. There is no server, container or cloud
dependency. The dataset lives on `D:` outside the repository; outputs are local
and excluded from git.

---

## 12. Model composition at a glance

```mermaid
flowchart LR
    I["Input<br/>3 x 128 x 128"] --> S["Stem<br/>stride 2"]
    S --> B["Backbone stages"]
    B --> P["Global average pool"]
    P --> D["Dropout 0.2"]
    D --> L["Linear 1280 -> 101"]
    L --> O["Logits<br/>101"]
```

| Model | Backbone | Head | Total parameters |
|---|---|---:|---:|
| E1 Custom CNN | 4 stages, 8 convolutions | GAP + Dropout + Linear 256 -> 101 | 1,199,173 |
| MobileNetV2 | 19 feature modules, 17 inverted-residual blocks | Dropout + Linear 1280 -> 101 | 2,353,253 |
| EfficientNetB0 | 9 feature modules, 7 MBConv groups | Dropout + Linear 1280 -> 101 | 4,136,929 |

E1 uses its own `fc` layer; the two torchvision models use `classifier`. The
`head_module` helper in `factories.py` returns whichever exists, so the freezing
logic works for all three.

---

## 13. Training strategy matrix

```mermaid
flowchart TD
    START["Experiment config"] --> INIT{"init"}
    INIT -->|"scratch"| ALL["All parameters trainable<br/>one optimizer group at 1e-3"]
    INIT -->|"imagenet_v1"| PRE["Pretrained backbone"]
    PRE --> LEVEL{"level"}
    LEVEL -->|"L0"| HEAD["Head only trainable<br/>BN running stats frozen"]
    LEVEL -->|"L1 / L2"| PART["Selected feature slice trainable<br/>BN running stats frozen"]
    LEVEL -->|"L3"| FULL["Whole backbone trainable<br/>two groups: 1e-4 / 1e-3<br/>BN running stats frozen"]
    ALL --> E1E2["E1, E2"]
    HEAD --> E3E5["E3, E5"]
    PART --> EXPL["E4_L1/L2, E6_L1/L2<br/>exploratory only"]
    FULL --> E4E6["E4_L3, E6_L3"]
```

Only the six paths labelled E1, E2, E3, E5, E4_L3 and E6_L3 are official. The
L1/L2 configs are implemented and verified but require `--allow-nonofficial`.

---

## 14. Evidence flow

```mermaid
flowchart LR
    RUN["outputs/runs/RUN"] --> SUM["summary.json<br/>metrics.csv<br/>model.json"]
    EVAL["outputs/eval/test/EXP"] --> EJ["eval_test.json<br/>predictions_test.csv"]
    MON["outputs/monitors"] --> CSV["1 Hz telemetry CSVs"]
    SUM --> REP["docs/FINAL_EVALUATION_REPORT.md<br/>docs/QUEUE_FINAL_REPORT.json"]
    EJ --> REP
    CSV --> REP
    REP --> DOC["docs/PROJECT_COMPLETE_DOCUMENTATION.md"]
```

This is a conceptual evidence chain, not an automated writer: the reports were
written by reading the artefacts, and the dashboard reads `outputs/` directly
rather than the reports. No metric in the documentation is typed from memory;
every value comes from `summary.json`, `metrics.csv`, `eval_test.json` or a
Phase 0 CSV.

---

## 15. Diagram index

| Diagram | Section |
|---|---|
| System context | 1 |
| Layered components | 2 |
| Module dependencies | 3 |
| Data path | 4 |
| Training sequence | 5 |
| Run lifecycle | 6 |
| Resume sequence | 7 |
| Evaluation and test protection | 8 |
| Queue orchestration | 9 |
| Dashboard data flow | 10 |
| Runtime topology | 11 |
| Model composition | 12 |
| Strategy matrix | 13 |
| Evidence flow | 14 |

For file locations, see `docs/PROJECT_DIRECTORY_MAP.md`. For commands, see
`docs/EXECUTION_GUIDE.md`. For definitions, see
`docs/DEEP_LEARNING_GLOSSARY.md`.
