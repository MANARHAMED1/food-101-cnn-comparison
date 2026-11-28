# Food-101 CNN Comparison (E1–E6)

A reproducible PyTorch study of three image classifiers on Food-101 — a compact
custom CNN, MobileNetV2 and EfficientNetB0 — trained under six configurations
(from scratch, frozen backbone, full fine-tuning), followed by one authorised
test evaluation per model and a read-only Streamlit dashboard.

**Best result:** EfficientNetB0 fine-tuned end-to-end (**E6_L3**) reaches
**75.19% Top-1**, **92.88% Top-5** and **0.9172 test loss** on 25,250 held-out
images.

![Models page of the read-only dashboard](docs/dashboard_models.png)

## Results

Official test split, 25,250 images. Metrics are copied from the recorded
`outputs/eval/test/<EXP>/eval_test.json` artefacts; they were produced once per
experiment and are never recomputed by the dashboard.

| Exp | Architecture | Strategy | Params | Test loss | Top-1 | Top-5 | Macro-F1 |
|---|---|---|---:|---:|---:|---:|---:|
| E1 | Custom CNN | from scratch | 1,199,173 | 1.1512 | 69.44% | 90.04% | 69.25% |
| E2 | MobileNetV2 | from scratch | 2,353,253 | 1.1453 | 69.55% | 90.51% | 69.41% |
| E3 | MobileNetV2 | frozen backbone | 2,353,253 | 1.5860 | 58.62% | 83.44% | 57.94% |
| E4_L3 | MobileNetV2 | full fine-tune | 2,353,253 | 1.0872 | 70.86% | 91.24% | 70.82% |
| E5 | EfficientNetB0 | frozen backbone | 4,136,929 | 1.3798 | 63.39% | 86.80% | 63.08% |
| E6_L3 | EfficientNetB0 | full fine-tune | 4,136,929 | **0.9172** | **75.19%** | **92.88%** | **75.17%** |

MobileNetV2 parameter split: 2,223,872 backbone + 129,381 head.
EfficientNetB0: 4,007,548 backbone + 129,381 head. E1 has no pretrained
backbone; its 1,199,173 parameters are the complete network.

### Key findings

- **Full fine-tuning is the strongest strategy for both backbones.**
  E4_L3 improves on frozen E3 by +12.24 points Top-1; E6_L3 improves on frozen
  E5 by +11.80 points.
- **E6_L3 is the best model overall**, with the lowest test loss, highest Top-1,
  Top-5 and macro-F1. It costs 4.14M parameters, 1.76× MobileNetV2.
- **Scratch training is competitive at this resolution.** MobileNetV2 from
  scratch (E2) matches the custom CNN (E1) almost exactly (+0.11 point Top-1),
  while the frozen pretrained MobileNetV2 (E3) is the weakest model in the
  matrix. Generic ImageNet features do not transfer well to 101 fine-grained
  food classes when the backbone is not adapted.
- **Fine-tuning also lowers calibration-style loss**, not just accuracy:
  E4_L3 and E6_L3 have the two lowest test losses (1.0872 and 0.9172).

## Experiments and training strategies

| Exp | Initialisation | Trainable parameters | BatchNorm during training | Learning rates |
|---|---|---|---|---|
| E1 | random | all layers | training mode | head 1e-3 |
| E2 | random | all layers | training mode | head 1e-3 |
| E3 | ImageNet-1k | head only | eval mode (running statistics frozen) | head 1e-3 |
| E4_L3 | ImageNet-1k | all layers | eval mode (running statistics frozen) | head 1e-3, backbone 1e-4 |
| E5 | ImageNet-1k | head only | eval mode (running statistics frozen) | head 1e-3 |
| E6_L3 | ImageNet-1k | all layers | eval mode (running statistics frozen) | head 1e-3, backbone 1e-4 |

The classifier head is Dropout(0.2) → Linear(1280, 101) for MobileNetV2 and
EfficientNetB0. E1 uses GAP → Dropout(0.2) → Linear(256, 101).

The repository also contains `E4_L1`, `E4_L2`, `E6_L1` and `E6_L2` YAML files
for the implemented partial fine-tuning levels. They are **not part of the
official study**; `scripts/train.py` refuses them unless `--allow-nonofficial`
is passed.

## Method

### Data and splits

- **Dataset:** Food-101, 101 classes, 101,000 images.
- **Split:** stratified by class, seed 42 — **68,175 train / 7,575 validation /
  25,250 test**. The canonical manifest is committed at
  `data/splits/splits.csv`; image paths are relative to the dataset root.
- **Input:** 128×128 RGB.
- **Training augmentation:** RandomResizedCrop(128, scale 0.6–1.0,
  ratio 0.75–1.333), horizontal flip 0.5, colour jitter
  (brightness/contrast/saturation 0.2, hue 0.02).
- **Evaluation:** resize short side to 147, centre crop 128.
- **Normalisation:** ImageNet mean/std.

### Optimisation

- AdamW, FP32, batch size 64, seed 42.
- Head learning rate 1e-3; backbone 1e-4 when fine-tuning.
- ReduceLROnPlateau scheduler.
- Early stopping with patience 8 on validation loss, restoring the best
  checkpoint.
- Epoch budget: 50 for scratch runs (E1, E2), 30 for pretrained runs (E3–E6).

### BatchNorm policy

For every pretrained run, including full fine-tuning, BatchNorm running
statistics stay frozen in eval mode. At L3 the affine parameters still train;
only the running mean/variance are held fixed. Scratch runs use normal training
mode. This is a deliberate design choice recorded in the experiment configs.

### Evaluation protocol

- Validation is safe and repeatable; test is evaluated **once per experiment**
  after the configuration is frozen.
- `scripts/evaluate.py --split test` is refused unless
  `--confirm-final-test` is supplied.
- Test metrics, confusion matrices, per-class metrics and integrity hashes are
  stored under `outputs/eval/test/<EXP>/`.
- The dashboard reads these artefacts; it never runs a model, opens a test
  image, or imports PyTorch.

## Repository layout

```text
configs/                     Experiment YAMLs (6 official + 4 exploratory)
src/food101/                 Dataset, splits, transforms, models, training engine
scripts/                     train.py, evaluate.py, queue, GPU monitor, verification
dashboard/                   Read-only Streamlit application (7 pages)
  assets/figures/            Static architecture JSON extracted from the constructors
  components/                Layout, charts and table helpers
  data/                      Cached artefact loaders and integrity checks
  tests/                     50 tests, including read-only guarantees
  tools/                     make_figures.py (JSON extraction, CPU only)
data/splits/splits.csv       Canonical stratified split manifest
docs/                        Phase reports, audits, figures, errata
reports/                     Standalone HTML audit report
food101_claude_code_handoff/ Design notes, decision register, open items
```

## Quick start

Requirements: Python 3.12 and, for training, a CUDA-capable GPU. The pins target
CUDA 11.8; CPU-only or newer-CUDA setups should install the matching PyTorch
wheels from <https://pytorch.org/get-started/locally/> first.

```powershell
git clone https://github.com/MANARHAMED1/food-101-cnn-comparison.git
cd food-101-cnn-comparison
python -m venv .venv

# Windows PowerShell
.\.venv\Scripts\Activate.ps1
# Linux / macOS: source .venv/bin/activate

pip install -r requirements.txt --extra-index-url https://download.pytorch.org/whl/cu118
```

### Dataset

Download Food-101 from the
[official page](https://data.vision.ee.ethz.ch/cvl/datasets_extra/food-101/)
(about 5 GB) and unpack it so that images live at:

```text
<dataset-root>/images/<class_name>/<image_id>.jpg
```

The default root is `D:/datasets/food-101` in `src/food101/config.py`. Change
that constant (or point it at your own copy) before training or evaluating. The
dataset itself is **not** committed.

### Train

```powershell
python scripts/train.py --config configs/E1.yaml
```

Only the six official configurations run without `--allow-nonofficial`. Each run
writes `outputs/runs/<RUN>/` with `config_resolved.json`, `model.json`,
`metrics.csv`, `summary.json`, `run_settings.json`, checkpoints and environment
snapshots.

### Evaluate

Validation (safe, repeatable):

```powershell
python scripts/evaluate.py --config configs/E6_L3.yaml `
  --checkpoint outputs/runs/<RUN>/checkpoints/best.pt --split val
```

Official test (only after the protocol is frozen):

```powershell
python scripts/evaluate.py --config configs/E6_L3.yaml `
  --checkpoint outputs/runs/<RUN>/checkpoints/best.pt --split test --confirm-final-test
```

Do not re-run the test evaluation without explicit authorisation.

### Dashboard

```powershell
python -m streamlit run dashboard/app.py
```

Opens <http://localhost:8501>. The dashboard is **read-only**: it loads recorded
artefacts from `outputs/` and `data/splits/splits.csv`, caches them in memory,
never imports `torch`, and never writes to the protected tree. The recorded
`outputs/` tree is not committed (size and local paths), so a fresh clone needs
those artefacts copied in before the results pages can render. The architecture
tabs read the committed JSON in `dashboard/assets/figures/` and work without
`outputs/`.

Pages:

| Page | Contents |
|---|---|
| Project Overview | Objective, dataset, architectures, configurations, best model |
| Models | Native Streamlit cards and tables for E1, MobileNetV2, EfficientNetB0, strategies and the pipeline |
| Test Evaluation | Six-experiment metrics, ranking, confusion matrix, per-class analysis |
| Model Comparison | Strategy matrix, metric comparison, evidence-based conclusion |
| Training dynamics | Train/validation curves, learning rates, per-epoch table |
| Performance & resources | Durations, VRAM/RAM/disk, thermal guard, early stopping |
| Methodological notes | What was and was not recorded; read-only statement |

### Tests

```powershell
python -m unittest discover -s dashboard\tests -v
```

**50 tests, all passing.** They cover artefact loading, config and evaluation
hashes, metric reconstruction from confusion matrices, the read-only guarantee
(no PyTorch import; protected tree unchanged), and native rendering of the
Models page. A Streamlit `AppTest` smoke run renders all seven pages with zero
exceptions.

## Documentation

| Document | Purpose |
|---|---|
| [`docs/FINAL_EVALUATION_REPORT.md`](docs/FINAL_EVALUATION_REPORT.md) | Final results and interpretation |
| [`docs/SCIENTIFIC_AUDIT_REPORT.md`](docs/SCIENTIFIC_AUDIT_REPORT.md) | Scientific audit of the experiment matrix |
| [`docs/E6_SCIENTIFIC_REVIEW.md`](docs/E6_SCIENTIFIC_REVIEW.md) | Focused review of the best model |
| [`docs/PRE_EVALUATION_REPORT.md`](docs/PRE_EVALUATION_REPORT.md) | Protocol checks before the test pass |
| [`docs/DATASET_INSPECTION.md`](docs/DATASET_INSPECTION.md) | Food-101 ingestion and validation |
| [`docs/GPU_PERFORMANCE_REPORT.md`](docs/GPU_PERFORMANCE_REPORT.md) | Throughput and memory measurements |
| [`docs/GPU_STABILITY_REPORT.md`](docs/GPU_STABILITY_REPORT.md) | Thermal and stability behaviour |
| [`docs/DASHBOARD_FULL_REPORT.md`](docs/DASHBOARD_FULL_REPORT.md) | Dashboard design, data flow and verification |
| [`docs/ERRATA.md`](docs/ERRATA.md) | Corrections to earlier reports |
| [`docs/CHANGE_LOG.md`](docs/CHANGE_LOG.md) | Chronological project log |
| [`reports/food101_audit_report.html`](reports/food101_audit_report.html) | Standalone HTML audit report |

## Data and artefact availability

- **Included:** source code, configs, split manifest, documentation, static
  architecture JSON, dashboard and tests.
- **Not included:** the Food-101 images, training checkpoints, logs, evaluation
  arrays and monitor traces. They are large and contain local absolute paths.
- **Reproducible inputs:** pretrained ImageNet weights are downloaded by
  torchvision; their URLs and SHA-256 hashes are recorded in each run's
  `model.json`.
- PDF exports of two reports are omitted because they embed local Windows
  paths; the Markdown sources are included.

## Reproducibility notes and limitations

- **One seed (42).** Differences are reported as observed; no confidence
  intervals or significance tests are claimed.
- **One hardware setup.** Training ran on a laptop NVIDIA GTX 1650 (4 GB) with
  an i7-9750H and 16 GB RAM; timings are not portable.
- **128 px resolution** keeps the study feasible on 4 GB of VRAM; results are
  not directly comparable to 224 px Food-101 benchmarks.
- **Frozen BatchNorm** for pretrained runs is intentional but conservative; it
  may slightly reduce fine-tuning performance relative to updating running
  statistics.
- **Single test pass** per experiment. The test split is not used for model
  selection, and re-running it would invalidate the protocol.
- **No test-time augmentation, ensembles or multi-crop evaluation.**
- The dashboard is read-only and depends on local recorded artefacts; it is not
  a live inference service.

## Citation

If you use the Food-101 dataset, cite the original paper:

```bibtex
@inproceedings{bossard14,
  title     = {Food-101 -- Mining Discriminative Components with Random Forests},
  author    = {Bossard, Lukas and Guillaumin, Matthieu and Van Gool, Luc},
  booktitle = {European Conference on Computer Vision},
  year      = {2014}
}
```

## Acknowledgements

- Food-101 dataset: Lukas Bossard, Matthieu Guillaumin and Luc Van Gool.
- Pretrained backbones: `torchvision` (MobileNetV2 and EfficientNetB0,
  ImageNet-1k weights).
- Dashboard: Streamlit, Plotly, pandas.
