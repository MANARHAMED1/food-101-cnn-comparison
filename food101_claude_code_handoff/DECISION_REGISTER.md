# Decision Register and Checkpoint Status

## Checkpoint summary

| Checkpoint | Status | Summary |
|---|---|---|
| CP1 — Framework/environment direction | VALIDATED | PyTorch, native Windows, target GTX 1650 laptop; measure actual runtimes |
| CP2 — Experimental design | VALIDATED | E1–E6 core design and controlled comparisons |
| CP3 — Dataset/hardware/data pipeline | DEFERRED TO PHASE 0 | Inspection and benchmark protocol specified; runtime choices pending real measurements |
| CP4 — Model architecture | VALIDATED | G4.1–G4.6 accepted |
| CP5 — Engineering/reproducibility | VALIDATED | G5.1–G5.7 all accepted |
| CP6 — Training/evaluation | VALIDATED | G6.1–G6.10 all accepted |

## CP4 — validated decisions
- G4.1: E1 custom CNN with 8 convolution layers, BatchNorm, ReLU, max-pooling, GAP, Dropout, Linear 256→101.
- G4.2: Dropout p=0.2 for all models.
- G4.3: torchvision MobileNetV2 width multiplier 1.0; explicit ImageNet V1 weights for pretrained variants; H1 classifier.
- G4.4: torchvision EfficientNetB0 with explicit ImageNet V1 weights for pretrained variant; Stochastic Depth disabled (p=0.0); H1 classifier.
- G4.5: pretrained backbone BatchNorm running statistics frozen; affine parameters trainable only in unfrozen blocks. Scratch models use normal BN training.
- G4.6: fine-tuning levels L0–L3 defined by torchvision feature stages. Preserve exact stage definitions in `MODEL_ARCHITECTURE.md`.

## CP5 — all accepted
- G5.1: independent Python `venv` on D:.
- G5.2: modular project structure.
- G5.3: one YAML configuration per experiment.
- G5.4: reproducibility, `splits.csv`, seed 42.
- G5.5: logging and checkpoint at every epoch.
- G5.6: tests before training.
- G5.7: choose data-loading strategy after benchmark.

## CP6 — all accepted
- G6.1: CrossEntropyLoss; test label smoothing on S1.
- G6.2: AdamW and proposed initial LR/weight decay values.
- G6.3: ReduceLROnPlateau with proposed settings.
- G6.4: proposed epoch budgets and early stopping.
- G6.5: E4/E6 test L1, L2, L3; E3/E5 are L0 frozen baselines.
- G6.6: provisional augmentation; finalize details after CP3.
- G6.7: AMP and gradient accumulation only according to benchmark.
- G6.8: Accuracy, Macro F1 and supplementary metrics.
- G6.9: official test set used once for final evaluation.
- G6.10: three seeds on S1 and one seed for full runs.

## Open / deferred items
- Actual CUDA-enabled PyTorch environment and compatible driver.
- Free disk space and cleanup plan on C: (no destructive action without owner approval).
- Final resolution: 128, 160 or 224.
- Image geometry: crop, resize or letterbox.
- Data ingestion: JPEG streaming vs uint8 memmap.
- Batch sizes and precision mode for each experiment.
- Actual GPU throughput, peak VRAM, temperature and throttling.
- Project deadline and exact Git repository path.
- Whether Streamlit dashboard is required (currently optional).
- Whether optional ResNet experiments are feasible after core benchmarks.

## Change control
Claude Code must not alter validated decisions silently. For any proposed change, report:
1. the current decision;
2. new evidence;
3. scientific/engineering impact;
4. alternatives;
5. recommendation;
and wait for explicit user approval.
