# Training and Evaluation Protocol (CP6)

## Validated training decisions

### Loss
- `CrossEntropyLoss`.
- Evaluate label smoothing on S1, comparing 0.0 and 0.1. Do not assume it improves results.

### Optimizer and initial hyperparameters
Use AdamW as the initial optimizer:
| Model group | Initial LR |
|---|---:|
| E1/E2 scratch | 1e-3 |
| E3/E5 frozen head | 1e-3 |
| E4/E6 fine-tuning backbone | 1e-4 |
| E4/E6 classifier head | 1e-3 |

Initial weight decay: `1e-4`.
These are accepted starting values, not guaranteed optimal values. Record exact values in YAML.

### Scheduler
`ReduceLROnPlateau`:
- monitor validation loss;
- factor 0.1;
- patience 3;
- minimum LR 1e-6.
For multiple parameter groups, verify scheduler behavior and log each group's LR.

### Epoch budgets and early stopping
Maximum epochs:
- E1/E2 scratch: 50.
- E3/E5 frozen: 30.
- E4/E6 fine-tuning: 30.
Early stopping:
- monitor validation loss;
- patience 8;
- restore best validation checkpoint.
Scheduler patience and early-stopping patience are independent.

These budgets may be reduced only with explicit explanation if the measured compute/time budget makes them infeasible. Do not silently change them.

## Fine-tuning matrix
- E3 MobileNetV2: L0 head only.
- E4 MobileNetV2: L1, L2 and L3.
- E5 EfficientNetB0: L0 head only.
- E6 EfficientNetB0: L1, L2 and L3.

CP4 defines the exact stage ranges. Do not replace them with vague “unfreeze last 30–40 layers”.

## Data augmentation
The general augmentation family is accepted, while exact parameters are deferred until CP3:
- random horizontal flip;
- random resized crop / geometry policy selected after dataset inspection;
- mild color jitter;
- normalization appropriate to the selected pretrained weights and training protocol.
Apply the same augmentation policy in direct comparisons unless a controlled ablation explicitly tests a difference. Validation and test transforms must be deterministic and must not include training augmentation.

## Precision and memory
- FP32 is the baseline.
- AMP only if benchmark shows a useful speed or memory benefit and numerical behavior is stable.
- GTX 1650 has no Tensor Cores; do not assume AMP accelerates it.
- Gradient accumulation is a memory workaround when required, not a free equivalent in every training detail. Record effective batch size and accumulation steps.
- Do not compare throughput from Kaggle and the local laptop as equivalent hardware.

## Metrics
Primary:
- Top-1 accuracy;
- Macro F1.

Supplementary:
- per-class precision and recall;
- confusion matrix;
- Top-5 accuracy;
- training time and epoch duration;
- inference latency and images/sec;
- peak VRAM.

Report class-wise behavior and not only aggregate accuracy.

## Evaluation rules
- Validation is used for model selection, scheduler and early stopping.
- Official test set is held untouched until final model/protocol selection.
- Run final test evaluation once after choices are frozen.
- Report the test protocol and all selected checkpoints.
- Do not tune hyperparameters against test results.

## Seeds and statistical limitations
- Use three seeds on S1 for selected experiments/ablations.
- Use one seed for full Food-101 runs.
- Report the limitation: one full-data seed does not provide a robust estimate of run-to-run variance.
- Do not claim statistical significance from a small observed difference without an appropriate analysis.
