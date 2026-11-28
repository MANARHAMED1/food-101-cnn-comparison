# Experimental Design

## Core experiments

| ID | Architecture | Initialization | Backbone mode | Purpose |
|---|---|---|---|---|
| E1 | Custom CNN | Random | Full training | Custom baseline |
| E2 | MobileNetV2 | Random | Full training | Standard architecture trained from scratch |
| E3 | MobileNetV2 | ImageNet V1 | Frozen backbone (L0) | Frozen pretrained baseline |
| E4 | MobileNetV2 | ImageNet V1 | Fine-tuning L1/L2/L3 | Fine-tuning effect |
| E5 | EfficientNetB0 | ImageNet V1 | Frozen backbone (L0) | Frozen pretrained baseline |
| E6 | EfficientNetB0 | ImageNet V1 | Fine-tuning L1/L2/L3 | Fine-tuning effect |

EfficientNetB0 trained from scratch is excluded from the core project due to compute constraints and the study's scope.

## Scientific comparisons
- E1 vs E2: custom CNN versus standard MobileNetV2, both trained from scratch. This compares architecture families, not just one isolated factor.
- E2 vs E4: effect of ImageNet initialization using the MobileNetV2 family and same classifier design; document that E4 also uses the selected fine-tuning protocol.
- E3 vs E4: effect of unfreezing/fine-tuning MobileNetV2.
- E5 vs E6: effect of unfreezing/fine-tuning EfficientNetB0.
- E4 vs E6: comparison of pretrained backbone families under matched input resolution and comparable training protocol.
- E1 vs E6: descriptive comparison only; architecture and initialization both differ.

## Fair-comparison rules
- Each direct comparison must use the same input resolution, data split, evaluation protocol and compatible augmentation.
- The main experiment matrix uses one common resolution, selected after Phase 0 benchmarking.
- A separate 224-pixel pretrained-model block may be considered only as an explicitly labeled supplementary resolution study; it must not be mixed into a direct comparison against a different-resolution model.
- Keep model-specific optimization details explicit. If learning rates differ by backbone/head, record them in YAML and explain why.
- Report both accuracy and computational cost. Do not rank models solely by accuracy.

## Data protocol
- Stratified train/validation split from official training data: 68,175 / 7,575.
- Official test: 25,250, untouched until final evaluation.
- S1: 20 classes from final training data, internal 80/20 split, used for development and ablations.
- Three seeds on S1 for selected comparisons; one seed for full runs. State this limitation in the report.

## Optional extensions
- ResNet50 FE may be considered only after core E1–E6 are running and benchmark results show enough time/compute.
- ResNet50 FT on Kaggle is optional fallback only; report it separately because hardware differs.
- Streamlit dashboard is optional unless required by the course.
