# Model Architecture Specification

## Shared classifier head H1
For MobileNetV2 and EfficientNetB0:
1. Global Average Pooling is provided by the architecture's feature/classifier flow as appropriate.
2. Dropout p=0.2.
3. Linear layer 1280→101.
For E1, GAP produces 256 features, followed by Dropout p=0.2 and Linear 256→101.

All models output 101 logits. Use CrossEntropyLoss with logits; do not apply softmax inside the model during training.

## E1 — Custom CNN (validated)
- Stem: Conv 3×3, stride 2, 3→32; BatchNorm; ReLU.
- Stage 1: Conv 3×3 32→32; BN; ReLU; MaxPool 2×2.
- Stage 2: two Conv 3×3 blocks 32→64 and 64→64; each BN + ReLU; MaxPool.
- Stage 3: two Conv 3×3 blocks 64→128 and 128→128; each BN + ReLU; MaxPool.
- Stage 4: two Conv 3×3 blocks 128→256 and 256→256; each BN + ReLU; no further pooling.
- GAP → Dropout(0.2) → Linear(256, 101).
- 8 convolution layers; convolution bias disabled where followed by BN; He/Kaiming initialization.
- At 128 input, final feature map is 256×8×8. GAP makes the classifier independent of spatial input size.

## E2/E3/E4 — MobileNetV2 (validated)
- torchvision `mobilenet_v2`, width multiplier 1.0.
- Backbone uses `features[0:19]` (stem, inverted residual blocks and final feature convolution).
- E2: random initialization.
- E3/E4: explicit `MobileNet_V2_Weights.IMAGENET1K_V1`; do not use `DEFAULT`.
- Replace original classifier with H1: Dropout(0.2) → Linear(1280, 101).

## E5/E6 — EfficientNetB0 (validated)
- torchvision `efficientnet_b0`.
- E5/E6 use explicit V1 ImageNet weights; do not use `DEFAULT`.
- Replace original classifier with H1: Dropout(0.2) → Linear(1280, 101).
- Stochastic Depth disabled with p=0.0, as validated, to avoid an extra regularization difference from MobileNetV2.

## BatchNorm policy (validated)
For pretrained backbones:
- Freeze running mean/variance updates by keeping BatchNorm modules in eval mode, including within unfrozen stages.
- BatchNorm affine parameters (gamma/beta) are trainable in unfrozen blocks and frozen in frozen blocks.
- Important PyTorch implementation detail: calling `model.train()` reactivates BatchNorm training behavior. Re-apply eval mode to pretrained-backbone BN modules after each `model.train()` call.
For E1 and E2 scratch training, BatchNorm follows normal training mode.

## Fine-tuning levels (validated)
Use torchvision feature-stage indexing. Confirm actual module names and parameter counts in the installed torchvision version during Phase 2.

| Level | MobileNetV2 | EfficientNetB0 |
|---|---|---|
| L0 | Head only | Head only |
| L1 | `features[17:19]` + head | `features[7:9]` + head |
| L2 | `features[14:19]` + head | `features[6:9]` + head |
| L3 | Full model | Full model |

Parameter-count reference from the CP4 analytical calculation (must be re-measured on actual instantiated 101-class models):
- MobileNetV2 backbone: 2,223,872; H1: 129,381; total: 2,353,253.
- EfficientNetB0 backbone: 4,007,548; H1: 129,381; total: 4,136,929.
- E1 total: 1,199,173.
These are design-time counts, not measured runtime results.

## Implementation validation
Before training, print and save:
- model summary / layer names;
- total and trainable parameter counts;
- output tensor shape for a dummy batch;
- BatchNorm training/eval state;
- exact pretrained weight enum;
- Stochastic Depth probability for EfficientNetB0;
- trainable stages for each L0–L3 level.
