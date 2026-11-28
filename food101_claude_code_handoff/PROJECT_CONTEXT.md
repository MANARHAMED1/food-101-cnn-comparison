# Project Context

## Project
Food-101 image classification. The project compares a custom CNN and two ImageNet-pretrained architecture families under controlled training conditions.

## Team and execution environment
The project is performed by two students. The target training machine is the teammate's ASUS ROG Strix G531GT laptop, as described in the supplied hardware-audit PDF. Claude Code is expected to execute implementation and benchmarks on that target machine. Exact repository location and project deadline remain unspecified.

## Dataset facts
Food-101 contains 101 food categories, with 750 official training images and 250 official test images per category:
- Official train: 75,750 images.
- Official test: 25,250 images.
- The original training labels are intentionally noisy; the official test labels were manually cleaned.
- The paper reports maximum image side length of 512 pixels.
- The paper does not establish the full aspect-ratio distribution. Inspect actual files.

## Proposed split (validated design)
Split the official training set in a stratified manner:
- Train: 68,175 images (675 per class).
- Validation: 7,575 images (75 per class).
- Official test: 25,250 images, held out for final evaluation.
- Split seed: 42.
Store the split manifest in `splits.csv`. Verify no overlap and exact class counts.

## Development subset S1
S1 is a development subset of 20 randomly selected classes, drawn only from the final training portion. Use an internal stratified 80/20 train/validation split. S1 is for pipeline debugging, pilot runs, tuning and ablations; it is not the final test set and must not be used to claim final Food-101 performance. Use three seeds for selected S1 comparisons to estimate variability.

## Execution principles
- PyTorch, native Windows, as selected in CP1.
- Local execution is the primary target.
- Kaggle is an optional fallback only; results from different hardware must be reported separately and wall-clock times must not be compared as if they came from the same GPU.
- Keep the official test set isolated until final evaluation.
- Clearly distinguish measured facts, estimates, assumptions and recommendations.
