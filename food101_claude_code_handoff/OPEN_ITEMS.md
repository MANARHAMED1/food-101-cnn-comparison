# Open Items and Risks

## Must be resolved before full training
1. Verify the teammate's current GPU driver and CUDA availability.
2. Resolve CPU-only PyTorch installation using an officially compatible Windows build.
3. Confirm adequate free disk space on D: and safe plan for C:; no destructive cleanup without approval.
4. Inspect actual Food-101 files, class counts, image dimensions and corrupt files.
5. Select resolution and image geometry from evidence.
6. Select JPEG streaming or uint8 memmap from throughput/RAM/disk measurements.
7. Select batch sizes and AMP policy from B1–B8 and real-data pilot.
8. Complete thermal stability check.
9. Confirm actual deadline and Git repository location.

## Scientific risks
- Training labels in the official training set are noisy by dataset design.
- Different resolutions can confound comparisons; direct comparisons must match resolution.
- E1 vs E2 changes architecture family and is not a single-factor experiment.
- E2 vs E4 compares scratch and pretrained initialization but training configuration must be documented carefully.
- A single seed on full runs limits conclusions about variance.
- Kaggle results use different hardware and cannot be directly compared by wall-clock time.
- Optional ResNet50 increases scope and compute.

## Optional items
- ResNet50 FE.
- ResNet50 FT on Kaggle.
- Streamlit dashboard.
These are not core requirements unless the course or supervisor explicitly requires them.
