# Engineering and Reproducibility (CP5)

## Validated requirements
1. Independent Python `venv` on D:.
2. Modular project structure.
3. One YAML configuration per experiment.
4. Reproducibility with `splits.csv` and seed 42.
5. Logging and checkpoint at every epoch.
6. Tests before training.
7. Select data-loading strategy only after benchmark.

## Suggested repository layout
The exact layout may be refined by the implementation agent, but keep responsibilities separated.

```text
food101-project/
  configs/
    E1.yaml
    E2.yaml
    E3.yaml
    E4_L1.yaml
    E4_L2.yaml
    E4_L3.yaml
    E5.yaml
    E6_L1.yaml
    E6_L2.yaml
    E6_L3.yaml
  src/
    data/
    models/
    training/
    evaluation/
    utils/
  benchmarks/
  tests/
  scripts/
  docs/
  outputs/                 # ignored by Git
  .gitignore
  README.md
  requirements.txt         # or a fully pinned environment file
```

## Configuration and run tracking
Each run must store:
- experiment ID and unique run ID;
- complete resolved YAML;
- Git commit hash (if available);
- random seed;
- package/environment versions;
- dataset split manifest identifier/hash;
- model weights enum;
- resolution, geometry and augmentation;
- optimizer, LR groups, scheduler and weight decay;
- batch size, accumulation, precision;
- epoch logs and best-checkpoint metadata.

Do not overwrite prior runs. Use unique run directories.

## Logging and checkpoints
Save per epoch:
- train loss and metrics;
- validation loss and metrics;
- current learning rate(s);
- epoch duration;
- peak GPU memory where available;
- checkpoint state;
- best validation checkpoint.

Checkpoint at every epoch. Save enough state to resume training (model, optimizer, scheduler, epoch, scaler if AMP, best metric and random states where feasible).

## Tests
At minimum:
- dataset class mapping and sample loading;
- split counts and no train/validation/test overlap;
- tensor shape/dtype/range;
- model output shape `[batch_size, 101]`;
- finite loss and gradients;
- optimizer updates trainable parameters;
- frozen layers remain unchanged;
- expected unfrozen layers update;
- pretrained BatchNorm running stats remain frozen;
- E1/E2 BatchNorm uses normal training behavior;
- checkpoint save/load and resume;
- configuration validation.

## Data and version control
- Dataset and large outputs must not be committed to Git.
- Add dataset paths, venv, caches, logs, checkpoints and generated outputs to `.gitignore`.
- Keep small reproducibility manifests and documentation under version control.
- Do not perform destructive cleanup on C: without the PC owner's approval.
