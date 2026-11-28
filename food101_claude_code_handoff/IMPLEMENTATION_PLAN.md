# Implementation Roadmap

Claude Code must work phase by phase. Do not implement the whole project in one pass.

## Phase 0 — Data and Hardware Inspection
Follow `PHASE0_AND_CP3.md`. Verify machine, recover CUDA with owner approval, inspect dataset, benchmark B1–B8, measure ingestion and thermal stability. Produce inspection reports. Stop for user review of resolution, geometry, data loader, batch sizes and precision.

## Phase 1 — Project setup and reproducible data pipeline
- Create venv on D:.
- Create modular repository structure.
- Pin dependencies after confirming compatible versions.
- Implement dataset reader and split manifest.
- Implement data integrity and leakage tests.
- Implement candidate data loaders only as needed for benchmark.
- Save data statistics and sample visualizations.
- Validate split counts and class mapping.
Stop for approval.

## Phase 2 — Model implementation and architecture validation
- Implement E1–E6 according to `MODEL_ARCHITECTURE.md`.
- Implement L0–L3 unfreezing.
- Implement pretrained BatchNorm policy.
- Validate model output shapes, trainable parameter counts, weight enums and parameter updates.
- Re-measure actual parameter counts on installed torchvision.
Stop for approval.

## Phase 3 — Small-scale pipeline tests
- Run S1 smoke tests.
- Test forward/backward, optimizer, scheduler, checkpoint/resume and metrics.
- Test AMP only if Phase 0 benchmark supports it.
- Test label smoothing 0.0 vs 0.1 on S1.
- Run selected S1 comparisons with three seeds.
- Confirm end-to-end throughput and memory.
Stop for approval before full training.

## Phase 4 — Controlled full training
- Run the approved E1–E6 matrix.
- Use approved resolution, geometry, batch sizes, precision and YAML configs.
- Save checkpoints every epoch and preserve run artifacts.
- Monitor thermal and memory behavior.
- Do not start optional ResNet or dashboard work before core runs complete.

## Phase 5 — Evaluation and comparison
- Select checkpoints using validation only.
- Run official test evaluation once after protocol is frozen.
- Produce metrics, confusion matrices, per-class analysis, runtime and resource comparisons.
- Keep hardware-specific times clearly labeled.

## Phase 6 — Final analysis and deliverables
- Compare models using the predefined scientific axes.
- Discuss limitations, noisy train labels, seed limitations and compute constraints.
- Prepare final report, plots, tables, reproducibility instructions and demo if required.
- Streamlit is optional unless course requirements say otherwise.

## Phase-gate procedure
At each phase:
1. State objective and exact tasks.
2. Implement only the current phase.
3. Run validations and show actual outputs.
4. Separate facts, estimates and unresolved issues.
5. Summarize files changed and commands run.
6. Stop and wait for user approval before the next major phase.
