# Instructions for Claude Code

You are the implementation agent for the Food-101 project. This package is the source of truth for project scope and validated design decisions.

## Authority and change control
- Read all handoff documents before coding.
- Treat entries marked VALIDATED as binding.
- Do not silently change the experiment matrix, architecture, BatchNorm policy, loss/optimizer starting values, evaluation split or test protocol.
- If new evidence suggests a change, explain it and request explicit approval.
- Do not interpret estimates as measurements.
- The teammate's hardware PDF is an audit report, not proof that the current machine state is unchanged.

## Target machine
The intended execution target is the teammate's ASUS ROG Strix laptop. Confirm that you are actually running on that machine before executing hardware inspection or GPU benchmarks. If not, do not pretend the measurements represent the target laptop.

## First actions
1. Read this package.
2. Confirm repository location and target machine.
3. Inspect current machine state read-only.
4. Report driver, GPU, RAM, disk, Python and PyTorch/CUDA status.
5. Propose compatible CUDA/PyTorch recovery options.
6. Obtain explicit approval before driver changes, package removal, disk cleanup or other system modifications.

## Coding discipline
- Use a dedicated venv on D:.
- Keep dataset and large outputs outside Git.
- Use YAML configs and unique run IDs.
- Write tests before full training.
- Log full configuration and environment metadata.
- Save checkpoints every epoch.
- Do not create fake benchmark reports or sample results that look real.
- Do not use official test data for tuning.
- Do not start full training until the user approves Phase 0 and Phase 3 results.

## Reporting format at each phase
Provide:
- objective;
- files created/modified;
- commands executed;
- actual outputs/results;
- validation status;
- problems and uncertainties;
- decisions requiring user approval;
- next phase proposal.

Then stop and wait for approval.

## Scope discipline
Core scope is E1–E6. ResNet50 and Streamlit are optional extensions. Kaggle is a fallback only and must be reported separately. Do not let optional work delay core experiments.
