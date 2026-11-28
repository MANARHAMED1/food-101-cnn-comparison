# Food-101 — Claude Code Handoff

## Purpose
This package transfers the validated project design and implementation constraints to Claude Code. Claude Code is the implementation agent; it must not silently redesign the scientific protocol.

## Read first
1. `PROJECT_CONTEXT.md`
2. `DECISION_REGISTER.md`
3. `EXPERIMENTAL_DESIGN.md`
4. `MODEL_ARCHITECTURE.md`
5. `PHASE0_AND_CP3.md`
6. `IMPLEMENTATION_PLAN.md`
7. `TRAINING_EVALUATION.md`
8. `ENGINEERING_AND_REPRODUCIBILITY.md`
9. `CLAUDE_CODE_INSTRUCTIONS.md`

## Status convention
- **VALIDATED**: explicitly accepted in the conversation.
- **PROPOSED / NOT YET VALIDATED**: recommendation or design proposal awaiting explicit approval.
- **DEFERRED TO PHASE 0**: requires measurement or inspection on the target machine/dataset.
- **OPTIONAL**: outside the mandatory core scope.

## Important boundary
The hardware audit PDF describes the teammate's machine, but its measurements have not been independently re-run in this implementation environment. Treat its values as *reported audit results* until Phase 0 verifies them.

Do not invent Phase 0 results. Do not start full training before Phase 0, environment validation, benchmark, and the small-scale pipeline test.

## Project status
- CP1: validated.
- CP2: validated.
- CP3: deferred; the inspection protocol is specified, actual measurements remain pending.
- CP4: validated, including G4.1–G4.6.
- CP5: validated, including G5.1–G5.7.
- CP6: validated, including G6.1–G6.10.
