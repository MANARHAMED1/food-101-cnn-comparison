"""Appendix page - Methodological notes."""

from __future__ import annotations

import streamlit as st

from ..components import layout


def render() -> None:
    layout.page_header(
        "Methodological notes",
        "Limits of the recorded artefacts",
        "Short notes on what was and was not saved during the study. Nothing here is "
        "regenerated or estimated.",
    )
    layout.section("What was recorded")
    st.markdown(
        "- Every experiment wrote `metrics.csv`, `summary.json`, `config_resolved.json`, "
        "`model.json`, `run_settings.json` and `checkpoints/best.json`.\n"
        "- Each experiment was evaluated once on the consumed test split, producing "
        "`eval_test.json`, `eval_test.cm.npy` and `predictions_test.csv`.\n"
        "- High-frequency system monitors were recorded for all six runs (E1 partially).\n"
        "- Class order and split counts come from `data/splits/splits.csv`."
    )
    layout.section("What was not recorded")
    st.markdown(
        "- **No validation predictions and no validation confusion matrix.** Per-class "
        "validation analysis is therefore not possible without re-running validation, "
        "which is out of scope.\n"
        "- **No full test probability matrix.** Only the top-1 probability and the top-5 "
        "class names were stored, so ROC, precision-recall and calibration curves cannot "
        "be produced from the existing artefacts.\n"
        "- **No inference-speed benchmark.** The stored `secs` / `img_s` are the wall time "
        "of the single evaluation pass; they describe that pass only."
    )
    layout.section("BatchNorm policy (runtime)")
    st.markdown(
        "- Scratch runs (E1, E2): BatchNorm in normal training mode - running statistics "
        "update during training.\n"
        "- Pretrained runs (E3, E4_L3, E5, E6_L3): backbone BatchNorm is forced to "
        "`eval()` after every `model.train()` call, so running statistics stay frozen "
        "(ImageNet values) even in unfrozen blocks; affine parameters (gamma/beta) are "
        "trainable only in unfrozen blocks.\n"
        "- Evaluation always calls `model.eval()`.\n"
        "- **Note:** `model.json` records a build-time `bn_report` snapshot (all BN modules "
        "in training mode at construction). It does not reflect the runtime policy above; "
        "the runtime policy is documented in `src/food101/models/factories.py` and "
        "`src/food101/training/engine.py`."
    )
    layout.section("Consequences for this dashboard")
    st.markdown(
        "- Validation and test metrics are reported separately and are never mixed.\n"
        "- Official test metrics are read from `outputs/eval/test/`, never recomputed.\n"
        "- Missing measurements (E1 RAM and disk) are shown as \"Not recorded\" rather "
        "than estimated.\n"
        "- The dashboard imports no model code, runs no inference and decodes no test image.\n"
        "- E1 and E2 differ by only 0.11 pp Top-1, within the ~1.1 pp approximate "
        "confidence-interval margin; they are not distinguishable by this interval. No "
        "paired significance test or multi-seed experiment was performed.\n"
        "- The validation/test Top-1 gap (~4.5-5.9 pp) is an observed difference between "
        "two partitions (7,575 vs 25,250 images; 75 vs 250 per class). Its cause is "
        "unverified; the smaller validation sample is a plausible contributor to "
        "per-class variability, not a proven explanation."
    )
    st.caption("See docs/FINAL_EVALUATION_REPORT.md for the full evaluation narrative.")