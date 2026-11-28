"""Page 2 - Training Analysis."""

from __future__ import annotations

import pandas as pd
import streamlit as st

from ..components import charts, layout
from ..components import tables as tbl
from ..config import EXPERIMENT_BY_KEY, PLOTLY_CONFIG
from ..data.cache import dashboard_data


def _summary_rows(runs: dict) -> pd.DataFrame:
    rows = []
    for run in runs.values():
        rows.append(
            {
                "Experiment": run.spec.label,
                "Best epoch": run.best_epoch,
                "Best val loss": round(float(run.best_row["val_loss"]), 4),
                "Best val Top-1": round(float(run.best_row["val_top1"]) * 100, 2),
                "Final epoch": run.epochs,
                "Final val loss": round(float(run.final_row["val_loss"]), 4),
                "Final val Top-1": round(float(run.final_row["val_top1"]) * 100, 2),
                "Epochs after best": run.epochs_since_best,
                "Early stop": "Yes" if run.stopped_early else "No",
            }
        )
    return pd.DataFrame(rows)


def _epoch_table(run) -> pd.DataFrame:
    frame = run.metrics.copy()
    status = []
    for epoch in frame["epoch"]:
        marks = []
        if int(epoch) == run.best_epoch:
            marks.append("Selected checkpoint")
        if int(epoch) == run.epochs:
            marks.append("Final epoch")
        status.append(" · ".join(marks))
    table = pd.DataFrame(
        {
            "Epoch": frame["epoch"].astype(int),
            "Train loss": frame["train_loss"].round(4),
            "Val loss": frame["val_loss"].round(4),
            "Train Top-1": (frame["train_top1"] * 100).round(2),
            "Val Top-1": (frame["val_top1"] * 100).round(2),
            "Val Top-5": (frame["val_top5"] * 100).round(2),
            "Val Macro-F1": (frame["val_macro_f1"] * 100).round(2),
            "Head LR": frame["lr_head"],
            "Backbone LR": frame["lr_backbone"],
            "Epoch time (s)": frame["epoch_secs"].round(1),
            "Improved": frame["improved"].fillna(0).astype(int),
            "Since best": frame["epochs_without_improvement"].fillna(0).astype(int),
            "Status": status,
        }
    )
    return table


def render() -> None:
    data = dashboard_data()
    layout.page_header(
        "Training analysis",
        "Validation curves and checkpoint selection",
        "Per-epoch training and validation metrics for the six recorded runs. Solid lines are "
        "validation, dotted lines are training. The star marks the minimum-validation-loss epoch "
        "whose checkpoint was kept.",
    )

    keys = list(data.runs)
    selected_keys = st.multiselect(
        "Experiments",
        options=keys,
        default=keys,
        format_func=lambda key: EXPERIMENT_BY_KEY[key].title,
        help="Select one or more runs. The selected model is drawn with a heavier line.",
    )
    if not selected_keys:
        st.info("Select at least one experiment to draw the curves.")
        return

    controls = st.columns([1, 1, 2])
    with controls[0]:
        show_best = st.toggle("Best-checkpoint markers", value=True, key="training_best_markers")
    with controls[1]:
        shade_best = st.toggle(
            "Shade post-best epochs",
            value=False,
            key="training_shade_best",
            help="Applies when exactly one experiment is selected.",
        )
    with controls[2]:
        st.caption(
            "Checkpoint selection uses validation loss. A later epoch with higher validation Top-1 "
            "is still not the selected checkpoint."
        )

    runs = {key: data.runs[key] for key in selected_keys}

    st.plotly_chart(
        charts.training_metric(
            runs,
            "train_loss",
            "val_loss",
            "Cross-entropy loss",
            show_best=show_best,
            shade_best=shade_best and len(runs) == 1,
        ),
        config=PLOTLY_CONFIG,
    )
    st.plotly_chart(
        charts.training_metric(
            runs,
            "train_top1",
            "val_top1",
            "Top-1 accuracy",
            percent=True,
            show_best=show_best,
            shade_best=shade_best and len(runs) == 1,
        ),
        config=PLOTLY_CONFIG,
    )

    layout.section(
        "Learning rate",
        "Head learning rate for every run. Dashed lines are the backbone group, recorded only for "
        "the two full fine-tuning runs (E4_L3 and E6_L3).",
    )
    st.plotly_chart(charts.learning_rate(runs), config=PLOTLY_CONFIG)
    missing_lr = [run.spec.label for run in runs.values() if not run.has_lr_backbone]
    if missing_lr:
        st.caption(
            "Backbone learning rate: not recorded for "
            + ", ".join(missing_lr)
            + " because those runs update a single parameter group."
        )

    layout.section(
        "Best checkpoint versus final epoch",
        "Values at the selected checkpoint and at the last completed epoch.",
    )
    summary = _summary_rows(runs)
    tbl.show_table(
        summary,
        column_config={
            "Best val Top-1": st.column_config.NumberColumn(format="%.2f%%"),
            "Final val Top-1": st.column_config.NumberColumn(format="%.2f%%"),
        },
    )

    layout.section(
        "Epoch detail",
        "Full recorded history for one experiment. The selected checkpoint row is labelled explicitly.",
    )
    detail_key = st.selectbox(
        "Experiment",
        options=selected_keys,
        format_func=lambda key: EXPERIMENT_BY_KEY[key].title,
        key="training_detail_experiment",
    )
    run = data.runs[detail_key]
    table = _epoch_table(run)
    tbl.show_table(
        table,
        column_config={
            "Train Top-1": st.column_config.NumberColumn(format="%.2f%%"),
            "Val Top-1": st.column_config.NumberColumn(format="%.2f%%"),
            "Val Top-5": st.column_config.NumberColumn(format="%.2f%%"),
            "Val Macro-F1": st.column_config.NumberColumn(format="%.2f%%"),
            "Head LR": st.column_config.NumberColumn(format="%.2e"),
            "Backbone LR": st.column_config.NumberColumn(format="%.2e"),
        },
        height=420,
    )
    layout.footnote(
        f"{run.spec.label}: selected checkpoint epoch {run.best_epoch}; final epoch {run.epochs}. "
        f"Best validation loss {float(run.best_row['val_loss']):.4f}; final validation loss "
        f"{float(run.final_row['val_loss']):.4f}."
    )
