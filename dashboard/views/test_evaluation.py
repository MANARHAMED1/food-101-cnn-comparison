"""Page 2 - Test Evaluation (authoritative single test pass).

One clear summary table of all six experiments, a model ranking, the best model
highlighted, a selectable confusion matrix, and per-class / confidence analysis
in collapsed optional expanders. Validation and test are never mixed.
"""

from __future__ import annotations

import numpy as np
import pandas as pd
import streamlit as st

from ..components import charts, layout
from ..components import tables as tbl
from ..config import EXPERIMENT_BY_KEY, NOT_RECORDED, PLOTLY_CONFIG
from ..data.cache import dashboard_data, predictions


def _strategy_label(run) -> str:
    return run.spec.mode_title.capitalize() if run.spec.mode != "finetune" else f"Fine-tuned {run.spec.level}"


def _summary_frame(data) -> pd.DataFrame:
    ranked = sorted(data.tests.values(), key=lambda test: test.top1, reverse=True)
    rows = []
    for rank, test in enumerate(ranked, start=1):
        run = data.runs[test.spec.key]
        rows.append(
            {
                "Rank": rank,
                "Experiment": test.spec.key,
                "Architecture": run.spec.architecture,
                "Strategy": _strategy_label(run),
                "Checkpoint epoch": test.epoch,
                "Test loss": round(test.loss, 4),
                "Test Top-1 (%)": round(test.top1 * 100, 2),
                "Test Top-5 (%)": round(test.top5 * 100, 2),
                "Test Macro-F1 (%)": round(test.macro_f1 * 100, 2),
                "Best model": "★ Best" if test.spec.key == data.selected_key else "",
            }
        )
    return pd.DataFrame(rows)


def _kpis(test) -> None:
    layout.metric_row(
        [
            ("Test loss", f"{test.loss:.4f}", "Stored cross-entropy on the consumed test split."),
            ("Top-1", tbl.pct_text(test.top1), "Top-1 accuracy over 25,250 images."),
            ("Top-5", tbl.pct_text(test.top5), "Top-5 accuracy over 25,250 images."),
            ("Macro-F1", tbl.pct_text(test.macro_f1), "Unweighted mean of the 101 per-class F1 scores."),
            ("Macro precision", tbl.pct_text(test.macro_precision), "Unweighted mean per-class precision."),
            ("Macro recall", tbl.pct_text(test.macro_recall), "Unweighted mean per-class recall."),
        ]
    )
    st.caption(
        f"{test.n:,} test images · selected checkpoint epoch {test.epoch} · "
        f"stored inference throughput {test.inference_img_s:,.1f} img/s (measured, single pass)."
    )


def _confusions(test, limit: int = 15) -> pd.DataFrame:
    cm = test.cm
    support = cm.sum(axis=1)
    off = cm.copy()
    np.fill_diagonal(off, 0)
    order = np.argsort(off, axis=None)[::-1]
    rows = []
    for flat in order:
        true_index, predicted_index = np.unravel_index(flat, off.shape)
        count = int(off[true_index, predicted_index])
        if count <= 0 or len(rows) >= limit:
            break
        rows.append(
            {
                "True class": test.class_names[true_index].replace("_", " "),
                "Predicted as": test.class_names[predicted_index].replace("_", " "),
                "Images": count,
                "% of true class": round(count / support[true_index] * 100, 2),
            }
        )
    return pd.DataFrame(rows)


def _subset(test, mode: str) -> tuple[np.ndarray, tuple[str, ...]]:
    cm = test.cm
    if mode.startswith("All"):
        indices = np.arange(len(test.class_names))
    elif mode.startswith("20 most confused"):
        off = cm.astype(float).copy()
        np.fill_diagonal(off, 0)
        mass = off.sum(axis=1) + off.sum(axis=0)
        indices = np.sort(np.argsort(mass)[::-1][:20])
    else:
        lowest = test.per_class.sort_values("f1").head(20)["class"].tolist()
        lookup = {name: index for index, name in enumerate(test.class_names)}
        indices = np.sort(np.array([lookup[name] for name in lowest]))
    classes = tuple(test.class_names[index] for index in indices)
    return cm[np.ix_(indices, indices)], classes


def _confusion_tab(test) -> None:
    controls = st.columns([1.2, 2])
    with controls[0]:
        view = st.segmented_control(
            "Matrix view",
            options=["Row-normalised", "Counts"],
            default="Row-normalised",
            key="te_matrix_view",
        )
    with controls[1]:
        mode = st.selectbox(
            "Classes shown",
            options=["All 101 classes", "20 most confused classes", "20 lowest per-class F1"],
            index=0,
            key="te_matrix_subset",
        )
    matrix, classes = _subset(test, mode or "All 101 classes")
    st.plotly_chart(
        charts.confusion_heatmap(matrix, classes, normalise=(view or "Row-normalised") == "Row-normalised"),
        config=PLOTLY_CONFIG,
    )
    st.caption(
        "Rows are true classes and columns are predicted classes. The row-normalised view is "
        "per-class recall; the count view shows absolute images. Diagonal cells are correct."
    )
    layout.section("Most frequent confusions", "Largest off-diagonal counts across all 101 classes.")
    tbl.show_table(_confusions(test), hide_index=True)


def _per_class_tab(test) -> None:
    frame = test.per_class.copy()
    controls = st.columns([1.4, 1])
    with controls[0]:
        term = st.text_input("Filter classes", value="", placeholder="e.g. cake, soup, steak", key="te_class_filter")
    with controls[1]:
        order = st.selectbox("Order", options=["Lowest F1 first", "Highest F1 first", "Name A–Z"], key="te_class_order")
    if term:
        frame = frame[frame["class"].str.contains(term, case=False, regex=False)]
    if order == "Lowest F1 first":
        frame = frame.sort_values("f1", ascending=True)
    elif order == "Highest F1 first":
        frame = frame.sort_values("f1", ascending=False)
    else:
        frame = frame.sort_values("class")
    display = pd.DataFrame(
        {
            "Class": frame["class"].str.replace("_", " ").to_numpy(),
            "Support": frame["support"].to_numpy(),
            "Precision (%)": (frame["precision"] * 100).round(2).to_numpy(),
            "Recall (%)": (frame["recall"] * 100).round(2).to_numpy(),
            "F1 (%)": (frame["f1"] * 100).round(2).to_numpy(),
        }
    )
    tbl.show_table(display, height=430)
    download = test.per_class.copy()
    download["class"] = download["class"].str.replace("_", " ")
    st.download_button(
        "Download per-class metrics as CSV",
        data=download.to_csv(index=False).encode("utf-8"),
        file_name=f"food101_{test.spec.key}_test_per_class.csv",
        mime="text/csv",
        key=f"te_download_{test.spec.key}",
    )
    columns = st.columns(2, gap="large")
    with columns[0]:
        st.markdown("**Highest per-class F1**")
        st.plotly_chart(charts.class_rank_chart(test.per_class, best=True), config=PLOTLY_CONFIG)
    with columns[1]:
        st.markdown("**Lowest per-class F1**")
        st.plotly_chart(charts.class_rank_chart(test.per_class, best=False), config=PLOTLY_CONFIG)


def _decile_table(frame: pd.DataFrame) -> pd.DataFrame:
    edges = np.linspace(0.0, 1.0, 11)
    values = frame["top1_prob"].to_numpy(dtype=float)
    correct = frame["correct"].to_numpy(dtype=int)
    bucket = np.clip(np.digitize(values, edges[1:-1], right=False), 0, 9)
    rows = []
    for index in range(10):
        mask = bucket == index
        count = int(mask.sum())
        if count == 0:
            rows.append({"low": float(edges[index]), "high": float(edges[index + 1]), "count": 0,
                         "accuracy": float("nan"), "mean_confidence": float("nan")})
            continue
        rows.append({"low": float(edges[index]), "high": float(edges[index + 1]), "count": count,
                     "accuracy": float(correct[mask].mean()), "mean_confidence": float(values[mask].mean())})
    return pd.DataFrame(rows)


def _per_class_tab(test) -> None:
    frame = test.per_class.copy()
    controls = st.columns([1.4, 1])
    with controls[0]:
        term = st.text_input("Filter classes", value="", placeholder="e.g. cake, soup, steak", key="te_class_filter")
    with controls[1]:
        order = st.selectbox("Order", options=["Lowest F1 first", "Highest F1 first", "Name A-Z"], key="te_class_order")
    if term:
        frame = frame[frame["class"].str.contains(term, case=False, regex=False)]
    if order == "Lowest F1 first":
        frame = frame.sort_values("f1", ascending=True)
    elif order == "Highest F1 first":
        frame = frame.sort_values("f1", ascending=False)
    else:
        frame = frame.sort_values("class")
    display = pd.DataFrame(
        {
            "Class": frame["class"].str.replace("_", " ").to_numpy(),
            "Support": frame["support"].to_numpy(),
            "Precision (%)": (frame["precision"] * 100).round(2).to_numpy(),
            "Recall (%)": (frame["recall"] * 100).round(2).to_numpy(),
            "F1 (%)": (frame["f1"] * 100).round(2).to_numpy(),
        }
    )
    tbl.show_table(display, height=430)
    download = test.per_class.copy()
    download["class"] = download["class"].str.replace("_", " ")
    st.download_button(
        "Download per-class metrics as CSV",
        data=download.to_csv(index=False).encode("utf-8"),
        file_name="food101_" + test.spec.key + "_test_per_class.csv",
        mime="text/csv",
        key="te_download_" + test.spec.key,
    )
    columns = st.columns(2, gap="large")
    with columns[0]:
        st.markdown("**Highest per-class F1**")
        st.plotly_chart(charts.class_rank_chart(test.per_class, best=True), config=PLOTLY_CONFIG)
    with columns[1]:
        st.markdown("**Lowest per-class F1**")
        st.plotly_chart(charts.class_rank_chart(test.per_class, best=False), config=PLOTLY_CONFIG)


def _confidence_expander(key: str) -> None:
    with st.expander("Descriptive analysis · confidence (optional)", expanded=False):
        st.caption(
            "Descriptive analysis of the stored predictions from the already-consumed test set. "
            "No model is loaded, no image is decoded and no new inference is run."
        )
        frame = predictions(key)
        st.plotly_chart(charts.confidence_histogram(frame), config=PLOTLY_CONFIG)
        deciles = _decile_table(frame)
        st.plotly_chart(charts.decile_accuracy(deciles.dropna(subset=["accuracy"])), config=PLOTLY_CONFIG)
        table = pd.DataFrame(
            {
                "Confidence bin": [f"{int(row.low * 100)}–{int(row.high * 100)}%" for row in deciles.itertuples()],
                "Images": deciles["count"],
                "Mean confidence (%)": (deciles["mean_confidence"] * 100).round(2),
                "Accuracy (%)": (deciles["accuracy"] * 100).round(2),
            }
        )
        tbl.show_table(table, hide_index=True)
        correct = frame.loc[frame["correct"] == 1, "top1_prob"]
        incorrect = frame.loc[frame["correct"] == 0, "top1_prob"]
        layout.metric_row(
            [
                ("Mean confidence · correct", tbl.pct_text(correct.mean()), "Stored top-1 probability."),
                ("Mean confidence · incorrect", tbl.pct_text(incorrect.mean()), "Stored top-1 probability."),
                ("Correct images", f"{len(correct):,}", "Matches the stored top-1 count."),
                ("Incorrect images", f"{len(incorrect):,}", "Remainder of the test split."),
            ]
        )
        st.caption(
            "Only the top-1 probability and top-5 class names are stored. Full 101-way probability "
            "vectors were not saved, so ROC, precision-recall and calibration curves cannot be produced."
        )


def _notes_expander() -> None:
    with st.expander("Methodological notes", expanded=False):
        st.markdown(
            "- No validation predictions or validation confusion matrix were saved during training, "
            "so per-class validation analysis is not possible without re-running validation, which is "
            "out of scope.\n"
            "- No full test probability matrix exists; only the top-1 probability and top-5 class names "
            "were stored.\n"
            "- Official test metrics come from the single authorised evaluation already completed under "
            "`outputs/eval/test/`. They are read here, never recomputed.\n"
            "- Validation and test partitions contain different images (7,575 vs 25,250). A difference "
            "between them describes this single evaluation; it is not a generalisation claim."
        )
        st.caption("See docs/FINAL_EVALUATION_REPORT.md for the full evaluation narrative.")


def render() -> None:
    data = dashboard_data()
    layout.page_header(
        "Test evaluation",
        "One authorised test pass, six experiments",
        "All six models on the held-out test split (25,250 images), read from the stored evaluation "
        "artefacts. The test split is never re-evaluated and no image is decoded.",
    )

    layout.section(
        "A · Summary and ranking",
        "Ranked by Test Top-1. Values are from eval_test.json (the single authorised pass).",
    )
    summary = _summary_frame(data)
    tbl.show_table(
        summary,
        column_config={
            "Test Top-1 (%)": st.column_config.NumberColumn(format="%.2f%%"),
            "Test Top-5 (%)": st.column_config.NumberColumn(format="%.2f%%"),
            "Test Macro-F1 (%)": st.column_config.NumberColumn(format="%.2f%%"),
        },
    )
    st.caption(
        f"Best model: {data.selected_key} (lowest recorded validation loss and lowest test loss). "
        "The star marks the best model in the table above."
    )

    metric_choice = st.selectbox(
        "Ranking metric",
        options=["Test Top-1", "Test Top-5", "Test Macro-F1", "Test loss"],
        index=0,
        key="te_ranking_metric",
    )
    metric_map = {
        "Test Top-1": "top1",
        "Test Top-5": "top5",
        "Test Macro-F1": "macro_f1",
        "Test loss": "loss",
    }
    chosen = metric_map[metric_choice]
    values = {key: getattr(test, chosen) for key, test in data.tests.items()}
    percent = chosen != "loss"
    # 95% binomial CI half-width (Wald) for Top-1, shown as error bars.
    import math

    ci_half = None
    if chosen == "top1":
        ci_half = {
            key: 1.96 * math.sqrt(test.top1 * (1 - test.top1) / test.n) * (100 if percent else 1)
            for key, test in data.tests.items()
        }
    st.plotly_chart(
        charts.bar_metric(
            data.runs,
            values,
            metric_choice,
            percent=percent,
            selected=data.selected_key,
            error_x=ci_half,
        ),
        config=PLOTLY_CONFIG,
    )
    if ci_half is not None:
        st.caption(
            "Error bars show the approximate 95% binomial confidence-interval half-width "
            "(±0.53 to ±0.61 pp). Overlapping intervals do not prove equality; no paired "
            "significance test or multi-seed experiment was performed."
        )

    layout.dashed_rule()

    layout.section(
        "B · Selected experiment in depth",
        "Confusion matrix, per-class metrics and confidence for one experiment at a time.",
    )
    key = st.selectbox(
        "Experiment",
        options=list(data.tests),
        index=list(data.tests).index(data.selected_key),
        format_func=lambda item: EXPERIMENT_BY_KEY[item].title,
        key="te_experiment",
    )
    test = data.tests[key]
    _kpis(test)

    tabs = st.tabs(["Confusion matrix", "Per-class metrics"])
    with tabs[0]:
        _confusion_tab(test)
    with tabs[1]:
        _per_class_tab(test)

    _confidence_expander(key)
    _notes_expander()
