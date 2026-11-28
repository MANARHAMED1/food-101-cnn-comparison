"""Page 3 - Model Comparison (detailed, evidence-based)."""

from __future__ import annotations

import math

import pandas as pd
import streamlit as st

from ..components import charts, layout
from ..components import tables as tbl
from ..config import PLOTLY_CONFIG
from ..data.cache import dashboard_data


def _strategy(run) -> str:
    if run.spec.mode == "scratch":
        return "From scratch"
    if run.spec.mode == "frozen":
        return "Frozen backbone"
    return "Fine-tuned " + run.spec.level


def _design_frame(data) -> pd.DataFrame:
    rows = []
    for run in data.runs.values():
        params = run.model_info["params"]
        mode = run.spec.mode
        if mode == "scratch":
            backbone_lr = "n/a (single group)"
        elif mode == "frozen":
            backbone_lr = "frozen (not trained)"
        else:
            backbone_lr = f"{run.config['optim']['backbone_lr']:.0e}"
        rows.append(
            {
                "Experiment": run.spec.key,
                "Architecture": run.spec.architecture,
                "Initialisation": "ImageNet-1k" if run.spec.initialization == "imagenet_v1" else "Random",
                "Strategy": _strategy(run),
                "Total params": f"{params['total']:,}",
                "Trainable params": f"{params['trainable']:,}",
                "Frozen params": f"{params['frozen']:,}",
                "Dropout": run.config["model"].get("dropout"),
                "Head / main LR": f"{run.config['optim']['head_lr']:.0e}",
                "Backbone LR": backbone_lr,
                "Epoch budget": int(run.config["train"]["max_epochs"]),
                "Epochs run": run.epochs,
                "Best epoch": run.best_epoch,
                "Early stop": "Yes" if run.stopped_early else "No",
                "Patience": run.patience if run.patience is not None else "n/a",
            }
        )
    return pd.DataFrame(rows)


def _test_frame(data) -> pd.DataFrame:
    ranked = sorted(data.tests.values(), key=lambda test: test.top1, reverse=True)
    rows = []
    for rank, test in enumerate(ranked, start=1):
        run = data.runs[test.spec.key]
        rows.append(
            {
                "Rank": rank,
                "Experiment": test.spec.key,
                "Architecture": run.spec.architecture,
                "Strategy": _strategy(run),
                "Checkpoint epoch": test.epoch,
                "Test loss": round(test.loss, 4),
                "Test Top-1 (%)": round(test.top1 * 100, 2),
                "Test Top-5 (%)": round(test.top5 * 100, 2),
                "Test Macro-F1 (%)": round(test.macro_f1 * 100, 2),
            }
        )
    return pd.DataFrame(rows)


def _strategy_chart(data) -> None:
    values = {key: data.tests[key].top1 for key in data.tests}
    strategy_colour = {"From scratch": "#6366F1", "Frozen backbone": "#059669", "Fine-tuned L3": "#D97706"}
    colours = [strategy_colour.get(_strategy(data.runs[key]), data.runs[key].spec.colour) for key in values]
    import plotly.graph_objects as go

    keys = sorted(values, key=lambda k: values[k])
    fig = go.Figure(
        go.Bar(
            x=[values[k] * 100 for k in keys],
            y=[data.runs[k].spec.label for k in keys],
            orientation="h",
            marker=dict(color=[colours[list(values).index(k)] for k in keys]),
            text=[f"{values[k] * 100:.2f}%" for k in keys],
            textposition="outside",
            cliponaxis=False,
            hovertemplate="%{y}<br>Test Top-1: %{x:.2f}%<extra></extra>",
        )
    )
    max_value = max(values[k] * 100 for k in keys) if keys else 1.0
    fig.update_xaxes(range=[0, max(80.0, max_value * 1.15)])
    for name, colour in strategy_colour.items():
        fig.add_trace(go.Scatter(x=[None], y=[None], mode="markers", marker=dict(color=colour, size=10), name=name))
    fig.update_layout(barmode="overlay")
    from ..components import charts as _charts

    fig = _charts._base(fig, height=360, x_title="Test Top-1 (%)", legend=True)
    st.plotly_chart(fig, config=PLOTLY_CONFIG)


def _within_architecture_table(data) -> pd.DataFrame:
    groups = {
        "MobileNetV2": ["E2", "E3", "E4_L3"],
        "EfficientNetB0": ["E5", "E6_L3"],
    }
    rows = []
    for group, keys in groups.items():
        previous = None
        for key in keys:
            test = data.tests[key]
            run = data.runs[key]
            delta = None if previous is None else (test.top1 - previous) * 100
            rows.append(
                {
                    "Architecture": group,
                    "Experiment": key,
                    "Strategy": _strategy(run),
                    "Test Top-1 (%)": round(test.top1 * 100, 2),
                    "Delta vs previous (pp)": ("—" if delta is None else f"{delta:+.2f}"),
                }
            )
            previous = test.top1
    return pd.DataFrame(rows)


def _strengths_limitations(data) -> pd.DataFrame:
    tests = data.tests
    t1 = {k: v.top1 * 100 for k, v in tests.items()}
    train_secs = {k: data.runs[k].training_seconds for k in data.runs}
    params = {k: data.runs[k].model_info["params"] for k in data.runs}
    rows = [
        {
            "Experiment": "E1",
            "Strengths": (
                "Compact custom CNN (" + f"{params['E1']['total'] / 1e6:.2f} M"
                + " parameters) with no pretrained weights; competitive test Top-1 "
                + f"{t1['E1']:.2f}% and Top-5 {tests['E1'].top5 * 100:.2f}%."
            ),
            "Limitations": (
                "No ImageNet prior; " + f"{train_secs['E1']:,.0f} s"
                + " measured training time (not the longest; E3 took "
                + f"{train_secs['E3']:,.0f} s); all "
                + f"{params['E1']['total'] / 1e6:.2f} M parameters trainable."
            ),
        },
        {
            "Experiment": "E2",
            "Strengths": (
                "MobileNetV2 trained from scratch reaches " + f"{t1['E2']:.2f}% Top-1, "
                "marginally above E1, using a mobile architecture."
            ),
            "Limitations": (
                "No transfer benefit from pretraining; stopped early at epoch "
                + f"{data.runs['E2'].epochs} of {data.runs['E2'].config['train']['max_epochs']} "
                + "after 8 epochs without improvement; all "
                + f"{params['E2']['total'] / 1e6:.2f} M parameters trainable."
            ),
        },
        {
            "Experiment": "E3",
            "Strengths": (
                "Cheapest to train by trainable parameters: only "
                + f"{params['E3']['trainable']:,} trainable (head only) over "
                + f"{params['E3']['total'] / 1e6:.2f} M total; frozen backbone keeps "
                + f"{params['E3']['frozen'] / 1e6:.2f} M parameters fixed."
            ),
            "Limitations": (
                f"Lowest test Top-1 ({t1['E3']:.2f}%) and highest test loss "
                f"({tests['E3'].loss:.4f}) of the six; frozen ImageNet features at 128 px "
                "underperformed the from-scratch E2 in this protocol. Longest measured "
                "training time (" + f"{train_secs['E3']:,.0f} s" + "), dominated by the "
                "epoch-23 stall. Lowest Top-5 of the six (" + f"{tests['E3'].top5 * 100:.2f}%" + ")."
            ),
        },
        {
            "Experiment": "E4_L3",
            "Strengths": (
                "Full fine-tuning lifts MobileNetV2 to " + f"{t1['E4_L3']:.2f}% Top-1 "
                f"(+{(t1['E4_L3'] - t1['E3']):.2f} pp over frozen E3) at "
                "moderate training cost (" + f"{train_secs['E4_L3']:,.0f} s measured)."
            ),
            "Limitations": (
                "Still below the EfficientNetB0 fine-tuned run; stopped early at epoch "
                + f"{data.runs['E4_L3'].best_epoch} of {data.runs['E4_L3'].epochs} "
                "after 8 epochs without improvement."
            ),
        },
        {
            "Experiment": "E5",
            "Strengths": (
                "Largest backbone (" + f"{params['E5']['total'] / 1e6:.2f} M"
                + " parameters) with only " + f"{params['E5']['trainable']:,}"
                + " trainable; frozen result (" + f"{t1['E5']:.2f}%"
                + ") beats frozen MobileNetV2 (" + f"{t1['E3']:.2f}%)."
            ),
            "Limitations": (
                "Frozen ceiling below both fine-tuned runs; "
                + f"{train_secs['E5']:,.0f} s of training for head-only updates. Best "
                "checkpoint at the training-budget limit (epoch 30); no early stopping, "
                "so convergence is not demonstrated."
            ),
        },
        {
            "Experiment": "E6_L3",
            "Strengths": (
                "Lowest validation loss (" + f"{data.runs['E6_L3'].best_row['val_loss']:.4f}"
                + ", epoch " + str(data.runs['E6_L3'].best_epoch)
                + " of " + str(data.runs['E6_L3'].epochs) + ") and lowest test loss "
                f"({tests['E6_L3'].loss:.4f}); highest Top-1 ({t1['E6_L3']:.2f}%), "
                f"Top-5 ({tests['E6_L3'].top5 * 100:.2f}%) and Macro-F1 "
                f"({tests['E6_L3'].macro_f1 * 100:.2f}%); useful learning concentrated "
                "in 4 epochs."
            ),
            "Limitations": (
                "All " + f"{params['E6_L3']['total'] / 1e6:.2f} M parameters trainable; "
                "early-stopped after 8 epochs without improvement (epoch 4 of 12); the "
                "conclusion rests on the single authorised evaluation."
            ),
        },
    ]
    return pd.DataFrame(rows)


def render() -> None:
    data = dashboard_data()
    layout.page_header(
        "Model comparison",
        "Architectures, strategies and evidence",
        "In-depth comparison of all six experiments on the recorded protocol. Validation "
        "metrics select the checkpoint; test metrics report on the held-out split. The two "
        "are never mixed.",
    )

    layout.section(
        "A · Design and training strategy",
        "Recorded configuration of each experiment. All six share the same protocol "
        "(128 px, batch 64, AdamW, ReduceLROnPlateau on validation loss, seed 42).",
    )
    tbl.show_table(_design_frame(data), height=270)
    st.caption(
        "Learning rates shown are those actually applied by the optimizer (single group at "
        "1e-3 for scratch; head 1e-3 for frozen and fine-tune; backbone 1e-4 only for "
        "fine-tune L3). Frozen backbones are not trained. Confirmed by metrics.csv: "
        "lr_backbone is populated only for E4_L3 and E6_L3."
    )

    layout.dashed_rule()

    layout.section(
        "B · Official test metrics",
        "From the single authorised evaluation pass. See Test Evaluation for the ranking.",
    )
    tbl.show_table(_test_frame(data))
    st.caption(
        "Ranking by Test Top-1. The same order holds for Macro-F1 "
        "(E6_L3, E4_L3, E2, E1, E5, E3)."
    )

    layout.dashed_rule()

    layout.section(
        "C · Strategy comparison: scratch vs frozen vs fine-tuned",
        "Within-architecture progression on the test split. Deltas are percentage points "
        "of Test Top-1 between consecutive strategies.",
    )
    tbl.show_table(_within_architecture_table(data))
    _strategy_chart(data)
    st.markdown(
        "In this protocol the frozen MobileNetV2 run (E3) scored below the from-scratch "
        "run (E2), while full fine-tuning (E4_L3) scored above both. The same pattern "
        "holds for EfficientNetB0: fine-tuning (E6_L3) outperformed the frozen run (E5). "
        "Only two architectures were run under more than one strategy, so the comparison "
        "is within-architecture, not cross-architecture. E1 and E2 differ by only 0.11 pp "
        "Top-1, within the ~1.1 pp approximate confidence-interval margin; they are not "
        "distinguishable by this interval. No paired significance test or multi-seed "
        "experiment was performed."
    )

    layout.dashed_rule()

    layout.section(
        "D · Advantages and limitations",
        "Each statement is tied to a recorded quantity (parameters, epochs, metrics, "
        "training time). Values are computed from the loaded artefacts.",
    )
    tbl.show_table(_strengths_limitations(data), height=520)

    layout.dashed_rule()

    layout.section(
        "E · Why E6_L3 is the best-performing experiment",
    )
    run = data.runs["E6_L3"]
    test = data.tests["E6_L3"]
    e4 = data.tests["E4_L3"]
    st.markdown(
        f"- **Validation selection.** E6_L3 has the lowest recorded validation loss "
        f"({float(run.best_row['val_loss']):.4f} at epoch {run.best_epoch} of {run.epochs}), "
        f"so its epoch-{run.best_epoch} checkpoint was the one evaluated.\n"
        f"- **Test loss.** Lowest of the six: {test.loss:.4f} (next best E4_L3: {e4.loss:.4f}).\n"
        f"- **Test Top-1.** Highest of the six: {test.top1 * 100:.2f}% "
        f"(+{(test.top1 - e4.top1) * 100:.2f} pp over E4_L3, "
        f"+{(test.top1 - data.tests['E2'].top1) * 100:.2f} pp over the best from-scratch run).\n"
        f"- **Test Top-5 / Macro-F1.** {test.top5 * 100:.2f}% and {test.macro_f1 * 100:.2f}%, "
        f"both the highest of the six.\n"
        f"- **Efficiency of training.** Useful learning concentrated in {run.best_epoch} epochs; "
        f"early stopping halted training after {run.epochs - run.best_epoch} further epochs "
        f"without improvement (patience {run.patience}).\n"
        f"- **Caveats.** All {data.runs['E6_L3'].model_info['params']['total'] / 1e6:.2f} M parameters are trainable; the conclusion rests on the "
        f"single authorised evaluation of the consumed test split; no claim is made about "
        f"inference speed, memory at inference, or generalisation beyond this split."
    )

    layout.dashed_rule()

    layout.section(
        "F · Validation vs test (descriptive only)",
        "Two different partitions (7,575 validation vs 25,250 test). The difference describes "
        "this single evaluation; it is not a generalisation claim.",
    )
    delta_rows = []
    for key, run in data.runs.items():
        t = data.tests[key]
        delta_rows.append(
            {
                "Experiment": run.spec.label,
                "Val Top-1 (%)" : round(float(run.best_row["val_top1"]) * 100, 2),
                "Test Top-1 (%)": round(t.top1 * 100, 2),
                "Delta (pp)": round((t.top1 - float(run.best_row["val_top1"])) * 100, 2),
            }
        )
    tbl.show_table(pd.DataFrame(delta_rows))