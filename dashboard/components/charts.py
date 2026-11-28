"""Pure Plotly figure builders.

Every function returns a ``go.Figure`` and performs no I/O. Colours identify an
experiment consistently across pages; the selected best-validation model is
drawn with a heavier line and a star at its selected checkpoint.
"""

from __future__ import annotations

import numpy as np
import pandas as pd
import plotly.graph_objects as go

from ..config import (
    BORDER,
    COLOUR_BAD,
    COLOUR_GOOD,
    COLOUR_NEUTRAL,
    FONT_STACK,
    GRID,
    TEXT_MUTED,
)
from ..data.models import RunData, WallClock


def _format_value(value: float, percent: bool) -> str:
    return f"{value * 100:.2f}%" if percent else f"{value:.4f}"


def _base(
    fig: go.Figure,
    *,
    height: int = 400,
    x_title: str | None = None,
    y_title: str | None = None,
    legend: bool = True,
    hovermode: str = "closest",
    percent_axis: bool = False,
) -> go.Figure:
    fig.update_layout(
        template="plotly_white",
        height=height,
        margin=dict(l=8, r=12, t=34, b=8),
        font=dict(family=FONT_STACK, size=12, color="#111827"),
        paper_bgcolor="rgba(0,0,0,0)",
        plot_bgcolor="rgba(0,0,0,0)",
        hovermode=hovermode,
        hoverlabel=dict(font=dict(family=FONT_STACK, size=12), bgcolor="#FFFFFF", bordercolor=BORDER),
        legend=(
            dict(
                orientation="h",
                yanchor="bottom",
                y=1.02,
                x=0,
                font=dict(size=11),
                title_text="",
            )
            if legend
            else dict()
        ),
        xaxis=dict(
            title=x_title,
            gridcolor=GRID,
            zeroline=False,
            linecolor=BORDER,
            showline=True,
        ),
        yaxis=dict(
            title=y_title,
            gridcolor=GRID,
            zeroline=False,
            linecolor=BORDER,
            showline=False,
            tickformat=".0%" if percent_axis else None,
        ),
    )
    return fig


def _truncate(name: str, limit: int = 22) -> str:
    return name if len(name) <= limit else name[: limit - 1] + "…"


# --------------------------------------------------------------------------- #
# Training curves
# --------------------------------------------------------------------------- #


def training_metric(
    runs: dict[str, RunData],
    train_col: str,
    val_col: str,
    y_title: str,
    *,
    percent: bool = False,
    show_best: bool = True,
    shade_best: bool = False,
    height: int = 430,
) -> go.Figure:
    fig = go.Figure()
    selected = min(runs, key=lambda key: float(runs[key].summary["best_val_loss"])) if runs else None
    y_format = ".2%" if percent else ".4f"

    for run in runs.values():
        frame = run.metrics
        colour = run.spec.colour

        fig.add_trace(
            go.Scatter(
                x=frame["epoch"],
                y=frame[train_col],
                name=f"{run.spec.label} · train",
                legendgroup=run.spec.label,
                showlegend=False,
                mode="lines",
                line=dict(color=colour, width=1.2, dash="dot"),
                opacity=0.55,
                hovertemplate=f"{run.spec.label} train<br>epoch %{{x}}<br>%{{y:{y_format}}}<extra></extra>",
            )
        )

        emphasis = run.spec.key == selected
        fig.add_trace(
            go.Scatter(
                x=frame["epoch"],
                y=frame[val_col],
                name=run.spec.label,
                legendgroup=run.spec.label,
                mode="lines",
                line=dict(color=colour, width=3.2 if emphasis else 2.0),
                hovertemplate=f"{run.spec.label} validation<br>epoch %{{x}}<br>%{{y:{y_format}}}<extra></extra>",
            )
        )

        if show_best:
            best_epoch = run.best_epoch
            best_value = float(run.row_at(best_epoch)[val_col])
            fig.add_trace(
                go.Scatter(
                    x=[best_epoch],
                    y=[best_value],
                    name=f"{run.spec.label} best",
                    legendgroup=run.spec.label,
                    showlegend=False,
                    mode="markers",
                    marker=dict(
                        symbol="star",
                        size=12,
                        color=colour,
                        line=dict(color="#FFFFFF", width=1),
                    ),
                    hovertemplate=(
                        f"{run.spec.label} selected checkpoint<br>epoch {best_epoch}<br>"
                        f"%{{y:{y_format}}}<extra></extra>"
                    ),
                )
            )
            final_epoch = int(frame.iloc[-1]["epoch"])
            final_value = float(frame.iloc[-1][val_col])
            fig.add_trace(
                go.Scatter(
                    x=[final_epoch],
                    y=[final_value],
                    name=f"{run.spec.label} final",
                    legendgroup=run.spec.label,
                    showlegend=False,
                    mode="markers",
                    marker=dict(symbol="circle-open", size=9, color=colour, line=dict(width=2)),
                    hovertemplate=(
                        f"{run.spec.label} final epoch<br>epoch {final_epoch}<br>"
                        f"%{{y:{y_format}}}<extra></extra>"
                    ),
                )
            )

    if len(runs) == 1 and show_best:
        run = next(iter(runs.values()))
        best_epoch = run.best_epoch
        if shade_best and run.epochs > best_epoch:
            fig.add_vrect(
                x0=best_epoch,
                x1=run.epochs,
                fillcolor=run.spec.colour,
                opacity=0.06,
                line_width=0,
                annotation_text="after selected checkpoint",
                annotation_position="top left",
                annotation_font_size=10,
                annotation_font_color=TEXT_MUTED,
            )
        fig.add_vline(
            x=best_epoch,
            line_width=1,
            line_dash="dash",
            line_color=run.spec.colour,
            opacity=0.45,
        )
        fig.add_annotation(
            x=best_epoch,
            y=float(run.row_at(best_epoch)[val_col]),
            text=f"selected checkpoint · epoch {best_epoch}",
            showarrow=True,
            arrowhead=2,
            arrowwidth=1,
            ax=44,
            ay=-34,
            font=dict(size=10, color=TEXT_MUTED),
            bgcolor="rgba(255,255,255,0.85)",
            bordercolor=BORDER,
            borderwidth=1,
        )

    return _base(
        fig,
        height=height,
        x_title="Epoch",
        y_title=y_title,
        percent_axis=percent,
    )


def learning_rate(runs: dict[str, RunData], height: int = 350) -> go.Figure:
    fig = go.Figure()
    for run in runs.values():
        frame = run.metrics
        colour = run.spec.colour
        fig.add_trace(
            go.Scatter(
                x=frame["epoch"],
                y=frame["lr_head"],
                name=f"{run.spec.label} · head",
                legendgroup=run.spec.label,
                mode="lines+markers",
                marker=dict(size=4),
                line=dict(color=colour, width=2),
                hovertemplate=f"{run.spec.label} head LR<br>epoch %{{x}}<br>%{{y:.2e}}<extra></extra>",
            )
        )
        if run.has_lr_backbone:
            fig.add_trace(
                go.Scatter(
                    x=frame["epoch"],
                    y=frame["lr_backbone"],
                    name=f"{run.spec.label} · backbone",
                    legendgroup=run.spec.label,
                    showlegend=False,
                    mode="lines+markers",
                    marker=dict(size=3),
                    line=dict(color=colour, width=1.4, dash="dash"),
                    opacity=0.75,
                    hovertemplate=(
                        f"{run.spec.label} backbone LR<br>epoch %{{x}}<br>%{{y:.2e}}<extra></extra>"
                    ),
                )
            )
    fig.update_yaxes(type="log", title="Learning rate (log scale)")
    return _base(fig, height=height, x_title="Epoch", y_title="Learning rate (log scale)")


# --------------------------------------------------------------------------- #
# Comparison bars
# --------------------------------------------------------------------------- #


def bar_metric(
    runs: dict[str, RunData],
    values: dict[str, float],
    value_label: str,
    *,
    percent: bool = True,
    height: int = 330,
    selected: str | None = None,
    error_x: dict[str, float] | None = None,
) -> go.Figure:
    keys = sorted(values, key=lambda key: values[key])
    labels = [runs[key].spec.label for key in keys]
    numbers = [values[key] for key in keys]
    colours = [runs[key].spec.colour for key in keys]
    opacities = [1.0 if (selected is None or key == selected) else 0.72 for key in keys]
    text = [_format_value(value, percent) for value in numbers]

    fig = go.Figure(
        go.Bar(
            x=numbers,
            y=labels,
            orientation="h",
            marker=dict(color=colours, opacity=opacities, line=dict(width=0)),
            text=text,
            textposition="outside",
            cliponaxis=False,
            error_x=dict(
                type="data",
                array=[(error_x or {}).get(key, 0.0) for key in keys],
                color="#6B7280",
                thickness=1.2,
                width=3,
            )
            if error_x
            else None,
            hovertemplate=f"%{{y}}<br>{value_label}: %{{x}}<extra></extra>",
        )
    )
    upper = max(numbers) * 1.18 if numbers else 1.0
    fig.update_xaxes(range=[0, upper], tickformat=".0%" if percent else ".3f")
    return _base(fig, height=height, x_title=value_label, legend=False, hovermode="closest")


def delta_bars(
    runs: dict[str, RunData],
    values: dict[str, float],
    value_label: str,
    *,
    height: int = 280,
) -> go.Figure:
    keys = sorted(values)
    labels = [runs[key].spec.label for key in keys]
    numbers = [values[key] * 100 for key in keys]
    colours = [COLOUR_GOOD if value >= 0 else COLOUR_BAD for value in numbers]
    fig = go.Figure(
        go.Bar(
            x=labels,
            y=numbers,
            marker=dict(color=colours, opacity=0.85),
            text=[f"{value:+.2f} pp" for value in numbers],
            textposition="outside",
            cliponaxis=False,
            hovertemplate=f"%{{x}}<br>{value_label}: %{{y:+.2f}} pp<extra></extra>",
        )
    )
    fig.add_hline(y=0, line_width=1, line_color=BORDER)
    return _base(fig, height=height, y_title=f"{value_label} (percentage points)", legend=False)


# --------------------------------------------------------------------------- #
# Evaluation
# --------------------------------------------------------------------------- #


def confusion_heatmap(
    cm: np.ndarray,
    classes: tuple[str, ...],
    *,
    normalise: bool = True,
    height: int = 760,
) -> go.Figure:
    cm = np.asarray(cm, dtype=np.float64)
    row_sums = cm.sum(axis=1, keepdims=True)
    share = np.divide(cm, row_sums, out=np.zeros_like(cm), where=row_sums > 0) * 100.0
    z = share if normalise else cm
    counts = cm

    step = max(1, len(classes) // 20)
    tickvals = list(range(0, len(classes), step))
    ticktext = [_truncate(classes[index].replace("_", " "), 18) for index in tickvals]

    heatmap = go.Heatmap(
        z=z,
        x=list(classes),
        y=list(classes),
        customdata=np.dstack([counts, share]),
        colorscale=[
            [0.0, "#F8FAFC"],
            [0.05, "#DBEAFE"],
            [0.25, "#93C5FD"],
            [0.55, "#3B82F6"],
            [1.0, "#1E3A8A"],
        ],
        colorbar=dict(
            title="Row share (%)" if normalise else "Images",
            thickness=14,
            len=0.7,
            tickfont=dict(size=10),
        ),
        hovertemplate=(
            "True: %{y}<br>Predicted: %{x}<br>"
            "Count: %{customdata[0]:,.0f}<br>Row share: %{customdata[1]:.1f}%<extra></extra>"
        ),
        xgap=0,
        ygap=0,
    )
    fig = go.Figure(heatmap)
    fig.update_xaxes(
        title="Predicted class",
        tickvals=tickvals,
        ticktext=ticktext,
        tickangle=55,
        tickfont=dict(size=9),
        showgrid=False,
    )
    fig.update_yaxes(
        title="True class",
        tickvals=tickvals,
        ticktext=ticktext,
        autorange="reversed",
        tickfont=dict(size=9),
        showgrid=False,
    )
    return _base(fig, height=height, legend=False, hovermode="closest")


def class_rank_chart(
    frame: pd.DataFrame,
    *,
    best: bool = True,
    n: int = 10,
    height: int = 360,
) -> go.Figure:
    ordered = frame.sort_values("f1", ascending=best).head(n).iloc[::-1]
    labels = [name.replace("_", " ") for name in ordered["class"]]
    values = ordered["f1"].to_numpy(dtype=float) * 100
    colour = COLOUR_GOOD if best else COLOUR_BAD
    fig = go.Figure(
        go.Bar(
            x=values,
            y=labels,
            orientation="h",
            marker=dict(color=colour, opacity=0.85),
            text=[f"{value:.1f}%" for value in values],
            textposition="outside",
            cliponaxis=False,
            hovertemplate="%{y}<br>F1: %{x:.2f}%<extra></extra>",
        )
    )
    fig.update_xaxes(range=[0, 105])
    return _base(fig, height=height, x_title="F1 score (%)", legend=False)


def confidence_histogram(frame: pd.DataFrame, bins: int = 20, height: int = 360) -> go.Figure:
    edges = np.linspace(0.0, 1.0, bins + 1)
    correct = frame.loc[frame["correct"] == 1, "top1_prob"].to_numpy(dtype=float)
    incorrect = frame.loc[frame["correct"] == 0, "top1_prob"].to_numpy(dtype=float)
    centres = (edges[:-1] + edges[1:]) / 2

    fig = go.Figure()
    for values, name, colour in (
        (correct, "Correct", COLOUR_GOOD),
        (incorrect, "Incorrect", COLOUR_BAD),
    ):
        counts, _ = np.histogram(values, bins=edges)
        fig.add_trace(
            go.Bar(
                x=centres * 100,
                y=counts,
                name=name,
                marker=dict(color=colour, opacity=0.62),
                width=(100.0 / bins) * 0.92,
                hovertemplate=f"{name}<br>confidence %{{x:.1f}}%<br>%{{y:,}} images<extra></extra>",
            )
        )
    fig.update_layout(barmode="overlay")
    return _base(
        fig,
        height=height,
        x_title="Top-1 confidence (%)",
        y_title="Images",
        hovermode="closest",
    )


def decile_accuracy(frame: pd.DataFrame, height: int = 340) -> go.Figure:
    labels = [f"{int(row.low * 100)}–{int(row.high * 100)}%" for row in frame.itertuples()]
    values = frame["accuracy"].to_numpy(dtype=float) * 100
    counts = frame["count"].to_numpy(dtype=int)
    fig = go.Figure(
        go.Bar(
            x=labels,
            y=values,
            marker=dict(color="#2563EB", opacity=0.85),
            customdata=counts,
            text=[f"{value:.1f}%" for value in values],
            textposition="outside",
            cliponaxis=False,
            hovertemplate="Confidence %{x}<br>Accuracy %{y:.2f}%<br>%{customdata:,} images<extra></extra>",
        )
    )
    fig.update_yaxes(range=[0, 105])
    return _base(fig, height=height, x_title="Top-1 confidence bin", y_title="Accuracy (%)", legend=False)


# --------------------------------------------------------------------------- #
# Performance / resources
# --------------------------------------------------------------------------- #


def epoch_duration(runs: dict[str, RunData], *, log_scale: bool = False, height: int = 420) -> go.Figure:
    fig = go.Figure()
    for run in runs.values():
        frame = run.metrics
        fig.add_trace(
            go.Scatter(
                x=frame["epoch"],
                y=frame["epoch_secs"],
                name=run.spec.label,
                mode="lines+markers",
                marker=dict(size=4),
                line=dict(color=run.spec.colour, width=2),
                hovertemplate=(
                    f"{run.spec.label}<br>epoch %{{x}}<br>%{{y:,.1f}} s<extra></extra>"
                ),
            )
        )
        median = run.median_epoch_seconds
        if median > 0 and run.max_epoch_seconds > 3 * median:
            ratio = run.max_epoch_seconds / median
            fig.add_annotation(
                x=run.max_epoch_number,
                y=run.max_epoch_seconds,
                text=(
                    f"{run.spec.label} epoch {run.max_epoch_number} stall<br>"
                    f"{run.max_epoch_seconds:,.1f} s ≈ {ratio:,.0f}× median"
                ),
                showarrow=True,
                arrowhead=2,
                arrowwidth=1.2,
                ax=55,
                ay=-55,
                font=dict(size=10, color="#B45309"),
                bgcolor="rgba(255,251,235,0.92)",
                bordercolor="#FDE68A",
                borderwidth=1,
            )
    if log_scale:
        fig.update_yaxes(type="log")
    return _base(
        fig,
        height=height,
        x_title="Epoch",
        y_title="Epoch duration (s, log scale)" if log_scale else "Epoch duration (s)",
    )


def resource_series(
    runs: dict[str, RunData],
    column: str,
    y_title: str,
    *,
    height: int = 340,
    per_mille: bool = False,
) -> tuple[go.Figure, list[str]]:
    fig = go.Figure()
    skipped: list[str] = []
    for run in runs.values():
        frame = run.metrics
        if column not in frame.columns or not frame[column].notna().any():
            skipped.append(run.spec.label)
            continue
        fig.add_trace(
            go.Scatter(
                x=frame["epoch"],
                y=frame[column],
                name=run.spec.label,
                mode="lines+markers",
                marker=dict(size=4),
                line=dict(color=run.spec.colour, width=2),
                connectgaps=False,
                hovertemplate=f"{run.spec.label}<br>epoch %{{x}}<br>%{{y:,.2f}}<extra></extra>",
            )
        )
    if per_mille:
        fig.update_yaxes(rangemode="tozero")
    return _base(fig, height=height, x_title="Epoch", y_title=y_title), skipped


def monitor_line(
    frame: pd.DataFrame,
    column: str,
    y_title: str,
    colour: str,
    *,
    height: int = 300,
) -> go.Figure:
    minutes = frame["elapsed_s"] / 60.0
    fig = go.Figure(
        go.Scatter(
            x=minutes,
            y=frame[column],
            mode="lines",
            line=dict(color=colour, width=1.4),
            name=column,
            hovertemplate="%{x:,.1f} min<br>%{y:,.1f}<extra></extra>",
        )
    )
    return _base(fig, height=height, x_title="Elapsed time (minutes)", y_title=y_title, legend=False)


def timeline(clocks: dict[str, WallClock], runs: dict[str, RunData], height: int = 240) -> go.Figure:
    fig = go.Figure()
    ordered = [key for key in runs if key in clocks]
    for key in ordered:
        clock = clocks[key]
        run = runs[key]
        fig.add_trace(
            go.Scatter(
                x=[clock.start, clock.end],
                y=[run.spec.label, run.spec.label],
                mode="lines",
                line=dict(color=run.spec.colour, width=14),
                name=run.spec.label,
                hovertemplate=(
                    f"{run.spec.label}<br>start %{{x|%Y-%m-%d %H:%M:%S}}<br>"
                    f"end %{{x|%Y-%m-%d %H:%M:%S}}<extra></extra>"
                ),
            )
        )
        fig.add_annotation(
            x=clock.start,
            y=run.spec.label,
            text=f"{clock.seconds / 3600:.2f} h",
            showarrow=False,
            xanchor="right",
            xshift=-6,
            font=dict(size=10, color=TEXT_MUTED),
        )
    return _base(fig, height=height, x_title="Recorded wall clock", legend=False)


def split_composition(counts: dict[str, int], height: int = 160) -> go.Figure:
    labels = ["Train (derived split)", "Validation", "Test (held out)"]
    keys = ["train", "val", "test"]
    values = [counts[key] for key in keys]
    colours = ["#93C5FD", "#60A5FA", "#1D4ED8"]
    fig = go.Figure()
    for key, label, value, colour in zip(keys, labels, values, colours):
        fig.add_trace(
            go.Bar(
                x=[value],
                y=["All images"],
                orientation="h",
                name=label,
                marker=dict(color=colour),
                text=[f"{value:,}"],
                textposition="inside",
                insidetextanchor="middle",
                hovertemplate=f"{label}<br>%{{x:,}} images<extra></extra>",
            )
        )
    fig.update_layout(barmode="stack", showlegend=True)
    return _base(fig, height=height, x_title="Images", legend=True, hovermode="closest")


def resolution_histogram(values: np.ndarray, height: int = 320) -> go.Figure:
    fig = go.Figure(
        go.Histogram(
            x=values,
            nbinsx=60,
            marker=dict(color="#2563EB", opacity=0.8),
            hovertemplate="Short side %{x} px<br>%{y:,} images<extra></extra>",
        )
    )
    return _base(
        fig,
        height=height,
        x_title="Image short side (px)",
        y_title="Images",
        legend=False,
    )
