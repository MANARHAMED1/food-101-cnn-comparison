"""Page 5 - Training Performance and Resources."""

from __future__ import annotations

import pandas as pd
import streamlit as st

from ..components import charts, layout
from ..components import tables as tbl
from ..config import EXPERIMENT_BY_KEY, NOT_RECORDED, PLOTLY_CONFIG
from ..data.cache import dashboard_data


def _summary(data) -> pd.DataFrame:
    rows = []
    for run in data.runs.values():
        wall = run.wall_clock
        rows.append(
            {
                "Experiment": run.spec.label,
                "Epochs": run.epochs,
                "Training time (measured)": tbl.duration_text(run.training_seconds),
                "Wall clock (derived)": tbl.duration_text(wall.seconds) if wall else NOT_RECORDED,
                "Median epoch": tbl.seconds_text(run.median_epoch_seconds),
                "Max epoch": tbl.seconds_text(run.max_epoch_seconds),
                "Throughput (mean)": tbl.throughput_text(run.mean_throughput),
                "Peak GPU temp": (
                    f"{run.peak_temp_c:.0f} °C" if run.peak_temp_c is not None else NOT_RECORDED
                ),
                "Peak VRAM reserved": tbl.mib_text(run.peak_reserved_mib),
                "Peak RAM": tbl.gib_text(run.peak_ram_gib),
                "Min disk free": tbl.gib_text(run.min_disk_free_gib),
                "Early stop": "Yes" if run.stopped_early else "No",
            }
        )
    return pd.DataFrame(rows)


def _early_stopping(data) -> pd.DataFrame:
    rows = []
    for run in data.runs.values():
        thermal = run.summary.get("thermal") or {}
        rows.append(
            {
                "Experiment": run.spec.label,
                "Monitor": run.monitor_metric,
                "Patience": run.patience if run.patience is not None else NOT_RECORDED,
                "Best epoch": run.best_epoch,
                "Best val loss": round(float(run.best_row["val_loss"]), 4),
                "Final epoch": run.epochs,
                "Epochs without improvement": run.epochs_without_improvement,
                "Restore best": "Yes" if run.restore_best else "No",
                "Stopped early": "Yes" if run.stopped_early else "No",
                "Thermal threshold": (
                    f"{float(thermal.get('threshold_c')):.0f} °C"
                    if thermal.get("threshold_c") is not None
                    else NOT_RECORDED
                ),
                "Thermal max": (
                    f"{float(thermal.get('max_temperature_c')):.0f} °C"
                    if thermal.get("max_temperature_c") is not None
                    else NOT_RECORDED
                ),
            }
        )
    return pd.DataFrame(rows)


def _monitor_section(data) -> None:
    layout.section(
        "High-frequency system monitor",
        "Roughly 2 s sampling. E1 coverage is partial; its RAM and disk columns are also absent "
        "from metrics.csv.",
    )
    key = st.selectbox(
        "Experiment",
        options=list(data.runs),
        format_func=lambda item: EXPERIMENT_BY_KEY[item].title,
        key="resources_monitor_experiment",
    )
    run = data.runs[key]
    if run.monitor is None:
        st.warning(run.monitor_note)
        return

    frame = run.monitor
    st.caption(
        f"{len(frame):,} samples · {frame['timestamp'].min():%Y-%m-%d %H:%M:%S} to "
        f"{frame['timestamp'].max():%Y-%m-%d %H:%M:%S}. {run.monitor_note}"
    )
    columns = st.columns(2, gap="large")
    with columns[0]:
        st.markdown("**GPU temperature**")
        st.plotly_chart(
            charts.monitor_line(frame, "temperature_c", "Temperature (°C)", run.spec.colour),
            config=PLOTLY_CONFIG,
        )
    with columns[1]:
        st.markdown("**GPU utilisation**")
        st.plotly_chart(
            charts.monitor_line(frame, "utilization_pct", "Utilisation (%)", run.spec.colour),
            config=PLOTLY_CONFIG,
        )
    if "power_w" in frame.columns and frame["power_w"].notna().any():
        columns = st.columns(2, gap="large")
        with columns[0]:
            st.markdown("**Power draw**")
            st.plotly_chart(
                charts.monitor_line(frame, "power_w", "Power (W)", run.spec.colour),
                config=PLOTLY_CONFIG,
            )
        with columns[1]:
            st.markdown("**VRAM in use**")
            st.plotly_chart(
                charts.monitor_line(frame, "memory_used_mib", "VRAM used (MiB)", run.spec.colour),
                config=PLOTLY_CONFIG,
            )


def render() -> None:
    data = dashboard_data()
    layout.page_header(
        "Training performance and resources",
        "Measured, derived and not recorded",
        "Duration, throughput, thermal behaviour and memory use for the six runs. Values taken "
        "directly from recorded artefacts are marked measured; wall clock and aggregates are derived.",
    )
    layout.provenance_legend()

    layout.section(
        "Run summary",
        "Training time is the sum of recorded epoch durations. Wall clock is derived from the queue "
        "log (E2–E6) or from env and thermal timestamps (E1).",
    )
    tbl.show_table(_summary(data))

    clocks = {key: run.wall_clock for key, run in data.runs.items() if run.wall_clock}
    if clocks:
        layout.section(
            "Recorded wall clock",
            "Derived intervals from orchestration timestamps. Bars show elapsed time, not GPU load.",
        )
        st.plotly_chart(charts.timeline(clocks, data.runs), config=PLOTLY_CONFIG)

    layout.dashed_rule()

    layout.section(
        "Epoch duration",
        "Every epoch is plotted at full scale. Long stalls are annotated, never clipped.",
    )
    log_scale = st.toggle("Logarithmic y-axis", value=False, key="resources_log_scale")
    st.plotly_chart(charts.epoch_duration(data.runs, log_scale=log_scale), config=PLOTLY_CONFIG)
    for run in data.runs.values():
        if run.median_epoch_seconds > 0 and run.max_epoch_seconds > 3 * run.median_epoch_seconds:
            ratio = run.max_epoch_seconds / run.median_epoch_seconds
            layout.callout(
                f"**{run.spec.label} epoch {run.max_epoch_number} stall.** "
                f"{run.max_epoch_seconds:,.1f} s versus a median of "
                f"{run.median_epoch_seconds:,.1f} s (≈{ratio:,.0f}×). The value is visible at full "
                "scale in the chart above and is not removed from any aggregate without comment.",
                "warning",
            )
    st.caption(
        "Median and maximum are computed from the recorded epoch_secs column. A single stall "
        "inflates the mean, which is why the summary reports the median alongside the maximum."
    )

    layout.dashed_rule()

    _monitor_section(data)

    layout.dashed_rule()

    layout.section(
        "VRAM per epoch",
        "Peak reserved memory recorded at the end of each epoch (MiB).",
    )
    figure, skipped = charts.resource_series(
        data.runs, "peak_reserved_mib", "Peak reserved VRAM (MiB)"
    )
    st.plotly_chart(figure, config=PLOTLY_CONFIG)
    if skipped:
        st.caption("Not recorded: " + ", ".join(skipped))

    layout.section(
        "RAM per epoch",
        "System RAM in use at the end of each epoch (GiB). E1 did not record this column.",
    )
    figure, skipped = charts.resource_series(data.runs, "ram_used_gib", "RAM used (GiB)")
    st.plotly_chart(figure, config=PLOTLY_CONFIG)
    if skipped:
        layout.callout(
            "RAM was not recorded for " + ", ".join(skipped) + ". The dashboard shows "
            f"“{NOT_RECORDED}” rather than estimating a value.",
            "warning",
        )

    layout.section(
        "Disk free per epoch",
        "Free space on the output drive at the end of each epoch (GiB). E1 did not record this column.",
    )
    figure, skipped = charts.resource_series(data.runs, "disk_free_gib", "Disk free (GiB)")
    st.plotly_chart(figure, config=PLOTLY_CONFIG)
    if skipped:
        st.caption("Not recorded: " + ", ".join(skipped))

    layout.section(
        "Early stopping and thermal guard",
        "Early stopping monitors validation loss. The thermal guard stops training above its threshold.",
    )
    tbl.show_table(_early_stopping(data))

    layout.callout(
        "**E1 data gap.** E1 predates the RAM/disk instrumentation: its metrics.csv has no "
        "ram_used_gib, ram_total_gib or disk_free_gib columns, and its high-frequency monitor covers "
        "only 00:20:43–01:18:35 of the run. All such cells are labelled “Not recorded”.",
        "info",
    )
