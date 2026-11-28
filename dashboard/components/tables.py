"""Table formatting helpers shared by the pages."""

from __future__ import annotations

import math

import pandas as pd
import streamlit as st

from ..config import NOT_RECORDED

DASH = "—"


def is_missing(value) -> bool:
    if value is None:
        return True
    try:
        return bool(pd.isna(value)) or (isinstance(value, float) and math.isnan(value))
    except (TypeError, ValueError):
        return False


def pct_text(value, digits: int = 2) -> str:
    if is_missing(value):
        return DASH
    return f"{float(value) * 100:.{digits}f}%"


def number_text(value, digits: int = 4) -> str:
    if is_missing(value):
        return DASH
    return f"{float(value):.{digits}f}"


def int_text(value) -> str:
    if is_missing(value):
        return DASH
    return f"{int(value):,}"


def seconds_text(value, digits: int = 1) -> str:
    if is_missing(value):
        return DASH
    return f"{float(value):,.{digits}f} s"


def duration_text(value) -> str:
    if is_missing(value):
        return DASH
    total = int(round(float(value)))
    hours, remainder = divmod(total, 3600)
    minutes, seconds = divmod(remainder, 60)
    if hours:
        return f"{hours} h {minutes:02d} m {seconds:02d} s"
    if minutes:
        return f"{minutes} m {seconds:02d} s"
    return f"{seconds} s"


def gib_text(value, digits: int = 2) -> str:
    if is_missing(value):
        return NOT_RECORDED
    return f"{float(value):.{digits}f} GiB"


def mib_text(value, digits: int = 0) -> str:
    if is_missing(value):
        return DASH
    return f"{float(value):,.{digits}f} MiB"


def throughput_text(value) -> str:
    if is_missing(value):
        return DASH
    return f"{float(value):,.1f} img/s"


def show_table(
    frame: pd.DataFrame,
    column_config: dict | None = None,
    height: int | None = None,
    hide_index: bool = True,
) -> None:
    options: dict = {
        "width": "stretch",
        "hide_index": hide_index,
        "column_config": column_config or {},
    }
    if height is not None:
        options["height"] = height
    st.dataframe(frame, **options)
