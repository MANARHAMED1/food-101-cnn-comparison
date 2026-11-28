"""Shared layout helpers: page shell, metric cards, callouts, provenance."""

from __future__ import annotations

from datetime import datetime

import streamlit as st

from ..config import STYLE_CSS
from ..data.models import DashboardData


def inject_css() -> None:
    if STYLE_CSS.exists():
        st.markdown(f"<style>{STYLE_CSS.read_text(encoding='utf-8')}</style>", unsafe_allow_html=True)


def page_header(eyebrow: str, title: str, description: str) -> None:
    st.markdown(f'<div class="f101-eyebrow">{eyebrow}</div>', unsafe_allow_html=True)
    st.title(title)
    st.markdown(f'<p class="f101-lede">{description}</p>', unsafe_allow_html=True)


def section(title: str, description: str | None = None) -> None:
    st.subheader(title)
    if description:
        st.caption(description)


def metric_row(items: list[tuple[str, str, str | None]]) -> None:
    """Render ``(label, value, help)`` triples as bordered metric cards."""
    columns = st.columns(len(items))
    for column, (label, value, help_text) in zip(columns, items):
        with column:
            st.metric(label, value, help=help_text, border=True)


def callout(message: str, kind: str = "info") -> None:
    renderer = {
        "info": st.info,
        "warning": st.warning,
        "error": st.error,
        "success": st.success,
    }.get(kind, st.info)
    renderer(message)


def footnote(message: str) -> None:
    st.caption(message)


def badge(text: str, kind: str = "missing") -> str:
    return f'<span class="f101-chip f101-chip-{kind}">{text}</span>'


def provenance_legend() -> None:
    st.markdown(
        badge("Measured", "measured")
        + badge("Derived", "derived")
        + badge("Not recorded", "missing")
        + badge("Annotated outlier", "warn"),
        unsafe_allow_html=True,
    )
    st.caption(
        "Measured values are copied from recorded artefacts. Derived values are arithmetic on those "
        "artefacts (sums, medians, wall-clock intervals). Missing measurements are never imputed."
    )


def dashed_rule() -> None:
    st.markdown(
        '<hr style="border: none; border-top: 1px solid #E5E7EB; margin: 1.4rem 0 1.1rem 0;" />',
        unsafe_allow_html=True,
    )


def sidebar_panel(data: DashboardData, latest: datetime) -> None:
    st.markdown('<div class="f101-side-brand">Food-101 · Dashboard</div>', unsafe_allow_html=True)
    st.caption("Phase 2 · read-only experiment review")
    st.markdown(badge("READ-ONLY", "ok"), unsafe_allow_html=True)
    st.divider()
    st.markdown(
        f'<div class="f101-side-note">'
        f"<strong>{len(data.runs)}/6</strong> experiments loaded<br>"
        f"Selected model: <strong>{data.selected_key}</strong><br>"
        f"Artefact snapshot: {latest:%Y-%m-%d %H:%M}<br>"
        "No torch import · no inference · no test-set access"
        f"</div>",
        unsafe_allow_html=True,
    )
    st.divider()
    if st.button("Reload artefacts", help="Clear the in-memory cache and re-read the recorded files."):
        from ..data.cache import clear_caches

        clear_caches()
        st.rerun()
    st.caption("Cache is in memory only; nothing is written to the repository.")


def panel_header(title: str, description: str | None = None) -> None:
    st.markdown(f"**{title}**")
    if description:
        st.caption(description)
