r"""Food-101 read-only experiment dashboard.

Launch from the project root:

    .\.venv\Scripts\python.exe -m streamlit run dashboard\app.py

The app reads recorded CSV/JSON/NPY artefacts only. It never imports torch,
never instantiates a model, never runs inference and never touches the test
images.
"""

from __future__ import annotations

import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

import streamlit as st  # noqa: E402

from dashboard.components import layout  # noqa: E402
from dashboard.data.cache import dashboard_data, latest_artifact_mtime  # noqa: E402
from dashboard.data.errors import DashboardDataError  # noqa: E402
from dashboard.views import comparison, models, overview, resources, test_evaluation, training  # noqa: E402
from dashboard.views import notes as methodological_notes  # noqa: E402

st.set_page_config(
    page_title="Food-101 · Experiment Dashboard",
    page_icon="🍽️",
    layout="wide",
    initial_sidebar_state="expanded",
)

layout.inject_css()

try:
    data = dashboard_data()
except DashboardDataError as exc:
    layout.page_header(
        "Data integrity",
        "The dashboard cannot read the recorded artefacts",
        "No value was estimated or repaired. Fix the artefact or remove the integrity conflict, "
        "then reload.",
    )
    st.error(f"**{type(exc).__name__}** · `{exc.path}`\n\n{exc.reason}")
    st.stop()
except FileNotFoundError as exc:
    layout.page_header(
        "Data integrity",
        "A required artefact is missing",
        "The dashboard only visualises recorded artefacts and does not regenerate them.",
    )
    st.error(str(exc))
    st.stop()

pages = {
    "Course requirements": [
        st.Page(overview.render, title="Project Overview", url_path="overview", default=True),
        st.Page(models.render, title="Models", url_path="models"),
        st.Page(test_evaluation.render, title="Test Evaluation", url_path="test-evaluation"),
        st.Page(comparison.render, title="Model Comparison", url_path="comparison"),
    ],
    "Appendix (optional)": [
        st.Page(training.render, title="Training dynamics", url_path="training"),
        st.Page(resources.render, title="Performance & resources", url_path="resources"),
        st.Page(methodological_notes.render, title="Methodological notes", url_path="notes"),
    ],
}

with st.sidebar:
    layout.sidebar_panel(data, latest_artifact_mtime())

page = st.navigation(pages, expanded=True)
page.run()
