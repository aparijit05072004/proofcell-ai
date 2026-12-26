"""Dashboard entry point: `proofcell ui` (or `streamlit run src/proofcell/ui/streamlit_app.py`)."""

from __future__ import annotations

import streamlit as st

from proofcell.ui.common import sign_in
from proofcell.ui.views import anomaly, auditor, discrepancy, history, observatory, overview

st.set_page_config(page_title="ProofCell AI", layout="wide")

if sign_in():
    pages = [st.Page(overview.render, title="Overview and upload", url_path="overview", default=True),
             st.Page(auditor.render, title="Auditor and document viewer", url_path="auditor"),
             st.Page(discrepancy.render, title="Discrepancy board", url_path="discrepancies"),
             st.Page(anomaly.render, title="Anomaly and SHAP", url_path="anomaly"),
             st.Page(observatory.render, title="Replay observatory", url_path="observatory"),
             st.Page(history.render, title="History, reports, settings", url_path="history")]
    current = st.navigation(pages)
    with st.sidebar:
        st.caption(f"Signed in as {st.session_state.email} ({st.session_state.role})")
        if st.button("Sign out"):
            st.session_state.clear()
            st.rerun()
    current.run()
