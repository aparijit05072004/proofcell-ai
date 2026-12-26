from __future__ import annotations

import pandas as pd
import streamlit as st

from proofcell.ui.charts import anomaly_scatter, shap_waterfall
from proofcell.ui.common import api, badge, guarded


def render() -> None:
    st.title("Anomaly and SHAP")
    st.write("Statistical signals that rules cannot see, such as rates far above a vendor's history. They are advisory, not proof.")
    rows = guarded(api().get, "/cases/anomaly-scores") or []
    if not rows:
        st.info("No scores yet. Run `proofcell anomaly train` on the server.")
        return
    df = pd.DataFrame(rows)
    a, b = st.columns(2)
    vendor = a.selectbox("Vendor", ["All vendors", *sorted(df["vendor"].unique())])
    outcome = b.multiselect("Rule outcome", sorted(df["rule_status"].unique()), default=sorted(df["rule_status"].unique()))
    view = df[df["rule_status"].isin(outcome) & ((df["vendor"] == vendor) | (vendor == "All vendors"))]
    if view.empty:
        st.info("No case matches these filters.")
        return
    case_id = st.selectbox("Case to explain", view.sort_values("xgb_prob", ascending=False)["case_id"])
    detail = guarded(api().get, f"/cases/{case_id}")
    score = (detail or {}).get("anomaly") or {}
    st.plotly_chart(anomaly_scatter(view, score.get("threshold"), case_id), width="stretch")
    with st.expander("Scores as a table"):
        st.dataframe(view, hide_index=True, width="stretch")
    st.subheader(f"Why {case_id} got its score")
    if score.get("shap"):
        st.markdown(f"{badge(detail['classification'])}  anomaly probability **{score['xgb_probability']:.2f}**, "
                    f"threshold {score['threshold']:.2f}")
        st.plotly_chart(shap_waterfall(score["shap"]), width="stretch")
        with st.expander("Contributions as a table"):
            st.dataframe(pd.DataFrame(score["shap"]), hide_index=True, width="stretch")
    else:
        st.info("The model does not score a case whose evidence is incomplete.")
