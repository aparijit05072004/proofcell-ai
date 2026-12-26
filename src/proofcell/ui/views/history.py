from __future__ import annotations

import pandas as pd
import streamlit as st

from proofcell.ui.common import api, decision_form, guarded, label, show_result

DECISIONS = ["PENDING_HUMAN_REVIEW", "APPROVED", "REJECTED", "NEEDS_MORE_EVIDENCE"]
CLASSES = ["CONFIRMED_CALCULATION_DISCREPANCY", "POSSIBLE_DOCUMENTATION_ISSUE", "SUSPECTED_ANOMALY", "NO_DISCREPANCY",
           "INSUFFICIENT_EVIDENCE", "INFORMATION"]


def render() -> None:
    st.title("History, reports, settings")
    a, b, c = st.columns(3)
    decision = a.selectbox("Decision", [None, *DECISIONS], format_func=lambda x: label(x) if x else "All")
    kind = b.selectbox("Classification", [None, *CLASSES], format_func=lambda x: label(x) if x else "All")
    case_id = c.text_input("Case", placeholder="PC-0001")
    rows = guarded(api().get, "/audit", hitl_status=decision, classification=kind, case_id=case_id.strip().upper(), limit=500) or []
    if rows:
        st.dataframe(pd.DataFrame([{"When": r["created_at"][:16].replace("T", " "), "Case": r["case_id"], "Question": r["query_text"],
                                    "Classification": label(r["classification"]), "Difference (INR)": r["discrepancy_amount"],
                                    "Confidence": r["confidence"], "Decision": label(r["hitl_status"])} for r in rows]),
                     hide_index=True, width="stretch")
        names = {f"{r['created_at'][:16].replace('T', ' ')}  {r['case_id'] or ''}  {r['query_text'][:70]}": r["audit_id"] for r in rows}
        audit = guarded(api().get, f"/audit/{names[st.selectbox('Open an audit', list(names))]}")
        if audit:
            show_result(audit)
            fmt = st.radio("Report format", ["pdf", "xlsx", "docx"], horizontal=True, format_func=str.upper)
            if st.button("Prepare report"):
                data = guarded(api().export, audit["audit_id"], fmt)
                if data:
                    st.download_button("Download report", data, f"proofcell_{audit['audit_id'][:8]}.{fmt}")
            st.subheader("Human decision")
            decision_form(audit)
    else:
        st.info("No audit matches these filters.")
    st.divider()
    st.subheader("System")
    if st.session_state.role in ("reviewer", "admin") and st.button("Verify the audit log"):
        r = guarded(api().get, "/audit/log/verify")
        if r:
            (st.success if r["valid"] else st.error)(
                f"{r['events']} events, hash chain intact" if r["valid"] else f"The log was altered at event {r['broken_at']}")
    st.json(guarded(api().get, "/monitoring/summary") or {}, expanded=False)
