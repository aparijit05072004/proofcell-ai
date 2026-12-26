from __future__ import annotations

import streamlit as st

from proofcell.ui.common import api, decision_form, evidence_viewer, guarded, show_result

WHOLE_STORE = "All indexed documents"


def render() -> None:
    st.title("Auditor and document viewer")
    cases = guarded(api().get, "/cases") or []
    docs = [d for d in guarded(api().get, "/documents") or [] if d["status"] == "READY"]
    left, right = st.columns([5, 6], gap="large")
    with left:
        scope = st.radio("Search in", ["One case", "My uploads", WHOLE_STORE], horizontal=True)
        case_id, ids, scan = None, [], False
        if scope == "One case":
            case_id = st.selectbox("Case", cases)
            scan = st.checkbox("Use the scanned invoice (OCR)", help="Only some cases have a scan.")
        elif scope == "My uploads":
            names = {f"{d['filename']} ({d['doc_id'][:8]})": d["doc_id"] for d in docs}
            newest = {d["doc_type"]: d["doc_id"] for d in sorted(docs, key=lambda d: d["created_at"])}  # one audit set
            preset = [n for n, i in names.items() if i in newest.values()]
            ids = [names[n] for n in st.multiselect("Documents", list(names), preset, help="The newest of each kind is preselected.")]
        with st.form("ask"):
            question = st.text_area("Question", "Audit this case: is the claimed amount supported by the evidence?")
            asked = st.form_submit_button("Ask", type="primary")
        if asked:
            if scope == "My uploads" and not ids:
                st.error("Choose at least one uploaded document.")
            else:
                with st.spinner("Checking the evidence. Without an API key the local model can take a minute."):
                    st.session_state.audit = guarded(api().query, question, case_id, ids, scan)
        audit = st.session_state.get("audit")
        if audit:
            st.divider()
            st.caption(audit["query_text"])
            show_result(audit)
            row = st.container(horizontal=True)
            good, bad = row.button("Helpful"), row.button("Not helpful")
            if good:
                guarded(api().feedback, audit["audit_id"], True)
                st.toast("Thank you, feedback recorded")
            if bad:
                guarded(api().feedback, audit["audit_id"], False)
                st.toast("Thank you, feedback recorded")
            st.subheader("Human decision")
            decision_form(audit)
    with right:
        if st.session_state.get("audit"):
            evidence_viewer(st.session_state.audit["result"]["citations"], "auditor_cite")
        else:
            st.info("Ask a question. The cited page appears here with the figures highlighted.")
