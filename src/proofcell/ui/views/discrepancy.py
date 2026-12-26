from __future__ import annotations

import pandas as pd
import streamlit as st

from proofcell.core.money import format_inr, group_amounts
from proofcell.ui.charts import three_way_table
from proofcell.ui.common import api, badge, decision_form, evidence_viewer, guarded


def _figure(v: float) -> str:
    """Indian grouping, but never rounded: a quantity may carry more than two decimals."""
    return "not verified" if pd.isna(v) else format_inr(str(v)) if round(v, 2) == v else str(v)


def render() -> None:
    st.title("Discrepancy board")
    st.write("Work order, measurement book and invoice side by side. All figures come from the rule engine, not from a language model.")
    cases = guarded(api().get, "/cases") or []
    if not cases:
        st.info("No cases found. Run `proofcell data generate` on the server.")
        return
    a, b = st.columns([2, 1])
    case_id = a.selectbox("Case", cases, key="board_case")
    scan = b.checkbox("Use the scanned invoice")
    r = guarded(api().get, f"/cases/{case_id}", use_scan=scan or None)
    if not r:
        return
    f = r["finding"]
    st.markdown(badge(r["classification"]))
    c1, c2, c3 = st.columns(3)
    for col, title, key in ((c1, "Expected (supported)", "supported_inr"), (c2, "Billed (claimed)", "claimed_inr"),
                            (c3, "Difference", "difference_inr")):
        col.metric(title, f"₹ {format_inr(f[key])}" if f[key] is not None else "not verified")
    table = three_way_table(f["lines"])
    if not table.empty:
        figures = [c for c in table.columns if c != "Item"]
        st.dataframe(table.style.format(_figure, subset=figures), hide_index=True, width="stretch")
    left, right = st.columns([5, 6], gap="large")
    with left:
        st.subheader("Checks that failed")
        for x in f["reasons"]:
            st.markdown(f"- **{x['code'].replace('_', ' ')}**: {group_amounts(x['detail'])}")
        for x in f["unverified"]:
            st.markdown(f"- {x['code'].replace('_', ' ')} (withheld): {x['why_unverified']}")
        for x in f["missing"]:
            st.markdown(f"- Needed: {x}")
        if not (f["reasons"] or f["unverified"] or f["missing"]):
            st.write("None. The documents agree under the rules. This is not a payment authorisation.")
        st.caption(f"Duplicate check against {r['earlier_invoices_checked']} earlier invoices.")
        st.subheader("Human decision")
        if st.button("Run a recorded audit of this case", type="primary"):
            st.session_state.board_audit = guarded(api().query, f"Audit {case_id}: is the claimed amount supported?", case_id, [], scan)
        audit = st.session_state.get("board_audit")
        if audit and audit["case_id"] == case_id:
            decision_form(audit)
        else:
            st.caption("A decision is always tied to a recorded audit, so run one first.")
    with right:
        st.subheader("Evidence")
        seen, cites = set(), []
        for x in [*f["reasons"], *f["unverified"]]:
            for e in x["evidence"]:
                key = (e["doc_id"], e["page"], str(e.get("bbox") or e.get("cell")))
                if key not in seen:
                    seen.add(key)
                    role = next((d["role"] for d in r["documents"] if d["doc_id"] == e["doc_id"]), "document")
                    cites.append({"ref": f"E{len(cites) + 1}", "doc_id": e["doc_id"], "page": e["page"], "bbox": e.get("bbox"),
                                  "cells": e.get("cell"), "text": e["text"], "doc_type": role, "case_id": case_id})
        if not cites:
            cites = [{"ref": f"D{i}", "doc_id": d["doc_id"], "page": 1, "bbox": None, "cells": None, "text": "", "doc_type": d["role"],
                      "case_id": case_id} for i, d in enumerate(r["documents"], 1) if d["role"] != "measurement_book"]
        evidence_viewer(cites, "board_cite")
