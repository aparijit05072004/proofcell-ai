from __future__ import annotations

import pandas as pd
import streamlit as st

from proofcell.ui.common import api, guarded


def render() -> None:
    st.title("Overview and upload")
    m = guarded(api().get, "/monitoring/summary") or {}
    decided = sum(v for k, v in m.get("by_decision", {}).items() if k != "PENDING_HUMAN_REVIEW")
    a, b, c, d = st.columns(4)
    a.metric("Audits run", m.get("audits", 0))
    b.metric("Waiting for a decision", m.get("audits", 0) - decided)
    c.metric("Abstention rate", f"{m['abstention_rate']:.0%}" if "abstention_rate" in m else "–")
    d.metric("Median response time", f"{m['median_latency_ms'] / 1000:.1f} s" if "median_latency_ms" in m else "–")
    drift = m.get("retrieval_drift", {})
    if drift.get("status") == "ALERT":
        st.warning(f"Retrieval similarity fell {drift['relative_drop']:.0%} against the reference period. Check new document types.")

    st.subheader("Upload documents")
    files = st.file_uploader("Work order, measurement book, invoice, supplement", accept_multiple_files=True,
                             type=["pdf", "xlsx", "csv", "docx", "png", "jpg", "jpeg", "tif", "tiff"])
    if st.button("Upload and process", type="primary", disabled=not files):
        done = guarded(api().upload, [(f.name, f.getvalue()) for f in files])
        if done:
            st.success(f"{len(done)} file(s) accepted. Originals are stored unchanged.")
            if any(x["duplicate_of"] for x in done):
                st.warning("At least one file is byte-identical to an earlier upload.")

    @st.fragment(run_every=5)
    def status() -> None:
        rows = guarded(api().get, "/documents") or []
        if not rows:
            st.info("No uploads yet. The audit cases of the synthetic suite are available on the Discrepancy board.")
            return
        st.dataframe(pd.DataFrame([{"File": r["filename"], "Type": r["doc_type"].replace("_", " "), "Status": r["status"],
                                    "Version": r["version"], "Passages": r["chunk_count"], "Problem": r["error"] or "",
                                    "Uploaded": r["created_at"][:16].replace("T", " "), "SHA-256": r["sha256_hash"][:12]}
                                   for r in rows]), hide_index=True, width="stretch")

    st.subheader("Ingestion status")
    status()
