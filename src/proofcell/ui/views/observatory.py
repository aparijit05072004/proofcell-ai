from __future__ import annotations

import pandas as pd
import streamlit as st

from proofcell.ui.charts import rank_comparison
from proofcell.ui.common import api, badge, guarded


def render() -> None:
    st.title("Replay observatory")
    st.write("How an answer was reached: what was retrieved, which claims held up, and what was tried again.")
    audits = guarded(api().get, "/audit", limit=100) or []
    if not audits:
        st.info("No audits yet. Ask a question in the Auditor workspace first.")
        return
    names = {f"{a['created_at'][:16].replace('T', ' ')}  {a['query_text'][:80]}": a["audit_id"] for a in audits}
    audit = guarded(api().get, f"/audit/{names[st.selectbox('Audit', list(names))]}")
    if not audit:
        return
    r = audit["result"]
    st.markdown(f"{badge(audit['classification'])}  confidence **{audit['confidence']:.2f}**, replays **{audit['replay_cnt']}**, "
                f"{audit['latency_ms'] / 1000:.1f} s")
    retrieval, claims, models, path = st.tabs(["Retrieval", "Claims", "Models", "Execution path"])
    with retrieval:
        for step in [t for t in r["trace"] if t["node"] == "retrieve"]:
            for q in step.get("retrieval", []):
                st.markdown(f"**Attempt {step['attempt'] + 1}**: {q['query']}")
                st.dataframe(rank_comparison(q["hits"]), hide_index=True, width="stretch")
    with claims:
        v = r.get("verdict") or {}
        if v.get("claims"):
            st.dataframe(pd.DataFrame([{"Claim": c["text"], "Entailment": c["entailment"], "Contradiction": c["contradiction"],
                                        "Figures verified": "yes" if c["numbers_ok"] else "no: " + ", ".join(c["bad_numbers"]),
                                        "Citation valid": "yes" if c["citation_ok"] else "no"} for c in v["claims"]]),
                         hide_index=True, width="stretch")
            f = v["features"]
            a, b, c = st.columns(3)
            a.metric("Mean entailment", f"{f['mean_entailment']:.2f}")
            b.metric("Figures verified", "yes" if f["numbers_verified"] else "no")
            c.metric("Trace score", f"{f['trace_score']:.2f}")
        elif v.get("basis"):
            st.write(f"Decided by {v['basis']} ({v['recomputed']} calculations).")
        else:
            st.write("No claim passed far enough to be scored.")
        if v.get("calibration"):
            st.caption(f"Confidence calibrated on: {v['calibration']}. An answer needs at least {v['release_at']:.2f}.")
        if v.get("cause"):
            st.markdown(f"Diagnosis: **{v['cause'].replace('_', ' ').lower()}**. {v.get('cause_detail') or ''}")
        if v.get("critic"):
            st.markdown(f"Independent critic ({v['critic']['model']}): **{v['critic']['verdict']}**. {v['critic']['reason']}")
    with models:
        if r.get("llm"):
            st.dataframe(pd.DataFrame(r["llm"])[["role", "model", "cached", "tokens_in", "tokens_out", "seconds"]], hide_index=True,
                         width="stretch")
        else:
            st.write("No language model was used for this result.")
        usage = (guarded(api().get, "/monitoring/summary") or {}).get("llm_usage")
        if usage:
            st.markdown("**All models on this server**")
            st.dataframe(pd.DataFrame(usage), hide_index=True, width="stretch")
    with path:
        st.dataframe(pd.DataFrame([{"Step": i, "Node": t["node"], "Attempt": t["attempt"] + 1, "Time (ms)": t["ms"],
                                    "Note": t.get("cause") or t.get("intent") or t.get("writer") or ""}
                                   for i, t in enumerate(r["trace"], 1)]), hide_index=True, width="stretch")
