"""Session, sign-in and the widgets that several workspaces share."""

from __future__ import annotations

import streamlit as st

from proofcell.core.config import get_settings
from proofcell.ui.client import Api, ApiError

BADGE = {"NO_DISCREPANCY": ("✓", "green"), "CONFIRMED_CALCULATION_DISCREPANCY": ("✕", "red"),
         "POSSIBLE_DOCUMENTATION_ISSUE": ("!", "orange"), "SUSPECTED_ANOMALY": ("?", "orange"),
         "INSUFFICIENT_EVIDENCE": ("–", "gray"), "INFORMATION": ("i", "blue"), "PENDING_HUMAN_REVIEW": ("…", "gray"),
         "APPROVED": ("✓", "green"), "REJECTED": ("✕", "red"), "NEEDS_MORE_EVIDENCE": ("!", "orange")}


def label(code: str) -> str:
    return code.replace("_", " ").capitalize()


def badge(code: str) -> str:
    icon, colour = BADGE.get(code, ("•", "gray"))
    return f":{colour}-badge[{icon} {label(code)}]"


def api() -> Api:
    if "api" not in st.session_state:
        st.session_state.api = Api(get_settings().api.url)
    return st.session_state.api


def sign_in() -> bool:
    if st.session_state.get("role"):
        return True
    st.title("ProofCell AI")
    st.write("Evidence-first auditing of construction invoices.")
    with st.form("login"):
        email = st.text_input("Email")
        password = st.text_input("Password", type="password")
        submitted = st.form_submit_button("Sign in", type="primary")
    if submitted:  # outside the form: a rerun must not leave the form context open
        try:
            st.session_state.role = api().login(email, password)["role"]
        except ApiError as exc:
            st.error(str(exc))
        else:
            st.session_state.email = email
            st.rerun()
    st.caption("Create an account on the server with `proofcell user add you@example.com --role auditor`.")
    return False


def guarded(fn, *args, **kw):
    """Run an API call; show the message instead of a stack trace. Returns None on failure."""
    try:
        return fn(*args, **kw)
    except ApiError as exc:
        if exc.status == 401:
            st.session_state.pop("role", None)
            st.warning("Your session ended. Sign in again.")
            st.stop()
        st.error(str(exc))
        return None


def decision_form(audit: dict) -> None:
    """Mandatory human decision. The server enforces the role and the four-eyes rule; this only explains them."""
    if audit["hitl_status"] != "PENDING_HUMAN_REVIEW":
        st.markdown(badge(audit["hitl_status"]))
        if audit.get("reviewer_notes"):
            st.caption(f"Reviewer notes: {audit['reviewer_notes']}")
        return
    if st.session_state.get("role") not in ("reviewer", "admin"):
        st.info("Waiting for a reviewer. Your role can run audits but not decide them.")
        return
    with st.form(f"decide_{audit['audit_id']}"):
        notes = st.text_area("Reviewer notes (required)", placeholder="What did you check, and why this decision?")
        row = st.container(horizontal=True)
        clicked = {  # every button is drawn before any is read, so none vanishes after a click
            "APPROVED": row.form_submit_button("Approve finding", type="primary", disabled=audit["status"] == "ABSTAINED"),
            "REJECTED": row.form_submit_button("Reject finding"),
            "NEEDS_MORE_EVIDENCE": row.form_submit_button("Ask for evidence")}
        picked = next((decision for decision, hit in clicked.items() if hit), None)
    if picked and guarded(api().decide, audit["audit_id"], picked, notes):
        fresh = guarded(api().get, f"/audit/{audit['audit_id']}")
        for key in ("audit", "board_audit"):  # both workspaces may be showing this audit
            if (st.session_state.get(key) or {}).get("audit_id") == audit["audit_id"]:
                st.session_state[key] = fresh
        st.rerun()


def evidence_viewer(citations: list[dict], key: str) -> None:
    """Original page with amber boxes; spreadsheet evidence is shown by cell address."""
    if not citations:
        st.info("No evidence is attached to this result.")
        return
    options = {f"{c['ref']}  {label(c.get('doc_type') or 'document')}, page {c['page']}"
               + (f", {c['cells']}" if c.get("cells") else ""): c for c in citations}
    chosen = options[st.radio("Citation", list(options), key=key, horizontal=len(options) < 5)]
    if chosen.get("cells") and not chosen.get("bbox"):
        st.markdown(f"**{chosen['cells']}**")
        st.code(chosen["text"], language=None)
        return
    same_page = [c["bbox"] for c in citations if c["doc_id"] == chosen["doc_id"] and c["page"] == chosen["page"] and c.get("bbox")]
    png = guarded(api().page_png, chosen["doc_id"], chosen["page"], same_page, chosen.get("case_id"))
    if png:
        st.image(png, width="stretch")
        st.caption("Original document. Amber boxes mark the cited figures; the stored file is never modified.")


def show_result(audit: dict) -> None:
    st.markdown(f"{badge(audit['classification'])}  confidence **{audit['confidence']:.2f}**, replays **{audit['replay_cnt']}**")
    st.text(audit["answer"])
    for m in audit["result"].get("missing") or []:
        st.markdown(f"- Needed: {m}")
    draft, v = audit["result"].get("withheld_draft"), audit["result"].get("verdict") or {}
    if draft:
        st.warning(f"Withheld draft. Its figures are in the evidence, but the confidence of {audit['confidence']:.2f} is below the "
                   f"{v['release_at']:.2f} needed for an answer. Compare it with the cited page before you use it.")
        st.text(draft)
    if audit["result"].get("injection_warnings"):
        st.warning("A cited document contains text that looks like instructions to the system. It was treated as data only.")
