"""Shared state of the audit graph (Blueprint Phase 8)."""

from __future__ import annotations

import operator
from typing import Annotated, Any, Literal, TypedDict

Intent = Literal["case_audit", "document_question"]


class AuditState(TypedDict, total=False):
    # request
    query: str
    case_id: str | None
    filters: dict[str, Any]
    use_scan: bool
    uploads: dict[str, Any]  # {paths: {doc_id: path}, earlier: [...]} when user files are audited
    # plan
    intent: Intent
    queries: list[str]
    search: dict[str, Any]  # query, filters, expand, whole_page, feedback of the current attempt
    retry_count: int
    max_retries: int
    # work products
    hits: list[Any]  # rag.retriever.Hit
    audit: Any  # agents.tools.CaseAudit
    supplement_search: dict[str, Any]
    visual: list[dict]
    calculations: list[Any]  # llm.math_sandbox.CalcResult
    claims: list[tuple[str, list[int]]]
    evidence_found: bool
    draft: str
    llm: list[dict]
    # verdict
    verdict: dict[str, Any]
    action: str
    status: Literal["ANSWERED", "ABSTAINED"]
    classification: str
    answer: str
    confidence: float
    citations: list[dict]
    missing: list[str]
    withheld_draft: str | None
    hitl_status: str
    trace: Annotated[list[dict], operator.add]  # append-only execution trace
