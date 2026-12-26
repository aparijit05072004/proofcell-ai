from __future__ import annotations

from datetime import UTC, datetime

from fastapi import APIRouter, Depends, HTTPException, Request
from sqlalchemy import select, update

from proofcell.api.auth import current_user, require
from proofcell.api.db import AuditRecord, User, record_event, verify_chain
from proofcell.api.schemas import AuditDetail, AuditOut, AuditQuery, Decision, Feedback

router = APIRouter(prefix="/audit", tags=["audit"])


@router.post("/query", response_model=AuditDetail)
def query(body: AuditQuery, request: Request, user: User = Depends(current_user)) -> AuditRecord:
    """Run the agent graph. The result stays PENDING_HUMAN_REVIEW until a reviewer decides."""
    with request.app.state.sessions() as db:
        return request.app.state.service.run_audit(db, user.user_id, body.query, body.case_id, body.document_ids, body.use_scan)


@router.get("", response_model=list[AuditOut])
def history(request: Request, status: str | None = None, hitl_status: str | None = None, classification: str | None = None,
            case_id: str | None = None, limit: int = 100, _: User = Depends(current_user)) -> list[AuditRecord]:
    q = select(AuditRecord).order_by(AuditRecord.created_at.desc()).limit(max(1, min(limit, 500)))
    for column, value in ((AuditRecord.status, status), (AuditRecord.hitl_status, hitl_status),
                          (AuditRecord.classification, classification), (AuditRecord.case_id, case_id)):
        if value:
            q = q.where(column == value)
    with request.app.state.sessions() as db:
        return list(db.scalars(q))


@router.get("/log/verify")
def verify_log(request: Request, _: User = Depends(require("reviewer", "admin"))) -> dict:
    """Recompute the hash chain of the append-only audit log."""
    with request.app.state.sessions() as db:
        return verify_chain(db)


@router.get("/{audit_id}", response_model=AuditDetail)
def detail(audit_id: str, request: Request, _: User = Depends(current_user)) -> AuditRecord:
    with request.app.state.sessions() as db:
        row = db.get(AuditRecord, audit_id)
    if row is None:
        raise HTTPException(404, "Unknown audit")
    return row


@router.post("/{audit_id}/approve", response_model=AuditOut)
def decide(audit_id: str, body: Decision, request: Request, user: User = Depends(require("reviewer", "admin"))) -> AuditRecord:
    """Record the human decision. It is final: a changed mind needs a new audit, so history is never rewritten."""
    with request.app.state.sessions() as db:
        row = db.get(AuditRecord, audit_id)
        if row is None:
            raise HTTPException(404, "Unknown audit")
        if request.app.state.settings.api.four_eyes and row.requested_by == user.user_id:
            raise HTTPException(403, "The person who ran an audit cannot also decide it (four-eyes rule)")
        if body.decision == "APPROVED" and row.status == "ABSTAINED":
            raise HTTPException(409, "An abstained audit has no verified result to approve")
        done = db.execute(update(AuditRecord).where(AuditRecord.audit_id == audit_id,
                                                    AuditRecord.hitl_status == "PENDING_HUMAN_REVIEW")
                          .values(hitl_status=body.decision, reviewer_id=user.user_id, reviewer_notes=body.notes,
                                  reviewed_at=datetime.now(UTC)))
        if done.rowcount != 1:  # atomic: two reviewers cannot both decide
            raise HTTPException(409, f"Already decided: {row.hitl_status}")
        record_event(db, user.user_id, "HITL_DECISION", audit_id, {"decision": body.decision, "notes": body.notes})
        db.commit()
        db.refresh(row)
        return row


@router.post("/{audit_id}/feedback", status_code=204)
def feedback(audit_id: str, body: Feedback, request: Request, user: User = Depends(current_user)) -> None:
    with request.app.state.sessions() as db:
        if db.get(AuditRecord, audit_id) is None:
            raise HTTPException(404, "Unknown audit")
        record_event(db, user.user_id, "FEEDBACK", audit_id, body.model_dump())
        db.commit()
