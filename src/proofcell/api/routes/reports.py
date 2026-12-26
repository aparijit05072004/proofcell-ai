from __future__ import annotations

from typing import Literal

from fastapi import APIRouter, Depends, HTTPException, Request, Response

from proofcell.api.auth import current_user
from proofcell.api.db import AuditRecord, User, record_event
from proofcell.reporting.export import MIME, export

router = APIRouter(prefix="/reports", tags=["reports"])


@router.get("/{audit_id}/export", response_class=Response)
def export_report(audit_id: str, request: Request, format: Literal["pdf", "xlsx", "docx"] = "pdf",
                  user: User = Depends(current_user)) -> Response:
    with request.app.state.sessions() as db:
        row = db.get(AuditRecord, audit_id)
        if row is None:
            raise HTTPException(404, "Unknown audit")
        reviewer = db.get(User, row.reviewer_id).email if row.reviewer_id else None
        data = export(row, format, reviewer)
        record_event(db, user.user_id, "REPORT_EXPORTED", audit_id, {"format": format})
        db.commit()
    return Response(data, media_type=MIME[format],
                    headers={"Content-Disposition": f'attachment; filename="proofcell_{audit_id[:8]}.{format}"'})
