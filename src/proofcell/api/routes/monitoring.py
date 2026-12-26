from __future__ import annotations

from fastapi import APIRouter, Depends, Request

from proofcell.api.auth import current_user
from proofcell.api.db import User
from proofcell.monitoring.drift import summary

router = APIRouter(prefix="/monitoring", tags=["monitoring"])


@router.get("/summary")
def monitoring_summary(request: Request, _: User = Depends(current_user)) -> dict:
    with request.app.state.sessions() as db:
        return summary(db, request.app.state.settings)
