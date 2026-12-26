"""Request and response models of the REST API."""

from __future__ import annotations

from datetime import datetime
from typing import Any, Literal

from pydantic import BaseModel, ConfigDict, Field


class Token(BaseModel):
    access_token: str
    token_type: Literal["bearer"] = "bearer"
    expires_in: int
    role: str


class DocumentOut(BaseModel):
    model_config = ConfigDict(from_attributes=True)
    doc_id: str
    filename: str
    sha256_hash: str
    doc_type: str
    version: int
    status: str
    error: str | None
    chunk_count: int
    created_at: datetime


class UploadOut(BaseModel):
    job_id: str
    status: str
    duplicate_of: str | None = None


class AuditQuery(BaseModel):
    query: str = Field(min_length=3, max_length=2000)
    case_id: str | None = Field(default=None, pattern=r"^[Pp][Cc]-\d{4}$")
    document_ids: list[str] = Field(default_factory=list, max_length=12)
    use_scan: bool = False


class AuditOut(BaseModel):
    model_config = ConfigDict(from_attributes=True)
    audit_id: str
    case_id: str | None
    query_text: str
    answer: str
    status: str
    classification: str
    discrepancy_amount: str | None
    confidence: float
    replay_cnt: int
    latency_ms: int
    hitl_status: str
    reviewer_notes: str | None
    created_at: datetime


class AuditDetail(AuditOut):
    result: dict[str, Any]


class Decision(BaseModel):
    decision: Literal["APPROVED", "REJECTED", "NEEDS_MORE_EVIDENCE"]
    notes: str = Field(min_length=3, max_length=4000)


class Feedback(BaseModel):
    helpful: bool
    comment: str = Field(default="", max_length=2000)
