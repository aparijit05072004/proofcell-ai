"""Relational schema (Blueprint Figure 6): users, documents, audit_records, citations_traces, audit_events.

SQLite locally; any SQLAlchemy URL (PostgreSQL) works by changing `sqlite_url`. `audit_events` is an
append-only, hash-chained log: triggers reject UPDATE and DELETE, and `verify_chain` detects tampering.
"""

from __future__ import annotations

import hashlib
import json
import uuid
from collections.abc import Iterator
from datetime import UTC, datetime
from pathlib import Path

from sqlalchemy import (
    JSON,
    DateTime,
    Float,
    ForeignKey,
    Integer,
    String,
    Text,
    create_engine,
    event,
    select,
    text,
)
from sqlalchemy.engine import Engine
from sqlalchemy.orm import DeclarativeBase, Mapped, Session, mapped_column, relationship, sessionmaker

from proofcell.core.config import Settings, get_settings


def _id() -> str:
    return str(uuid.uuid4())


def _now() -> datetime:
    return datetime.now(UTC)


class Base(DeclarativeBase):
    pass


class User(Base):
    __tablename__ = "users"
    user_id: Mapped[str] = mapped_column(String(36), primary_key=True, default=_id)
    email: Mapped[str] = mapped_column(String(254), unique=True, index=True)
    password_hash: Mapped[str] = mapped_column(String(300))
    role: Mapped[str] = mapped_column(String(16))  # auditor | reviewer | admin
    created_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), default=_now)


class Document(Base):
    __tablename__ = "documents"
    doc_id: Mapped[str] = mapped_column(String(36), primary_key=True, default=_id)
    uploaded_by: Mapped[str] = mapped_column(ForeignKey("users.user_id"))
    filename: Mapped[str] = mapped_column(String(255))
    sha256_hash: Mapped[str] = mapped_column(String(64), index=True)
    doc_type: Mapped[str] = mapped_column(String(32), default="unknown")
    version: Mapped[int] = mapped_column(Integer, default=1)
    status: Mapped[str] = mapped_column(String(16), default="QUEUED")  # QUEUED | PROCESSING | READY | FAILED
    error: Mapped[str | None] = mapped_column(Text, default=None)
    storage_path: Mapped[str] = mapped_column(String(500))
    supplier_code: Mapped[str | None] = mapped_column(String(64), default=None)
    invoice_no: Mapped[str | None] = mapped_column(String(64), default=None)
    chunk_count: Mapped[int] = mapped_column(Integer, default=0)
    created_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), default=_now)


class AuditRecord(Base):
    __tablename__ = "audit_records"
    audit_id: Mapped[str] = mapped_column(String(36), primary_key=True, default=_id)
    requested_by: Mapped[str] = mapped_column(ForeignKey("users.user_id"))
    case_id: Mapped[str | None] = mapped_column(String(64), index=True, default=None)
    query_text: Mapped[str] = mapped_column(Text)
    answer: Mapped[str] = mapped_column(Text)
    status: Mapped[str] = mapped_column(String(16))  # ANSWERED | ABSTAINED
    classification: Mapped[str] = mapped_column(String(40))
    discrepancy_amount: Mapped[str | None] = mapped_column(String(32), default=None)  # exact decimal text, never a float
    confidence: Mapped[float] = mapped_column(Float)
    replay_cnt: Mapped[int] = mapped_column(Integer, default=0)
    top1_cosine: Mapped[float | None] = mapped_column(Float, default=None)
    latency_ms: Mapped[int] = mapped_column(Integer, default=0)
    result: Mapped[dict] = mapped_column(JSON)
    hitl_status: Mapped[str] = mapped_column(String(24), default="PENDING_HUMAN_REVIEW")
    reviewer_id: Mapped[str | None] = mapped_column(ForeignKey("users.user_id"), default=None)
    reviewer_notes: Mapped[str | None] = mapped_column(Text, default=None)
    reviewed_at: Mapped[datetime | None] = mapped_column(DateTime(timezone=True), default=None)
    created_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), default=_now, index=True)
    citations: Mapped[list[CitationTrace]] = relationship(cascade="all, delete-orphan", order_by="CitationTrace.position")


class CitationTrace(Base):
    __tablename__ = "citations_traces"
    trace_id: Mapped[str] = mapped_column(String(36), primary_key=True, default=_id)
    audit_id: Mapped[str] = mapped_column(ForeignKey("audit_records.audit_id"), index=True)
    doc_id: Mapped[str] = mapped_column(String(36))  # may be a suite document, so no foreign key
    position: Mapped[int] = mapped_column(Integer)
    page_num: Mapped[int] = mapped_column(Integer)
    bbox_json: Mapped[str | None] = mapped_column(Text, default=None)
    cell_ref: Mapped[str | None] = mapped_column(String(80), default=None)
    nli_score: Mapped[float | None] = mapped_column(Float, default=None)
    anomaly_scr: Mapped[float | None] = mapped_column(Float, default=None)
    llm_model_used: Mapped[str | None] = mapped_column(String(80), default=None)


class AuditEvent(Base):
    __tablename__ = "audit_events"
    seq: Mapped[int] = mapped_column(Integer, primary_key=True, autoincrement=True)
    at: Mapped[str] = mapped_column(String(40))
    actor: Mapped[str] = mapped_column(String(36))
    action: Mapped[str] = mapped_column(String(40))
    subject: Mapped[str] = mapped_column(String(64))
    detail: Mapped[str] = mapped_column(Text)
    prev_hash: Mapped[str] = mapped_column(String(64))
    hash: Mapped[str] = mapped_column(String(64), unique=True)


APPEND_ONLY = [
    "CREATE TRIGGER IF NOT EXISTS audit_events_no_update BEFORE UPDATE ON audit_events "
    "BEGIN SELECT RAISE(ABORT, 'audit_events is append-only'); END",
    "CREATE TRIGGER IF NOT EXISTS audit_events_no_delete BEFORE DELETE ON audit_events "
    "BEGIN SELECT RAISE(ABORT, 'audit_events is append-only'); END",
]


def make_engine(url: str) -> Engine:
    if url.startswith("sqlite:///") and ":memory:" not in url:
        path = Path(url.removeprefix("sqlite:///"))
        if not path.is_absolute():
            path = get_settings().root / path
        path.parent.mkdir(parents=True, exist_ok=True)
        url = f"sqlite:///{path.as_posix()}"
    sqlite = url.startswith("sqlite")
    engine = create_engine(url, connect_args={"check_same_thread": False} if sqlite else {})
    if sqlite:
        @event.listens_for(engine, "connect")
        def _pragmas(conn, _record):
            conn.execute("PRAGMA foreign_keys=ON")
            conn.execute("PRAGMA busy_timeout=5000")
    return engine


def create_schema(engine: Engine) -> None:
    """Direct creation for tests and a first run. Deployed databases use `alembic upgrade head`."""
    Base.metadata.create_all(engine)
    if engine.dialect.name == "sqlite":
        with engine.begin() as c:
            for statement in APPEND_ONLY:
                c.execute(text(statement))


def session_factory(settings: Settings | None = None, engine: Engine | None = None) -> sessionmaker[Session]:
    engine = engine or make_engine((settings or get_settings()).sqlite_url)
    create_schema(engine)
    return sessionmaker(engine, expire_on_commit=False)


def _digest(prev: str, at: str, actor: str, action: str, subject: str, detail: str) -> str:
    return hashlib.sha256("\x1f".join([prev, at, actor, action, subject, detail]).encode()).hexdigest()


def record_event(db: Session, actor: str, action: str, subject: str, detail: dict | None = None) -> AuditEvent:
    prev = db.scalar(select(AuditEvent.hash).order_by(AuditEvent.seq.desc()).limit(1)) or "0" * 64
    at, body = _now().isoformat(), json.dumps(detail or {}, sort_keys=True, default=str)
    e = AuditEvent(at=at, actor=actor, action=action, subject=subject, detail=body, prev_hash=prev,
                   hash=_digest(prev, at, actor, action, subject, body))
    db.add(e)
    db.flush()
    return e


def verify_chain(db: Session) -> dict:
    """Recompute the whole chain. `broken_at` is the first event that does not match."""
    prev, n = "0" * 64, 0
    events: Iterator[AuditEvent] = db.scalars(select(AuditEvent).order_by(AuditEvent.seq))
    for e in events:
        if e.prev_hash != prev or e.hash != _digest(prev, e.at, e.actor, e.action, e.subject, e.detail):
            return {"valid": False, "events": n, "broken_at": e.seq}
        prev, n = e.hash, n + 1
    return {"valid": True, "events": n, "broken_at": None}
