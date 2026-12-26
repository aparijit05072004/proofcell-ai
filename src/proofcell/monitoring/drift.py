"""Operational monitoring (Blueprint Phase 14): retrieval drift, abstention rate, latency, token use.

The first `window` audits are the reference, the latest `window` audits are compared with it. A drop of
more than 15 % in mean top-1 cosine similarity raises an alert (new document types, changed queries, or a
broken index).
"""

from __future__ import annotations

import sqlite3
from statistics import mean, median

from sqlalchemy import select
from sqlalchemy.orm import Session

from proofcell.api.db import AuditRecord
from proofcell.core.config import Settings


def drift(values: list[float], window: int, max_drop: float) -> dict:
    """`values` in time order. Needs two full windows, so an early fluctuation is not called drift."""
    if len(values) < 2 * window:
        return {"status": "NOT_ENOUGH_DATA", "have": len(values), "need": 2 * window}
    reference, recent = mean(values[:window]), mean(values[-window:])
    drop = (reference - recent) / reference if reference else 0.0
    return {"status": "ALERT" if drop > max_drop else "OK", "reference": round(reference, 4), "recent": round(recent, 4),
            "relative_drop": round(drop, 4), "threshold": max_drop}


def summary(db: Session, settings: Settings) -> dict:
    cfg = settings.monitoring
    rows = db.execute(select(AuditRecord.top1_cosine, AuditRecord.status, AuditRecord.latency_ms, AuditRecord.replay_cnt,
                             AuditRecord.classification, AuditRecord.hitl_status).order_by(AuditRecord.created_at)).all()
    out: dict = {"audits": len(rows), "retrieval_drift": drift([r.top1_cosine for r in rows if r.top1_cosine is not None],
                                                               cfg.window, cfg.max_similarity_drop)}
    if rows:
        out |= {"abstention_rate": round(mean(r.status == "ABSTAINED" for r in rows), 4),
                "recent_abstention_rate": round(mean(r.status == "ABSTAINED" for r in rows[-cfg.window:]), 4),
                "mean_replays": round(mean(r.replay_cnt for r in rows), 3), "median_latency_ms": median(r.latency_ms for r in rows),
                "by_classification": {c: sum(r.classification == c for r in rows) for c in sorted({r.classification for r in rows})},
                "by_decision": {c: sum(r.hitl_status == c for r in rows) for c in sorted({r.hitl_status for r in rows})}}
    path = settings.paths.data_dir / "llm_calls.db"
    if path.exists():
        with sqlite3.connect(path) as calls:
            out["llm_usage"] = [dict(zip(("model", "calls", "failed", "tokens_in", "tokens_out", "mean_seconds"), r, strict=True))
                                for r in calls.execute("SELECT provider || ':' || model, COUNT(*), SUM(ok = 0), SUM(tokens_in), "
                                                       "SUM(tokens_out), ROUND(AVG(seconds), 2) FROM usage GROUP BY 1 ORDER BY 2 DESC")]
    return out
