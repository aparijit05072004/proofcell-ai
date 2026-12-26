from __future__ import annotations

import pandas as pd
from fastapi import APIRouter, Depends, Request

from proofcell.api.auth import current_user
from proofcell.api.db import User

router = APIRouter(prefix="/cases", tags=["cases"])


@router.get("")
def list_cases(request: Request, _: User = Depends(current_user)) -> list[str]:
    folder = request.app.state.settings.paths.synthetic_dir / "cases"
    return sorted(p.name for p in folder.iterdir() if p.is_dir()) if folder.is_dir() else []


@router.get("/anomaly-scores")
def anomaly_scores(request: Request, _: User = Depends(current_user)) -> list[dict]:
    """Model scores of the evaluated suite. Ground-truth labels are deliberately left out."""
    path = request.app.state.settings.paths.processed_dir / "anomaly_scores.csv"
    if not path.exists():
        return []
    df = pd.read_csv(path)
    keep = [c for c in ("case_id", "vendor", "split", "rule_status", "rule_category", "claimed_inr", "supported_inr", "if_score",
                        "xgb_prob", "vendor_zscore", "amount_ratio", "limit_ratio") if c in df]
    return df[keep].astype(object).where(df[keep].notna(), None).to_dict("records")


@router.get("/{case_id}")
def case_match(case_id: str, request: Request, use_scan: bool = False, _: User = Depends(current_user)) -> dict:
    """Three-way match of one case: work order, measurement book and invoice side by side."""
    service = request.app.state.service
    with service.lock:
        a = service.tools.audit_case(case_id, use_scan)
    return {"case_id": a.case_id, "classification": a.classification, "finding": a.finding.to_dict(), "anomaly": a.anomaly,
            "earlier_invoices_checked": a.earlier_invoices, "has_scan": service.tools.scan_path(a.case_id) is not None,
            "documents": [{"doc_id": d.doc_id, "role": role, "header": {k: v.text for k, v in d.header.items()}}
                          for role, d in a.evidence.docs.items()]}
