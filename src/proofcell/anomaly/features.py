"""Feature engineering (Blueprint Phase 5 §3).

Features are computed ONLY from extracted document evidence and the historical ERP ledger.
Case IDs, vendor IDs, invoice numbers, file names and every label field are excluded, so the
models cannot learn identities or the generator's answer key.
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from decimal import Decimal
from pathlib import Path

import numpy as np
import pandas as pd

from proofcell.anomaly.extract import CaseEvidence
from proofcell.anomaly.rules import Finding

FEATURES = [
    "n_lines", "log_claimed", "amount_ratio", "calc_delta", "abs_calc_delta_log", "rate_ratio_max",
    "qty_ratio_max", "qty_diff_max", "tax_pct_delta", "gst_line_missing", "market_rate_ratio_max",
    "billed_market_ratio_max", "vendor_zscore", "qty_zscore_max", "limit_ratio", "is_near_threshold",
    "has_revision", "supplement_present", "duplicate_id_seen",
]
LEAKY = {"case_id", "vendor", "split", "scenario", "flag", "category", "detectable_by", "expected_inr",
         "difference_inr", "anomalous_line", "invoice_no"}


@dataclass
class ErpStats:
    """Market and vendor baselines from historical (pre-audit) ERP invoices. No labels involved."""

    item_median_rate: dict[str, float]
    vendor_log_total: dict[str, tuple[float, float]]
    vendor_item_log_qty: dict[tuple[str, str], tuple[float, float]]
    item_log_qty: dict[str, tuple[float, float]]

    @classmethod
    def from_csv(cls, path: Path) -> ErpStats:
        df = pd.read_csv(path, dtype={"vendor_code": str, "item_code": str})
        df["log_qty"] = np.log10(df["quantity"].astype(float))
        totals = df.groupby("erp_invoice_id").agg(vendor=("vendor_code", "first"), total=("invoice_total_inr", "first"))
        totals["log_total"] = np.log10(totals["total"].astype(float))

        def ms(s: pd.Series) -> tuple[float, float]:
            return float(s.mean()), float(s.std(ddof=1)) if len(s) > 1 else 0.25

        return cls(
            item_median_rate=df.groupby("item_code")["rate_inr"].median().astype(float).to_dict(),
            vendor_log_total={v: ms(g) for v, g in totals.groupby("vendor")["log_total"]},
            vendor_item_log_qty={k: ms(g) for k, g in df.groupby(["vendor_code", "item_code"])["log_qty"]},
            item_log_qty={k: ms(g) for k, g in df.groupby("item_code")["log_qty"]},
        )


def _f(x: Decimal | None) -> float:
    return float(x) if x is not None else math.nan


def case_features(ev: CaseEvidence, finding: Finding, erp: ErpStats, limits: list[int],
                  band: tuple[float, float]) -> dict[str, float]:
    feats = dict.fromkeys(FEATURES, math.nan)
    feats["duplicate_id_seen"] = float("duplicate_invoice_id" in finding.codes)
    if finding.status == "ABSTAIN":
        return feats
    wo, mb, inv, supp = (ev.get(k) for k in ("work_order", "measurement_book", "invoice", "supplement"))
    vendor = (inv.value("supplier_code") or "").upper()
    schedule = {ln.code: ln for ln in wo.lines}
    revised = {ln.code: ln for ln in supp.lines} if supp is not None else {}
    measured = {ln.code: ln for ln in mb.lines}
    claimed = float(finding.claimed_inr)
    supported = float(finding.supported_inr)
    inv_tax, wo_tax = float(inv.tax_pct or 0), float(wo.tax_pct or 0)
    rate_r, qty_r, qty_d, mkt, bmkt, qz = [], [], [], [], [], []
    billed_sum = 0.0
    for ln in inv.lines:
        qty, rate = _f(ln.num("qty")), _f(ln.num("rate"))
        billed_sum += qty * rate
        code = ln.code
        market = erp.item_median_rate.get(code)
        if market:
            bmkt.append(rate / market)
        if code in schedule:
            approved = _f(schedule[code].num("rate"))
            supported_rate = _f(revised[code].num("rate")) if code in revised else approved
            rate_r.append(rate / supported_rate)
            if market:
                mkt.append(approved / market)
        if code in measured:
            mq = _f(measured[code].num("qty"))
            qty_r.append(qty / mq if mq else math.nan)
            qty_d.append(qty - mq)
        mean, sd = erp.vendor_item_log_qty.get((vendor, code)) or erp.item_log_qty.get(code, (math.nan, math.nan))
        if qty > 0 and math.isfinite(mean):
            qz.append((math.log10(qty) - mean) / (max(sd, 0.05) + 1e-6))
    vmean, vsd = erp.vendor_log_total.get(vendor, (math.nan, math.nan))
    calc_delta = claimed - billed_sum * (1 + inv_tax / 100)
    above = [lim for lim in limits if lim >= claimed]
    limit = above[0] if above else limits[-1]
    revision = (wo.value("revision_ref") or "None").strip().lower() not in ("none", "", "nil", "-")
    feats.update({
        "n_lines": float(len(inv.lines)),
        "log_claimed": math.log10(max(claimed, 1.0)),
        "amount_ratio": claimed / supported if supported else math.nan,
        "calc_delta": calc_delta,
        "abs_calc_delta_log": math.log10(1 + abs(calc_delta)),
        "rate_ratio_max": max(rate_r, default=math.nan),
        "qty_ratio_max": max(qty_r, default=math.nan),
        "qty_diff_max": max(qty_d, default=math.nan),
        "tax_pct_delta": inv_tax - wo_tax,
        "gst_line_missing": float(wo_tax > 0 and "tax" not in inv.totals),
        "market_rate_ratio_max": max(mkt, default=math.nan),
        "billed_market_ratio_max": max(bmkt, default=math.nan),
        "vendor_zscore": (math.log10(max(claimed, 1.0)) - vmean) / (max(vsd, 0.05) + 1e-6),
        "qty_zscore_max": max(qz, default=math.nan),
        "limit_ratio": claimed / limit,
        "is_near_threshold": float(any(band[0] <= claimed / lim <= band[1] for lim in limits)),
        "has_revision": float(revision),
        "supplement_present": float(supp is not None),
    })
    return feats
