"""Deterministic three-way matching (Work Order <-> Measurement Book <-> Invoice).

Outcome per case:
  MATCH   - consistent under these rules (never an authorisation to pay)
  REVIEW  - with a category: CONFIRMED_CALCULATION_DISCREPANCY or POSSIBLE_DOCUMENTATION_ISSUE
  ABSTAIN - required evidence missing, unreadable or contradictory; the list says what is needed

All arithmetic is Decimal and every computation is written to `calculations` as an
{operation, operands, result} trace - the same contract the Phase 7 math sandbox will expose.

Evidence-integrity gate (scanned invoices): a failed check is asserted only if its OCR evidence is
trustworthy, i.e. every number agrees between two independent recognisers, the row is internally
consistent, and the line set is complete (S.No 1..n). Otherwise the check moves to
`Finding.unverified`. If nothing trustworthy remains, the case ABSTAINs (category
UNVERIFIED_OCR_READING) and names the exact value and location a person should look at.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from decimal import Decimal

from rapidfuzz.distance import Levenshtein

from proofcell.core.money import calc, paise
from proofcell.ingestion.forms import AuditDocument, Evidence, LineItem
from proofcell.ingestion.normalize import clean_text

CALC_REASONS = {"quantity_mismatch", "rate_mismatch", "line_arithmetic", "subtotal_arithmetic", "tax_rate_mismatch",
                "tax_missing", "tax_arithmetic", "total_arithmetic", "amount_differs_from_supported", "roundoff_excessive"}
DOC_REASONS = {"duplicate_invoice_id", "duplicate_document_hash", "missing_referenced_supplement",
               "unreferenced_supplement", "item_not_in_work_order", "item_not_measured"}
ROW_REASONS = {"quantity_mismatch", "rate_mismatch", "line_arithmetic"}


@dataclass
class Finding:
    case_id: str
    status: str = "ABSTAIN"
    category: str = "NONE"
    reasons: list[dict] = field(default_factory=list)
    missing: list[str] = field(default_factory=list)
    calculations: list[dict] = field(default_factory=list)
    supported_inr: str | None = None
    claimed_inr: str | None = None
    difference_inr: str | None = None
    lines: list[dict] = field(default_factory=list)
    earlier_case: str | None = None
    unverified: list[dict] = field(default_factory=list)  # checks that failed only on unconfirmed OCR values

    @property
    def codes(self) -> list[str]:
        return [r["code"] for r in self.reasons]

    def to_dict(self) -> dict:
        return {k: v for k, v in self.__dict__.items()}


class RuleAuditor:
    def __init__(self, amount_tol: Decimal = Decimal("1.00"), qty_tol: Decimal = Decimal("0.01")):
        self.amount_tol = Decimal(str(amount_tol))
        self.qty_tol = Decimal(str(qty_tol))
        self.history: dict[tuple[str, str], str] = {}
        self.hashes: dict[str, str] = {}

    @staticmethod
    def invoice_key(supplier_code: str | None, invoice_no: str | None) -> tuple[str, str]:
        """Identity of an invoice for duplicate detection: one supplier must not reuse an invoice number."""
        return (supplier_code or "").upper(), clean_text(invoice_no or "").upper()

    def remember(self, case_id: str, supplier_code: str | None, invoice_no: str | None, sha256: str | None) -> None:
        """Record an invoice processed earlier in the stream, without auditing it again.

        A single-case audit replays the earlier invoices through this method so that it starts from the
        same duplicate memory as the full, case-ordered run (`anomaly.dataset.replay_invoice_history`).
        """
        key = self.invoice_key(supplier_code, invoice_no)
        if key[1]:
            self.history.setdefault(key, case_id)
        if sha256:
            self.hashes.setdefault(sha256, case_id)

    def _calc(self, f: Finding, op: str, operands: list, label: str) -> Decimal:
        result = calc(op, operands)
        f.calculations.append({"label": label, "operation": op, "operands": [str(o) for o in operands],
                               "result": str(result)})
        return result

    @staticmethod
    def _reason(f: Finding, code: str, detail: str, *evidence: Evidence | None, item: str | None = None) -> None:
        f.reasons.append({"code": code, "detail": detail, "item": item,
                          "evidence": [e.ref() for e in evidence if e is not None]})

    @staticmethod
    def _weakness(r: dict, inv: AuditDocument, suspect_rows: set[str], schedule: dict) -> str | None:
        """Why a failed check cannot be asserted from this (OCR) evidence, or None if it can."""
        if r["code"] in CALC_REASONS and any(e.get("verified") is False for e in r["evidence"]):
            return "a value was not confirmed by the second OCR reader"
        if r.get("item") in suspect_rows and r["code"] in ROW_REASONS:
            return f"row {r['item']} is internally inconsistent on the scan (likely a mis-split OCR row)"
        line_dependent = {"subtotal_arithmetic"} | ({"tax_arithmetic", "total_arithmetic"}
                                                     if "subtotal" not in inv.totals else set())
        if r["code"] in line_dependent and (not inv.lines_complete or suspect_rows):
            return "not every invoice line could be read with certainty"
        if (r["code"] in {"item_not_in_work_order", "item_not_measured"} and r.get("item")
                and any(Levenshtein.distance(r["item"], c) <= 1 for c in schedule if c != r["item"])):
            return f"OCR'd item code {r['item']} is one character away from a scheduled code"
        return None

    def audit(self, case_id: str, docs: dict[str, AuditDocument], errors: dict[str, str] | None = None) -> Finding:
        f = Finding(case_id)
        errors = errors or {}
        wo, mb, inv, supp = (docs.get(k) for k in ("work_order", "measurement_book", "invoice", "supplement"))
        for role, doc in (("work_order", wo), ("measurement_book", mb), ("invoice", inv)):
            if doc is None:
                f.missing.append(f"{role}: {errors.get(role, 'not provided')}")
            elif not doc.lines:
                f.missing.append(f"{role}: no line items could be read")
        if inv is not None and "total" not in inv.totals:
            f.missing.append("invoice: total payable not readable")
        if f.missing:
            return f
        assert wo and mb and inv
        # ---- identity: all documents must describe the same work order and supplier
        ids = {"wo_no": [d.value("wo_no") for d in (wo, mb, inv)],
               "supplier_code": [d.value("supplier_code") for d in (wo, mb, inv)]}
        for key, values in ids.items():
            if None in values or len({v.upper() for v in values if v}) != 1:
                f.missing.append(f"consistent {key} across documents (found {values})")
        if f.missing:
            return f
        # ---- duplicates (history across the audited stream)
        key = self.invoice_key(inv.value("supplier_code"), inv.value("invoice_no"))
        if key[1]:
            earlier = self.history.setdefault(key, case_id)
            if earlier != case_id:
                f.earlier_case = earlier
                self._reason(f, "duplicate_invoice_id", f"Invoice {key[1]} already used by {earlier}",
                             inv.header.get("invoice_no"))
        earlier_hash = self.hashes.setdefault(inv.sha256, case_id)
        if earlier_hash != case_id:
            self._reason(f, "duplicate_document_hash", f"Byte-identical invoice already seen in {earlier_hash}")
        # ---- rate schedule, including the conditional search for a rate-revision supplement
        schedule = {ln.code: ln for ln in wo.lines}
        revised: dict[str, LineItem] = {}
        revision_ref = (wo.value("revision_ref") or "None").strip()
        if revision_ref.lower() not in ("none", "", "nil", "-"):
            if supp is None:
                self._reason(f, "missing_referenced_supplement",
                             f"Work order references revision {revision_ref} but no supplement was provided",
                             wo.header.get("revision_ref"))
            elif (supp.value("supplement_no") or "").upper() != revision_ref.upper() or \
                    (supp.value("wo_no") or "").upper() != wo.value("wo_no").upper():
                self._reason(f, "missing_referenced_supplement", "Supplement does not match the referenced revision",
                             supp.header.get("supplement_no"))
            else:
                revised = {ln.code: ln for ln in supp.lines}
        elif supp is not None:
            self._reason(f, "unreferenced_supplement", "Supplement provided but the work order references no revision",
                         supp.header.get("supplement_no"))
        measured: dict[str, LineItem] = {ln.code: ln for ln in mb.lines}
        wo_tax = wo.tax_pct or Decimal(0)
        inv_tax = inv.tax_pct if inv.tax_pct is not None else Decimal(0)
        try:
            self._lines(f, inv, schedule, revised, measured)
            self._totals(f, inv, wo, wo_tax, inv_tax, schedule, revised, measured)
        except (ValueError, ArithmeticError) as exc:
            f.missing.append(f"readable numeric value ({exc})")
            f.reasons.clear()
            return f
        # ---- evidence-integrity gate (OCR only): a failed check is asserted only when the scan
        # evidence behind it is trustworthy. An OCR misread must never accuse a vendor.
        if any(ev.source == "ocr" for ln in inv.lines for ev in ln.fields.values()):
            suspect = {r["item"] for r in f.reasons if r["code"] == "line_arithmetic" and r.get("item")}
            kept = []
            for r in f.reasons:
                why = self._weakness(r, inv, suspect, schedule)
                if why:
                    f.unverified.append({**r, "why_unverified": why})
                else:
                    kept.append(r)
            f.reasons = kept
            total_ev = inv.totals.get("total")
            if total_ev is not None and not total_ev.verified:  # never display a misread amount as 'claimed'
                f.claimed_inr = f.difference_inr = None
            if f.unverified and not kept:
                seen = set()
                for r in f.unverified:
                    weak_values = [e for e in r["evidence"] if e.get("verified") is False]
                    for e in weak_values:
                        tag = (e["text"], str(e.get("bbox")))
                        if tag not in seen:
                            seen.add(tag)
                            f.missing.append(f"confirmation of the scanned value '{e['text']}' (second reader: "
                                             f"'{e.get('second_reading')}') on page {e['page']} at {e.get('bbox')}, "
                                             f"needed for {r['code']}")
                    if not weak_values and r["why_unverified"] not in seen:
                        seen.add(r["why_unverified"])
                        f.missing.append(f"manual check of the scan: {r['why_unverified']} ({r['code']})")
                f.status, f.category = "ABSTAIN", "UNVERIFIED_OCR_READING"
                return f
        codes = set(f.codes)
        calc_codes = codes & CALC_REASONS
        doc_codes = codes & DOC_REASONS
        explained = {"rate_mismatch", "amount_differs_from_supported"}
        if not codes:
            f.status, f.category = "MATCH", "NONE"
        elif calc_codes and not ("missing_referenced_supplement" in doc_codes and calc_codes <= explained):
            f.status, f.category = "REVIEW", "CONFIRMED_CALCULATION_DISCREPANCY"
        else:
            f.status, f.category = "REVIEW", "POSSIBLE_DOCUMENTATION_ISSUE"
        return f

    def _rate(self, code: str, schedule: dict, revised: dict) -> tuple[Decimal, Evidence | None]:
        src = revised.get(code) or schedule[code]
        return src.num("rate"), src.get("rate")

    def _lines(self, f: Finding, inv: AuditDocument, schedule: dict, revised: dict, measured: dict) -> None:
        for ln in inv.lines:
            code = ln.code
            qty, rate, amount = ln.num("qty"), ln.num("rate"), ln.num("amount")
            if None in (qty, rate, amount):
                raise ValueError(f"invoice line {code or '?'} has an unreadable number")
            row = {"item_code": code, "billed_qty": str(qty), "billed_rate": str(rate), "amount": str(amount)}
            if code not in schedule:
                self._reason(f, "item_not_in_work_order", f"Item {code} is not in the work order schedule",
                             ln.get("item_code"), item=code)
                f.lines.append(row)
                continue
            if code not in measured:
                self._reason(f, "item_not_measured", f"Item {code} has no measurement book entry", ln.get("item_code"),
                             item=code)
                f.lines.append(row)
                continue
            supported_rate, rate_ev = self._rate(code, schedule, revised)
            mb_qty = measured[code].num("qty")
            row |= {"measured_qty": str(mb_qty), "supported_rate": str(supported_rate)}
            if abs(qty - mb_qty) > self.qty_tol:
                self._reason(f, "quantity_mismatch", f"{code}: billed {qty} vs measured {mb_qty}",
                             ln.get("qty"), measured[code].get("qty"), item=code)
            if abs(rate - supported_rate) > Decimal("0.005"):
                self._reason(f, "rate_mismatch", f"{code}: billed rate {rate} vs supported {supported_rate}",
                             ln.get("rate"), rate_ev, item=code)
            line_calc = paise(self._calc(f, "multiply", [qty, rate], f"{code} billed qty x rate"))
            if abs(line_calc - amount) > self.amount_tol:
                self._reason(f, "line_arithmetic", f"{code}: {qty} x {rate} = {line_calc}, invoice shows {amount}",
                             ln.get("amount"), ln.get("qty"), ln.get("rate"), item=code)
            f.lines.append(row)

    def _totals(self, f: Finding, inv: AuditDocument, wo: AuditDocument, wo_tax: Decimal, inv_tax: Decimal,
                schedule: dict, revised: dict, measured: dict) -> None:
        tot = inv.totals
        amounts = [ln.num("amount") for ln in inv.lines]
        amount_ev = [ln.get("amount") for ln in inv.lines]
        subtotal = tot["subtotal"].number() if "subtotal" in tot else None
        line_sum = self._calc(f, "add", amounts, "sum of invoice line amounts")
        if subtotal is not None and abs(line_sum - subtotal) > self.amount_tol:
            self._reason(f, "subtotal_arithmetic", f"Lines sum to {line_sum}, sub-total shows {subtotal}", tot["subtotal"],
                         *amount_ev)
        base = subtotal if subtotal is not None else line_sum
        base_ev = [tot["subtotal"]] if subtotal is not None else amount_ev
        if "tax" not in tot and wo_tax > 0:
            self._reason(f, "tax_missing", f"Work order requires GST {wo_tax}% but the invoice has no GST line",
                         wo.header.get("gst_pct"))
        elif inv_tax != wo_tax:
            self._reason(f, "tax_rate_mismatch", f"Invoice GST {inv_tax}% vs work order {wo_tax}%",
                         tot.get("tax"), wo.header.get("gst_pct"))
        tax_amt = tot["tax"].number() if "tax" in tot else Decimal(0)
        tax_calc = paise(self._calc(f, "percent", [base, inv_tax], "GST on sub-total"))
        if abs(tax_calc - tax_amt) > self.amount_tol:
            self._reason(f, "tax_arithmetic", f"GST should be {tax_calc}, invoice shows {tax_amt}", tot.get("tax"),
                         *base_ev)
        roundoff = tot["roundoff"].number() if "roundoff" in tot else Decimal(0)
        if abs(roundoff) > self.amount_tol:
            self._reason(f, "roundoff_excessive", f"Round-off of {roundoff} exceeds tolerance", tot.get("roundoff"))
        claimed = tot["total"].number()
        total_calc = self._calc(f, "add", [base, tax_amt, roundoff], "sub-total + GST + round-off")
        if abs(total_calc - claimed) > self.amount_tol:
            self._reason(f, "total_arithmetic", f"Components add to {total_calc}, total payable shows {claimed}", tot["total"],
                         *base_ev, tot.get("tax"), tot.get("roundoff"))
        supported = Decimal(0)
        for code, m in measured.items():
            if code in schedule:
                rate, _ = self._rate(code, schedule, revised)
                supported += paise(self._calc(f, "multiply", [m.num("qty"), rate], f"{code} measured qty x supported rate"))
        supported = paise(supported + self._calc(f, "percent", [supported, wo_tax], "GST per work order"))
        diff = claimed - supported
        f.supported_inr, f.claimed_inr, f.difference_inr = f"{supported:.2f}", f"{claimed:.2f}", f"{diff:.2f}"
        if abs(diff) > self.amount_tol:
            self._reason(f, "amount_differs_from_supported",
                         f"Claimed {claimed} vs supported {supported} (difference {diff})", tot["total"])
