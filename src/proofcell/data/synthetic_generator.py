"""Synthetic Financial Audit Suite v2 (Blueprint Phase 2 §3).

Generates linked, multi-line evidence for three-way matching:
    work_order.pdf  +  measurement.xlsx  +  invoice.pdf  (+ supplement.pdf for rate revisions)
plus an ERP history ledger, vendor-grouped splits and a label file kept away from features.

Scenario mix (500 cases, 250 negative / 250 positive as in the blueprint):
  negatives      clean 175, revised_rate 75 (valid revision = negative control)
  calculation    quantity_mismatch, rate_inflation, total_error, missing_tax   (30 each)
  documentation  duplicate_id 30, missing_supplement 10
  behavioural    near_threshold, rate_spike, quantity_spike (30 each) - arithmetic is
                 internally consistent, so only statistical models can see them.

All organisations, people, projects and figures are fictional. Output is byte-reproducible
for a given seed (ReportLab invariant mode, fixed ZIP timestamps for XLSX).
"""

from __future__ import annotations

import csv
import json
import math
import shutil
import zipfile
from dataclasses import dataclass, field
from datetime import date, timedelta
from decimal import Decimal
from pathlib import Path
from random import Random

from faker import Faker
from openpyxl import Workbook
from openpyxl.styles import Font, PatternFill
from reportlab.lib import colors
from reportlab.lib.pagesizes import A4
from reportlab.lib.styles import ParagraphStyle
from reportlab.lib.units import mm
from reportlab.platypus import Paragraph, SimpleDocTemplate, Spacer, Table, TableStyle

from proofcell.core.money import format_inr, paise
from proofcell.data.splits import group_split

ITEMS: list[tuple[str, str, str, int]] = [
    ("EXC", "Excavation in ordinary soil", "m3", 800),
    ("FIL", "Earth filling and compaction", "m3", 450),
    ("GSB", "Granular sub-base (gravel)", "m3", 1650),
    ("PCC", "PCC M15 concrete", "m3", 5200),
    ("RCC", "RCC M25 concrete", "m3", 7400),
    ("STL", "Reinforcement steel Fe500", "kg", 78),
    ("BRK", "Brick masonry in CM 1:6", "m3", 6100),
    ("PLS", "Cement plaster 12 mm", "m2", 310),
    ("SHT", "Shuttering and formwork", "m2", 520),
    ("ATT", "Anti-termite treatment", "m2", 65),
]
ITEM_BY_CODE = {code: (desc, unit, rate) for code, desc, unit, rate in ITEMS}
TYPICAL_QTY = {"m3": 260.0, "m2": 1400.0, "kg": 9000.0}

BASE_MIX = {
    "clean": 175, "revised_rate": 75,
    "quantity_mismatch": 30, "rate_inflation": 30, "total_error": 30, "missing_tax": 30,
    "duplicate_id": 30, "missing_supplement": 10,
    "near_threshold": 30, "rate_spike": 30, "quantity_spike": 30,
}
CATEGORY = {
    "clean": "none", "revised_rate": "none",
    "quantity_mismatch": "calculation_discrepancy", "rate_inflation": "calculation_discrepancy",
    "total_error": "calculation_discrepancy", "missing_tax": "calculation_discrepancy",
    "duplicate_id": "documentation_issue", "missing_supplement": "documentation_issue",
    "near_threshold": "suspected_anomaly", "rate_spike": "suspected_anomaly", "quantity_spike": "suspected_anomaly",
}
ACCENTS = [colors.HexColor("#0B6E63"), colors.HexColor("#2F4A8C"), colors.HexColor("#7A3B21")]
INVOICE_HEADERS = [
    ["S.No", "Item code", "Description", "Unit", "Quantity", "Rate (INR)", "Amount (INR)"],
    ["S.No", "Item code", "Description", "Unit", "Qty", "Unit rate (INR)", "Line total (INR)"],
    ["Sl.", "Code", "Item description", "Unit", "Billed qty", "Rate (INR)", "Amount (INR)"],
]


@dataclass
class Vendor:
    code: str
    name: str
    items: list[str]
    rate_factor: float
    scale: dict[str, float]
    tax_pct: int


@dataclass
class Line:
    code: str
    approved_rate: Decimal
    mb_qty: Decimal
    billed_qty: Decimal
    billed_rate: Decimal
    revised_rate: Decimal | None = None
    amount: Decimal = Decimal(0)


@dataclass
class Case:
    case_id: str
    vendor: Vendor
    split: str
    scenario: str
    lines: list[Line] = field(default_factory=list)
    wo_tax: int = 0
    inv_tax: int | None = 0
    invoice_no: str = ""
    roundoff: Decimal = Decimal(0)
    total_error: Decimal = Decimal(0)
    error_on_line: bool = False
    anomalous_line: int | None = None
    has_revision: bool = False
    supplement_present: bool = False
    dates: dict[str, date] = field(default_factory=dict)


def _q2(value: float) -> Decimal:
    return paise(Decimal(str(round(value, 2))))


def _scenario_pool(n_cases: int) -> dict[str, int]:
    counts = {k: math.floor(v * n_cases / 500) for k, v in BASE_MIX.items()}
    for must in ("quantity_mismatch", "revised_rate", "duplicate_id"):
        counts[must] = max(counts[must], 1)
    counts["clean"] += n_cases - sum(counts.values())
    if counts["clean"] < 0:
        raise ValueError("Suite too small for the scenario mix")
    return counts


def _stratified_plan(pool: dict[str, int], slot_split: list[str], anchors: list[str], per_vendor: int,
                     rng: Random) -> list[str]:
    """Spread every scenario over train/val/test in proportion to split size, then shuffle
    within each split. Duplicates are kept off a vendor's first slot (they need history)."""
    free = {s: [i for i, sp in enumerate(slot_split) if sp == s and i >= len(anchors)] for s in ("train", "val", "test")}
    total = sum(len(v) for v in free.values())
    quota = {s: {k: n * len(free[s]) // total for k, n in pool.items()} for s in free}
    left = {k: n - sum(quota[s][k] for s in free) for k, n in pool.items()}
    room = {s: len(free[s]) - sum(quota[s].values()) for s in free}
    for k in sorted(left, key=lambda k: -left[k]):
        for _ in range(left[k]):
            s = max(room, key=lambda s: (room[s], rng.random()))
            quota[s][k] += 1
            room[s] -= 1
    plan = list(anchors) + [""] * (len(slot_split) - len(anchors))
    for s, slots in free.items():
        bag = [k for k, n in quota[s].items() for _ in range(n)]
        rng.shuffle(bag)
        for i, k in zip(slots, bag, strict=True):
            plan[i] = k
        for i in slots:
            if plan[i] == "duplicate_id" and i % per_vendor == 0:
                j = next(j for j in slots if j % per_vendor and plan[j] != "duplicate_id")
                plan[i], plan[j] = plan[j], plan[i]
    return plan


def _make_vendors(n: int, rng: Random, fake: Faker) -> list[Vendor]:
    vendors = []
    for v in range(1, n + 1):
        codes = rng.sample([c for c, *_ in ITEMS], rng.randint(2, 4))
        if v == 1 and "EXC" not in codes:
            codes[0] = "EXC"
        scale = {c: TYPICAL_QTY[ITEM_BY_CODE[c][1]] * rng.lognormvariate(0, 0.5) for c in codes}
        vendors.append(Vendor(
            code=f"SUP-{v:03d}", name=f"{fake.last_name()} {rng.choice(['Infra', 'Constructions', 'Builders', 'Earthmovers', 'Projects'])} (Fictional)",
            items=codes, rate_factor=min(1.12, max(0.88, rng.gauss(1.0, 0.06))), scale=scale,
            tax_pct=rng.choices([0, 12, 18], weights=[2, 4, 4])[0],
        ))
    return vendors


def _erp_history(vendors: list[Vendor], cfg_min: int, cfg_max: int, rng: Random) -> list[dict]:
    rows = []
    for vendor in vendors:
        for k in range(rng.randint(cfg_min, cfg_max)):
            when = date(2023, 1, 1) + timedelta(days=rng.randint(0, 1090))
            chosen = rng.sample(vendor.items, rng.randint(1, min(3, len(vendor.items))))
            lines = []
            for code in chosen:
                desc, unit, market = ITEM_BY_CODE[code]
                qty = _q2(vendor.scale[code] * rng.lognormvariate(0, 0.35))
                rate = _q2(round(market * vendor.rate_factor * rng.gauss(1.0, 0.03)))
                lines.append((code, desc, unit, qty, rate, paise(qty * rate)))
            subtotal = sum((x[-1] for x in lines), Decimal(0))
            total = paise(subtotal * (100 + vendor.tax_pct) / 100)
            for code, desc, unit, qty, rate, amount in lines:
                rows.append({
                    "erp_invoice_id": f"ERP-{vendor.code[4:]}-{k + 1:03d}", "vendor_code": vendor.code,
                    "invoice_date": when.isoformat(), "item_code": code, "item": desc, "unit": unit,
                    "quantity": str(qty), "rate_inr": str(rate), "amount_inr": str(amount),
                    "tax_pct": vendor.tax_pct, "invoice_total_inr": str(total),
                })
    return rows


def _totals(case: Case) -> tuple[Decimal, Decimal, Decimal]:
    subtotal = sum((ln.amount for ln in case.lines), Decimal(0))
    tax = paise(subtotal * (case.inv_tax or 0) / 100)
    total = subtotal + tax + case.roundoff + case.total_error
    return subtotal, tax, total


def _build_case(case: Case, rng: Random, limits: list[int], history_of_vendor: list[Case]) -> None:
    vendor, sc = case.vendor, case.scenario
    k = rng.choice([1, 2, 2, 3, 3, 4])
    codes = rng.sample(vendor.items, min(k, len(vendor.items)))
    case.wo_tax = vendor.tax_pct if sc != "missing_tax" else rng.choice([12, 18])
    for code in codes:
        _, _unit, market = ITEM_BY_CODE[code]
        rate = _q2(round(market * vendor.rate_factor * rng.gauss(1.0, 0.03)))
        qty = _q2(vendor.scale[code] * rng.lognormvariate(0, 0.35))
        case.lines.append(Line(code, rate, qty, qty, rate))
    j = rng.randrange(len(case.lines))
    target = case.lines[j]
    if sc in ("revised_rate", "missing_supplement"):
        target.revised_rate = _q2(round(float(target.approved_rate) * rng.uniform(1.05, 1.20)))
        target.billed_rate = target.revised_rate
        case.has_revision = True
        case.supplement_present = sc == "revised_rate"
    elif sc == "quantity_mismatch":
        target.billed_qty = _q2(float(target.mb_qty) * rng.uniform(1.04, 1.25))
    elif sc == "rate_inflation":
        target.billed_rate = _q2(round(float(target.approved_rate) * rng.uniform(1.03, 1.15)))
    elif sc == "rate_spike":
        target.approved_rate = target.billed_rate = _q2(round(ITEM_BY_CODE[target.code][2] * rng.uniform(1.35, 1.75)))
    elif sc == "quantity_spike":
        target.mb_qty = target.billed_qty = _q2(vendor.scale[target.code] * rng.uniform(3.5, 6.0))
    case.anomalous_line = j if sc not in ("clean", "duplicate_id", "total_error", "missing_tax") else None
    case.inv_tax = case.wo_tax
    if sc == "missing_tax":
        case.inv_tax = 0 if rng.random() < 0.5 else (18 if case.wo_tax == 12 else 12)
    for ln in case.lines:
        ln.amount = paise(ln.billed_qty * ln.billed_rate)
    if sc == "near_threshold":
        _fit_near_threshold(case, rng, limits)
    if sc == "total_error":
        delta = Decimal(rng.choice([120, 350, 1000, 2500, 5000]))
        if rng.random() < 0.5:
            case.lines[j].amount += delta
            case.error_on_line, case.anomalous_line = True, j
        else:
            case.total_error = delta
    if rng.random() < 0.3:  # benign rupee round-off, must NOT be flagged (tolerance test)
        _, _, total = _totals(case)
        case.roundoff = total.quantize(Decimal(1), rounding="ROUND_HALF_UP") - total
    if sc == "duplicate_id" and history_of_vendor:
        case.invoice_no = rng.choice(history_of_vendor).invoice_no


def _fit_near_threshold(case: Case, rng: Random, limits: list[int]) -> None:
    """Resize the largest line so the invoice lands just under an approval limit (split billing)."""
    factor = Decimal(100 + (case.inv_tax or 0)) / 100
    for attempt in range(2):
        if attempt:  # other lines alone exceed every limit: bill the single largest line only
            case.lines = [max(case.lines, key=lambda x: x.amount)]
        big = max(range(len(case.lines)), key=lambda i: case.lines[i].amount)
        ln = case.lines[big]
        others = sum((x.amount for i, x in enumerate(case.lines) if i != big), Decimal(0))
        for limit in limits:
            goal = Decimal(str(limit * rng.uniform(0.955, 0.998)))
            qty = (goal / factor - others) / ln.billed_rate
            if qty > 1:
                ln.mb_qty = ln.billed_qty = paise(qty)
                ln.amount = paise(ln.billed_qty * ln.billed_rate)
                case.anomalous_line = big
                return
    raise RuntimeError("Could not place near-threshold invoice")


def _expected(case: Case) -> Decimal:
    supported = Decimal(0)
    for ln in case.lines:
        rate = ln.revised_rate if (ln.revised_rate is not None and case.supplement_present) else ln.approved_rate
        supported += paise(ln.mb_qty * rate)
    return paise(supported * (100 + case.wo_tax) / 100)


# ----------------------------------------------------------------------------- rendering

def _fmt_qty(q: Decimal) -> str:
    return format_inr(q)


def _pdf(path: Path, title: str, header: list[list[str]], table: list[list[str]], totals: list[list[str]],
         notes: list[str], style: int) -> None:
    accent = ACCENTS[style]
    banner = ParagraphStyle("b", fontName="Helvetica-Bold", fontSize=8, textColor=accent)
    title_style = ParagraphStyle("t", fontName="Helvetica-Bold", fontSize=18 + style, leading=24, spaceAfter=4)
    note_style = ParagraphStyle("n", fontName="Helvetica", fontSize=8, textColor=colors.HexColor("#444444"))
    grid = [("GRID", (0, 0), (-1, -1), 0.5, colors.HexColor("#8A9A9D")),
            ("FONTNAME", (0, 0), (-1, -1), "Helvetica"), ("FONTSIZE", (0, 0), (-1, -1), 9),
            ("VALIGN", (0, 0), (-1, -1), "MIDDLE")]
    kv = Table(header, colWidths=[52 * mm, 110 * mm])
    kv.setStyle(TableStyle([*grid, ("FONTNAME", (0, 0), (0, -1), "Helvetica-Bold"),
                            ("BACKGROUND", (0, 0), (0, -1), colors.HexColor("#EEF3F3"))]))
    story = [Paragraph("PROOFCELL SYNTHETIC SUITE - FICTIONAL TRAINING DOCUMENT - NOT A REAL TRANSACTION", banner),
             Spacer(1, 4 * mm), Paragraph(title, title_style), kv, Spacer(1, 6 * mm)]
    if table:
        widths = [10 * mm, 16 * mm, 50 * mm, 11 * mm, 24 * mm, 24 * mm, 29 * mm][: len(table[0])]
        if len(table[0]) == 6:
            widths = [10 * mm, 18 * mm, 58 * mm, 14 * mm, 31 * mm, 31 * mm]
        items = Table(table, colWidths=widths, repeatRows=1)
        items.setStyle(TableStyle([*grid, ("BACKGROUND", (0, 0), (-1, 0), accent),
                                   ("TEXTCOLOR", (0, 0), (-1, 0), colors.white),
                                   ("FONTNAME", (0, 0), (-1, 0), "Helvetica-Bold"),
                                   ("ALIGN", (4, 1), (-1, -1), "RIGHT")]))
        story += [items, Spacer(1, 5 * mm)]
    if totals:
        tot = Table(totals, colWidths=[60 * mm, 40 * mm], hAlign="RIGHT")
        tot.setStyle(TableStyle([*grid, ("ALIGN", (1, 0), (1, -1), "RIGHT"),
                                 ("FONTNAME", (0, -1), (-1, -1), "Helvetica-Bold")]))
        story += [tot, Spacer(1, 6 * mm)]
    story += [Paragraph(n, note_style) for n in notes]
    SimpleDocTemplate(str(path), pagesize=A4, leftMargin=18 * mm, rightMargin=18 * mm, topMargin=15 * mm,
                      bottomMargin=15 * mm, title=title, author="ProofCell synthetic generator",
                      invariant=1).build(story)


def _render_case(case: Case, folder: Path, style: int, fake: Faker, project: str) -> None:
    v, d = case.vendor, case.dates
    wo_no = f"WO-2026-{case.case_id[3:]}"
    mb_no = f"MB-2026-{case.case_id[3:]}"
    revision = "R1" if case.has_revision else "None"
    _pdf(folder / "work_order.pdf", "WORK ORDER",
         [["Work order no.", wo_no], ["Date", d["wo"].strftime("%d-%m-%Y")], ["Supplier", v.name],
          ["Supplier code", v.code], ["Project", project], ["GST rate (%)", str(case.wo_tax)],
          ["Rate revision ref.", revision], ["Issued by", f"Executive Engineer, Division {1 + int(case.case_id[3:]) % 9}"]],
         [["S.No", "Item code", "Description", "Unit", "Approved rate (INR)", "Est. quantity"]]
         + [[str(i + 1), ln.code, ITEM_BY_CODE[ln.code][0], ITEM_BY_CODE[ln.code][1], format_inr(ln.approved_rate),
             _fmt_qty(_q2(round(float(ln.mb_qty), -1) or 10))] for i, ln in enumerate(case.lines)],
         [], ["Rates exclude GST. Payment only against certified measurements.",
              "Synthetic exercise only. No payment is authorised."], style)
    if case.supplement_present:
        _pdf(folder / "supplement.pdf", "RATE REVISION AGREEMENT",
             [["Supplement no.", "R1"], ["Work order ref.", wo_no], ["Date", d["supp"].strftime("%d-%m-%Y")],
              ["Supplier", v.name], ["Supplier code", v.code]],
             [["S.No", "Item code", "Description", "Unit", "Original rate (INR)", "Revised rate (INR)"]]
             + [[str(i + 1), ln.code, ITEM_BY_CODE[ln.code][0], ITEM_BY_CODE[ln.code][1], format_inr(ln.approved_rate),
                 format_inr(ln.revised_rate)] for i, ln in enumerate(case.lines) if ln.revised_rate is not None],
             [], ["Revised rates apply to measurements recorded after the supplement date.",
                  "Synthetic exercise only."], style)
    subtotal, tax, total = _totals(case)
    totals = [["Sub-total", format_inr(subtotal)]]
    if case.inv_tax:
        totals.append([f"GST @ {case.inv_tax}%", format_inr(tax)])
    if case.roundoff:
        totals.append(["Round off", format_inr(case.roundoff)])
    totals.append(["Total payable (INR)", format_inr(total)])
    head = INVOICE_HEADERS[style]
    _pdf(folder / "invoice.pdf", "TAX INVOICE",
         [["Invoice no.", case.invoice_no], ["Invoice date", d["inv"].strftime("%d-%m-%Y")], ["Supplier", v.name],
          ["Supplier code", v.code], ["Work order ref.", wo_no], ["Measurement book ref.", mb_no]],
         [head] + [[str(i + 1), ln.code, ITEM_BY_CODE[ln.code][0], ITEM_BY_CODE[ln.code][1], _fmt_qty(ln.billed_qty),
                    format_inr(ln.billed_rate), format_inr(ln.amount)] for i, ln in enumerate(case.lines)],
         totals, ["Certified that the particulars given above are true (fictional).",
                  "Synthetic exercise only. No payment is authorised."], style)
    _xlsx(folder / "measurement.xlsx", case, wo_no, mb_no, fake)


def _xlsx(path: Path, case: Case, wo_no: str, mb_no: str, fake: Faker) -> None:
    book = Workbook()
    sheet = book.active
    sheet.title = "Measurements"
    sheet.append(["MEASUREMENT BOOK (FICTIONAL TRAINING DATA)"])
    sheet.append(["MB no.", mb_no])
    sheet.append(["Work order ref.", wo_no])
    sheet.append(["Supplier code", case.vendor.code, "Supplier", case.vendor.name])
    sheet.append([])
    header = ["S.No", "Item code", "Description", "Unit", "Measured quantity", "Measurement date", "Measured by"]
    sheet.append(header)
    measurer = f"{fake.first_name()} {fake.last_name()} (fictional)"
    for i, ln in enumerate(case.lines):
        sheet.append([i + 1, ln.code, ITEM_BY_CODE[ln.code][0], ITEM_BY_CODE[ln.code][1], float(ln.mb_qty),
                      case.dates["mb"].strftime("%d-%m-%Y"), measurer])
    for cell in sheet[6]:
        cell.font = Font(color="FFFFFF", bold=True)
        cell.fill = PatternFill("solid", fgColor="174D59")
    sheet["A1"].font = Font(bold=True, size=13)
    for col, width in zip("ABCDEFG", [8, 11, 32, 7, 19, 18, 30], strict=True):
        sheet.column_dimensions[col].width = width
    for row in sheet.iter_rows(min_row=7, min_col=5, max_col=5):
        row[0].number_format = "#,##0.00"
    book.save(path)
    _freeze_zip_times(path)


def _freeze_zip_times(path: Path) -> None:
    """openpyxl stamps the wall clock into the ZIP; rewrite with a fixed time for stable hashes."""
    tmp = path.with_suffix(".tmp")
    with zipfile.ZipFile(path) as src, zipfile.ZipFile(tmp, "w", zipfile.ZIP_DEFLATED) as dst:
        for info in src.infolist():
            data = src.read(info.filename)
            if info.filename == "docProps/core.xml":
                data = _fix_core_dates(data)
            dst.writestr(zipfile.ZipInfo(info.filename, date_time=(2026, 1, 1, 0, 0, 0)), data, zipfile.ZIP_DEFLATED)
    tmp.replace(path)


def _fix_core_dates(xml: bytes) -> bytes:
    import re

    return re.sub(rb"(<dcterms:(?:created|modified)[^>]*>)[^<]*(<)", rb"\g<1>2026-01-01T00:00:00Z\g<2>", xml)


# ----------------------------------------------------------------------------- driver

def generate(root: Path, seed: int = 42, n_vendors: int = 100, cases_per_vendor: int = 5,
             split_ratios: tuple[float, float, float] = (0.70, 0.15, 0.15),
             erp_min: int = 18, erp_max: int = 30, overwrite: bool = False) -> dict:
    """Create the suite under `root`. Refuses to touch an existing suite unless overwrite=True."""
    if root.exists():
        if not overwrite:
            raise FileExistsError(f"{root} exists; pass overwrite=True to regenerate")
        shutil.rmtree(root)
    (root / "cases").mkdir(parents=True)
    rng = Random(seed)
    fake = Faker("en_IN")
    fake.seed_instance(seed)
    vendors = _make_vendors(n_vendors, rng, fake)
    splits = group_split([v.code for v in vendors], split_ratios, seed, force_train=["SUP-001"])
    n_cases = n_vendors * cases_per_vendor
    pool = _scenario_pool(n_cases)
    anchors = ["quantity_mismatch", "revised_rate", "duplicate_id"]
    for anchor in anchors:
        pool[anchor] -= 1
    plan = _stratified_plan(pool, [splits[vendors[i // cases_per_vendor].code] for i in range(n_cases)],
                            anchors, cases_per_vendor, rng)
    limits = [500_000, 1_000_000, 2_500_000]
    projects = [f"{fake.city()} {kind} (fictional)" for kind in
                ("ring road widening", "storm-water drain", "hostel block", "bridge approach", "school annexe")]
    cases: list[Case] = []
    labels, split_rows = [], []
    for idx, scenario in enumerate(plan, start=1):
        vendor = vendors[(idx - 1) // cases_per_vendor]
        case = Case(f"PC-{idx:04d}", vendor, splits[vendor.code], scenario)
        case.invoice_no = f"INV-2026-{idx:04d}"
        start = date(2026, 1, 5) + timedelta(days=rng.randint(0, 200))
        case.dates = {"wo": start, "supp": start + timedelta(days=rng.randint(5, 15)),
                      "mb": start + timedelta(days=rng.randint(20, 60))}
        case.dates["inv"] = case.dates["mb"] + timedelta(days=rng.randint(3, 15))
        history = [c for c in cases if c.vendor is vendor]
        if idx in (1, 2):  # blueprint anchor: Excavation 800/m3, MB 1,250 m3
            case.wo_tax = case.inv_tax = 0
            line = Line("EXC", Decimal("800.00"), Decimal("1250.00"), Decimal("1250.00"), Decimal("800.00"))
            if idx == 1:
                line.billed_qty = Decimal("1500.00")
                case.anomalous_line = 0
            else:
                line.revised_rate = line.billed_rate = Decimal("960.00")
                case.has_revision = case.supplement_present = True
            line.amount = paise(line.billed_qty * line.billed_rate)
            case.lines = [line]
        else:
            _build_case(case, rng, limits, history)
            if idx == 3:
                case.invoice_no = cases[0].invoice_no
        folder = root / "cases" / case.case_id
        folder.mkdir()
        _render_case(case, folder, rng.randrange(3), fake, rng.choice(projects))
        cases.append(case)
        _, _, claimed = _totals(case)
        expected = _expected(case)
        labels.append({
            "case_id": case.case_id, "vendor": vendor.code, "split": case.split, "scenario": scenario,
            "flag": scenario not in ("clean", "revised_rate"), "category": CATEGORY[scenario],
            "detectable_by": {"none": "none", "suspected_anomaly": "ml"}.get(CATEGORY[scenario], "rules"),
            "expected_inr": f"{expected:.2f}", "claimed_inr": f"{claimed:.2f}",
            "difference_inr": f"{claimed - expected:.2f}", "anomalous_line": case.anomalous_line,
            "n_lines": len(case.lines), "has_supplement": case.supplement_present,
        })
        split_rows.append((case.case_id, vendor.code, case.split))
    with (root / "splits.csv").open("w", newline="", encoding="utf-8") as f:
        writer = csv.writer(f)
        writer.writerow(["case_id", "vendor", "split"])
        writer.writerows(split_rows)
    (root / "labels.jsonl").write_text("".join(json.dumps(x) + "\n" for x in labels), encoding="utf-8")
    erp = _erp_history(vendors, erp_min, erp_max, rng)
    with (root / "erp_history.csv").open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=list(erp[0]))
        writer.writeheader()
        writer.writerows(erp)
    catalogue = [{"item_code": c, "description": d, "unit": u, "reference_rate_inr": r} for c, d, u, r in ITEMS]
    manifest = {"generator": "proofcell.synthetic_generator v2", "seed": seed, "n_vendors": n_vendors,
                "cases": n_cases, "scenario_counts": {s: plan.count(s) for s in BASE_MIX},
                "approval_limits_inr": limits, "item_catalogue": catalogue, "erp_rows": len(erp)}
    (root / "manifest.json").write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    return manifest
