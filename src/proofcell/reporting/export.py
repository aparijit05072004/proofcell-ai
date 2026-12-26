"""Audit reports as PDF (ReportLab), Excel (openpyxl) and Word (python-docx)."""

from __future__ import annotations

import io
from xml.sax.saxutils import escape

from proofcell.core.money import format_inr, group_amounts

MIME = {"pdf": "application/pdf", "xlsx": "application/vnd.openxmlformats-officedocument.spreadsheetml.sheet",
        "docx": "application/vnd.openxmlformats-officedocument.wordprocessingml.document"}
NOTICE = ("This report is a recommendation produced by an automated system. It does not authorise or refuse any payment. "
          "Only the recorded human decision counts.")


def _money(v: str | None) -> str:
    return f"INR {format_inr(v)}" if v is not None else "not available"


def content(row, reviewer: str | None) -> dict:
    """One neutral structure for all three formats."""
    f, r = row.result.get("finding") or {}, row.result
    summary = [("Audit ID", row.audit_id), ("Case", row.case_id or "-"), ("Question", row.query_text),
               ("Created", row.created_at.strftime("%d %b %Y %H:%M UTC")), ("Outcome", row.status.title()),
               ("Classification", row.classification.replace("_", " ").capitalize()), ("Confidence", f"{row.confidence:.2f}"),
               ("Replays", str(row.replay_cnt))]
    if f:
        summary += [("Claimed", _money(f.get("claimed_inr"))), ("Supported by evidence", _money(f.get("supported_inr"))),
                    ("Difference", _money(f.get("difference_inr")))]
    decision = [("Human decision", row.hitl_status.replace("_", " ").capitalize()), ("Reviewer", reviewer or "-"),
                ("Notes", row.reviewer_notes or "-")]
    findings = [[x["code"].replace("_", " "), group_amounts(x["detail"])] for x in f.get("reasons", [])]
    findings += [[x["code"].replace("_", " ") + " (not confirmed)", x.get("why_unverified", x["detail"])]
                 for x in f.get("unverified", [])]
    lines = [[x.get("item_code", ""), *(group_amounts(str(x[k])) if x.get(k) not in (None, "") else "-" for k in
              ("measured_qty", "billed_qty", "supported_rate", "billed_rate", "amount"))] for x in f.get("lines", [])]
    evidence = [[c["ref"], c.get("doc_type", "").replace("_", " "), c["doc_id"][:8], str(c["page"]),
                 c.get("cells") or (", ".join(f"{v:.3f}" for v in c["bbox"]) if c.get("bbox") else "-"), c["text"][:180]]
                for c in r.get("citations", [])]
    calcs = [[c["operation"], " ; ".join(c["operands"])[:160], c["result"]] for c in r.get("calculations", [])]
    return {"summary": summary, "answer": row.answer, "missing": r.get("missing") or [], "decision": decision, "findings": findings,
            "lines": lines, "evidence": evidence, "calculations": calcs}


TABLES = [("findings", "Findings", ["Check", "Detail"], [0.28, 0.72]),
          ("lines", "Three-way match", ["Item", "Measured qty", "Billed qty", "Supported rate", "Billed rate", "Amount"], [1 / 6] * 6),
          ("evidence", "Evidence", ["Ref", "Document", "Doc ID", "Page", "Location", "Text"], [0.07, 0.15, 0.12, 0.07, 0.2, 0.39]),
          ("calculations", "Calculation trace", ["Operation", "Operands", "Result"], [0.18, 0.57, 0.25])]


def _pdf(c: dict) -> bytes:
    from reportlab.lib import colors
    from reportlab.lib.pagesizes import A4
    from reportlab.lib.styles import ParagraphStyle, getSampleStyleSheet
    from reportlab.lib.units import mm
    from reportlab.platypus import Paragraph, SimpleDocTemplate, Spacer, Table, TableStyle

    base = getSampleStyleSheet()
    body = ParagraphStyle("b", parent=base["BodyText"], fontSize=9, leading=12)
    small = ParagraphStyle("s", parent=body, fontSize=7.5, leading=9.5, wordWrap="CJK")
    head = ParagraphStyle("h", parent=base["Heading2"], fontSize=12, spaceBefore=10, spaceAfter=4)
    width = A4[0] - 36 * mm

    def p(text, style=body):
        return Paragraph(escape(str(text)).replace("\n", "<br/>"), style)

    def grid(rows, widths, header=True, style=small):
        t = Table([[p(x, style) for x in r] for r in rows], colWidths=[w * width for w in widths], repeatRows=1 if header else 0)
        rules = [("GRID", (0, 0), (-1, -1), 0.4, colors.HexColor("#C9CED6")), ("VALIGN", (0, 0), (-1, -1), "TOP")]
        rules.append(("BACKGROUND", (0, 0), (-1, 0) if header else (0, -1), colors.HexColor("#EEF1F5")))
        t.setStyle(TableStyle(rules))
        return t

    flow = [Paragraph("ProofCell AI audit report", base["Title"]), p(NOTICE, small), Spacer(1, 6),
            grid(c["summary"], [0.28, 0.72], False, body), Paragraph("Result", head), p(c["answer"])]
    if c["missing"]:
        flow += [Paragraph("Evidence still needed", head), *[p(f"- {m}") for m in c["missing"]]]
    for key, title, header, widths in TABLES:
        if c[key]:
            flow += [Paragraph(title, head), grid([header, *c[key]], widths)]
    flow += [Paragraph("Human decision", head), grid(c["decision"], [0.28, 0.72], False, body)]
    out = io.BytesIO()
    SimpleDocTemplate(out, pagesize=A4, leftMargin=18 * mm, rightMargin=18 * mm, topMargin=16 * mm, bottomMargin=16 * mm,
                      title="ProofCell AI audit report").build(flow)
    return out.getvalue()


def _safe_cell(v) -> str:
    """Text starting with = + - @ would run as a formula when the file is opened in Excel."""
    s = str(v)
    return "'" + s if s[:1] in ("=", "+", "-", "@", "\t", "\r") and not s.replace(".", "", 1).lstrip("-").isdigit() else s


def _xlsx(c: dict) -> bytes:
    from openpyxl import Workbook
    from openpyxl.styles import Alignment, Font, PatternFill

    wb = Workbook()
    ws = wb.active
    ws.title = "Summary"
    for k, v in [*c["summary"], ("Result", c["answer"]), *[("Evidence still needed", m) for m in c["missing"]], *c["decision"],
                 ("Notice", NOTICE)]:
        ws.append([k, _safe_cell(v)])
    for r in ws.iter_rows():
        r[0].font, r[1].alignment = Font(bold=True), Alignment(wrap_text=True, vertical="top")
    ws.column_dimensions["A"].width, ws.column_dimensions["B"].width = 26, 100
    for key, title, header, _ in TABLES:
        if not c[key]:
            continue
        s = wb.create_sheet(title)
        s.append(header)
        for r in c[key]:
            s.append([_safe_cell(x) for x in r])
        for cell in s[1]:
            cell.font, cell.fill = Font(bold=True), PatternFill("solid", fgColor="EEF1F5")
        for i, name in enumerate(header):
            s.column_dimensions[s.cell(1, i + 1).column_letter].width = 60 if name in ("Detail", "Text", "Operands") else 20
        s.freeze_panes = "A2"
    out = io.BytesIO()
    wb.save(out)
    return out.getvalue()


def _docx(c: dict) -> bytes:
    from docx import Document as Word
    from docx.shared import Pt

    d = Word()
    d.styles["Normal"].font.size = Pt(10)

    def table(rows, header=None):
        t = d.add_table(rows=0, cols=len(rows[0]), style="Table Grid")
        for r in ([header] if header else []) + rows:
            for cell, value in zip(t.add_row().cells, r, strict=True):
                cell.text = str(value)
        if header:
            for cell in t.rows[0].cells:
                for run in cell.paragraphs[0].runs:
                    run.bold = True

    d.add_heading("ProofCell AI audit report", 0)
    d.add_paragraph(NOTICE)
    table(c["summary"])
    d.add_heading("Result", 1)
    d.add_paragraph(c["answer"])
    if c["missing"]:
        d.add_heading("Evidence still needed", 1)
        for m in c["missing"]:
            d.add_paragraph(m, style="List Bullet")
    for key, title, header, _ in TABLES:
        if c[key]:
            d.add_heading(title, 1)
            table(c[key], header)
    d.add_heading("Human decision", 1)
    table(c["decision"])
    out = io.BytesIO()
    d.save(out)
    return out.getvalue()


def export(row, fmt: str, reviewer: str | None = None) -> bytes:
    return {"pdf": _pdf, "xlsx": _xlsx, "docx": _docx}[fmt](content(row, reviewer))
