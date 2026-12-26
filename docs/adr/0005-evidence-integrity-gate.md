# ADR-0005: Evidence-integrity gate for scanned invoices

* **Status:** accepted
* **Context:** On the first full run over 200 degraded scans, the rule engine agreed with the born-digital decision on 80.5 % of cases. It also produced **7 unsafe decisions**: an OCR misread (a dropped line, a mis-split row, a lost decimal point) was reported as a *confirmed calculation discrepancy*. For an auditing tool, falsely accusing a vendor is the worst possible error.
* **Decision:** A failed check on OCR evidence is asserted only if all of the following hold:
  1. **Dual-reader agreement.** Every number the check uses was read identically by a second, independent recogniser (`en_PP-OCRv3_rec`, a different model generation from `ch_PP-OCRv4_rec`) on the same crop.
  2. **Row self-consistency.** If a scanned row's own `qty × rate ≠ amount`, the row's parse is treated as suspect, and no check on that row is asserted. A genuinely inflated quantity is billed consistently, so it still gets flagged.
  3. **Completeness.** If S.No does not run 1..n, or an unparsed numeric row sits in the line region, "lines don't sum to the subtotal" is not asserted.
  4. **Near-miss codes.** An OCR'd item code one edit away from a scheduled code is not reported as "not in work order".

  Checks that fail these tests move to `Finding.unverified`. If nothing trustworthy remains, the case ABSTAINs (`UNVERIFIED_OCR_READING`). The finding names each unconfirmed value, both readings, and its page and bbox, so a person can check it in seconds. A misread total is never displayed as the "claimed" amount.

  In addition, OCR money values are parsed digit-preservingly: every amount is printed with 2 decimals, so value = all digits ÷ 100. Separators are never trusted and digits are never changed. Unambiguous document IDs are recovered by their shape when a label is garbled.
* **Consequences (measured, 200 scans):** false alarms 7 → **0**, missed discrepancies **0**, safe ABSTAIN 32 → 37 when the gate was introduced. After later OCR fixes (thin-rule-only removal, no dark-band inversion, ADR-0007) the final run has **0 false alarms, 0 missed, 16 safe ABSTAINs (8%)**, 89% exact decision agreement with the digital originals and 99.0% field accuracy. Real discrepancies on scans are still flagged by their verified checks. The gate also held under every EXP-1 pre-processing condition (0 unsafe decisions).
  * (−) About 8 % of scans need a human look instead of an automatic decision. That trade-off is intended.
  * (−) The second reader adds about 0.3–1 s per page.
