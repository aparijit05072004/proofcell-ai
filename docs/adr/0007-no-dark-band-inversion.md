# ADR-0007: Do not invert dark header bands before OCR

* **Status:** accepted (the experiment is kept behind `ingestion.invert_dark_bands`, default `false`)
* **Context:** The synthetic invoices print their table header as white text on a dark band. PP-OCRv4 often
  misreads such inverse text, so header labels like "Item Code" came out garbled on some scans. I added
  `preprocess.normalize_polarity`: find large, wide, filled dark regions on a 1/4-scale median-filtered
  page and invert them, so all text is dark on light before recognition.
* **Evidence:** a paired A/B on the 31 **validation** scans, same OCR engine, parser and scorer
  (`run_scan_agreement`), inversion off vs on:

  | | Field accuracy | Invoices fully correct | Decision agreement with digital | s/scan |
  |---|---|---|---|---|
  | off | **99.8%** | **96.8%** | **93.5%** | 3.2 |
  | on | 93.2% | 77.4% | 83.9% | 3.8 |

  With inversion on, 4 correct decisions became ABSTAINs and 1 ABSTAIN became correct. Unsafe decisions:
  0 in both arms (the evidence-integrity gate, ADR-0005, caught every misread). The structural row parser
  does not need the header labels at all, so fixing them bought nothing. Why accuracy dropped was not
  isolated; the likely cause (unverified) is that inverted box edges add detector responses and disturb
  row grouping next to the band.
* **Decision:** inversion is off. The function, its unit test and the config flag stay so the result
  can be reproduced and re-tested on other layouts (real invoices with dark bands may behave differently).
* **Consequences:** header labels on some scans stay garbled. The value-shape fallback (IDs such as
  `INV-2025-0123` are recognised by their form) covers the fields that matter. Lesson recorded for later
  phases: a preprocessing step that fixes a visible symptom is only accepted after a paired A/B on
  validation data.
