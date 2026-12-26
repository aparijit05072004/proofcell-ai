# ADR-0003: Synthetic audit suite v2 with behavioural anomalies and an ERP history

* **Status:** accepted (replaces the starter's v1 suite)
* **Context:** The starter suite contained only anomalies that the deterministic rules detect perfectly. An ML detector evaluated on it can only tie with the rules, so EXP-3 would be meaningless. Real audit risk also includes claims that are arithmetically perfect but behaviourally suspicious.
* **Decision:** Generate 500 cases from 100 fictional vendors (seeded, byte-deterministic PDFs/XLSX), covering 11 scenarios:
  * consistent cases (`clean`, and `revised_rate` with a valid supplement)
  * rule-detectable cases: quantity mismatch, rate inflation, total error, missing tax, duplicate invoice id, missing supplement
  * ML-only cases: `near_threshold` (priced just under an approval limit), `rate_spike` (against the vendor's history and the market), `quantity_spike`

  An **ERP history** of 18–30 past invoices per vendor provides behavioural baselines. Splits are vendor-grouped and stratified per scenario. 30 % of invoices carry a benign round-off, so "not a whole number" is not a shortcut feature.
* **Consequences:**
  * (+) EXP-3 has a real question to answer. Every flagged case is labelled `detectable_by: rules | ml`, so results can be read per mechanism.
  * (−) The suite is synthetic. The scenario generators encode our assumptions about fraud, so results show what the method *can* do, not field prevalence.
