# ADR-0011: Release threshold from stated costs, on calibrated confidence

* **Status:** accepted
* **Context:** The blueprint combines NLI entailment, number verification and a trace score into a confidence C and gives 0.80 as an example for the upper threshold. It leaves the lower one open. Tuning thresholds on a small dev set overfits easily.
* **Decision:** Fit the three weights (constrained to be non-negative) and a temperature on dev, so that C estimates the probability that the answer is correct. Release at once at C ≥ 0.80. After the last replay release at C ≥ 2/3, which is the break-even point when a wrong figure costs twice what a correct one earns. The only free parameter is this cost ratio, and it is a business decision.
* **Consequences:**
  * (+) Changing the risk appetite means changing one number whose meaning is clear.
  * (−) A calibration belongs to one writer model. `models/replay/calibration.json` holds one entry per measured writer, and the entry
    of the model that wrote the draft is used. An unmeasured writer gets uncalibrated default weights with the same threshold, and the
    result says so. To measure another one, run `proofcell replay calibrate`.
  * (−) With Qwen2.5 1.5B or 3B no draft can reach 2/3 (highest possible confidence 0.48 and 0.54 on 200 dev questions), so free
    questions are always handed to a person. If every figure of such a draft was found in the evidence, the draft is shown, marked as
    withheld. Drafts with an unverified figure are never shown as a result.
  * (−) The 1B local model is not used as a critic. An independent critic runs only when a second provider is configured; the NLI model always runs.
