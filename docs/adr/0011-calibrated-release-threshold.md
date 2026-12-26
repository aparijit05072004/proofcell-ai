# ADR-0011: Release threshold from stated costs, on calibrated confidence

* **Status:** accepted
* **Context:** The blueprint combines NLI entailment, number verification and a trace score into a confidence C and gives 0.80 as an example for the upper threshold. It leaves the lower one open. Tuning thresholds on a small dev set overfits easily.
* **Decision:** Fit the three weights (constrained to be non-negative) and a temperature on dev, so that C estimates the probability that the answer is correct. Release at once at C ≥ 0.80. After the last replay release at C ≥ 2/3, which is the break-even point when a wrong figure costs twice what a correct one earns. The only free parameter is this cost ratio, and it is a business decision.
* **Consequences:**
  * (+) Changing the risk appetite means changing one number whose meaning is clear.
  * (−) The calibration belongs to one writer model. After a model change, run `proofcell replay calibrate` again.
  * (−) The 1B local model is not used as a critic. An independent critic runs only when a second provider is configured; the NLI model always runs.
