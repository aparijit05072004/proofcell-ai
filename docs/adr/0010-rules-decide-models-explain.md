# ADR-0010: Rules decide, models explain, people approve

* **Status:** accepted
* **Context:** A language model can be wrong, can be talked into things by text inside a document, and cannot show its arithmetic. An audit finding has to survive a dispute.
* **Decision:**
  1. A case audit takes status, amounts and reasons from the rule engine. No language model is involved.
  2. For free questions the model proposes quotes and operations. Python computes with Decimal, and each figure must be found in a cited passage or be the result of a checked calculation. A figure without a source is never released, whatever the confidence score says.
  3. The result of the graph is always `PENDING_HUMAN_REVIEW`. Only the API endpoint for reviewers can change that, and not for one's own audit.
* **Consequences:**
  * (+) Prompt injection cannot change an amount or approve anything. The adversarial test suite assumes a model that obeys the attacker.
  * (−) Answers are terse, and a correct answer phrased with an unusual rounding can be withheld.
