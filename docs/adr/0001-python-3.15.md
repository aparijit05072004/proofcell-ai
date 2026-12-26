# ADR-0001: Python 3.15 for the whole project

* **Status:** accepted (2026-12-24)
* **Context:** The blueprint suggested Python 3.11, but Python 3.15.2 is already installed and is the project owner's choice. Two important blueprint dependencies, `onnxruntime` and `paddlepaddle`/`paddleocr`, publish no 3.15 wheels yet. `rapidocr` and `python-doctr` are blocked by `pyclipper`.
* **Decision:** Target `requires-python >=3.15` everywhere (pyproject, CI, Ruff `target-version`). Use packages that ship 3.15 wheels, and replace the missing ones with functionally equivalent components (ADR-0002). Do not create a second interpreter environment.
* **Consequences:**
  * (+) One interpreter, current language features, no dual environments.
  * (−) Some components had to be re-implemented (DB post-processing, CTC decoding, the unclip step), and their correctness is our responsibility. Unit tests cover them.
  * (−) When onnxruntime or paddle ship 3.15 wheels, the swap is possible but optional: OpenVINO is faster on this Intel CPU anyway.
