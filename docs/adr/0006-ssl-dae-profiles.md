# ADR-0006: SSL-DAE design and training profiles

* **Status:** accepted
* **Context:** The blueprint calls for a self-supervised denoising autoencoder (encoder 32→64→128, latent z ∈ R²⁵⁶, L1 + SSIM loss) trained on a GPU. The development laptop has 2 CPU cores and no CUDA.
* **Decision:**
  * **Architecture:** U-Net-style skips, plus a **residual output** `clean = sigmoid(logit(x) + Δ)` with a zero-initialised head. The untrained model is the exact identity, so training only learns corrections. This converges in minutes on a CPU, and the model can never be worse than "do nothing" at initialisation. 515 k parameters.
  * **Data:** DocLayNet *train* pages (rescaled ×1.3–2.0 to the 200-dpi OCR scale) and synthetic pages of *train* vendors only. Validation uses DocLayNet validation pages and val vendors. Test vendors are never seen.
  * **Pretext task:** block masking (15–25 % of 32 px blocks) together with noise, blur, shading, JPEG and salt-and-pepper.
  * **Profiles** in `configs/base.yaml`:

    | Profile | Patch | Batch | Epochs | Patches/epoch | Time box | Patience |
    |---|---|---|---|---|---|---|
    | `cpu_local` | 128 | 16 | 12 | 1 600 | 40 min | 4 |
    | `colab_t4` | 256 | 32 | 30 | 20 000 | 120 min | 5 |

    Early stopping uses validation SSIM.
  * **Deployment:** ONNX export (fixed 512 px tile, dynamic batch, outputs `recon` and `z`), with parity checked against OpenVINO. Inference is tiled with a 32 px overlap.
* **Consequences:**
  * (+) The same code runs locally and on Colab, and the CPU model is a real, measured artefact.
  * (−) The CPU model is small and briefly trained. EXP-1 reports whether it helps OCR, and does not assume it does.
