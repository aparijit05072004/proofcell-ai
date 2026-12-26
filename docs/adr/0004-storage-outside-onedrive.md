# ADR-0004: Virtual environment and DVC cache outside OneDrive

* **Status:** accepted
* **Context:** The project folder is inside OneDrive. A PyTorch virtual environment holds tens of thousands of files (about 1.5 GB), and a DVC cache duplicates every data file. Syncing them wastes quota and bandwidth, and sync or antivirus locks briefly broke archive verification during downloads.
* **Decision:**
  * Virtual environment: `%USERPROFILE%\.venvs\proofcell-ai`, created with `uv venv --python 3.15`.
  * DVC cache: `%USERPROFILE%\.dvc-cache\proofcell-ai`, configured with `dvc cache dir --local`, so it is machine-specific and not committed.
  * VS Code points at the external interpreter through `.vscode/settings.json`.
  * Downloads verify archives with retries before re-fetching (`data/public.py::verify_zip`).
* **Consequences:**
  * (+) OneDrive syncs only source, docs, reports and the DVC pointer files.
  * (−) A fresh machine must recreate the venv and pull data with DVC; the README lists the commands.
