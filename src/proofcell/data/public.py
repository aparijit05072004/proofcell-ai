"""Public dataset + OCR model downloads with resume, verification and a SHA-256 manifest.

Hardware-aware defaults (Blueprint Phase 2 table): TAT-DQA dev+test documents (the 1.2 GB
train archive is opt-in), FinQA JSON, FUNSD (199 forms), a streamed DocLayNet v1.2 sample of
financial-report / government-tender pages instead of the 28 GB archive.
Check each source's licence before redistributing anything derived from it.
"""

from __future__ import annotations

import hashlib
import json
import time
import urllib.error
import urllib.request
import zipfile
from datetime import UTC, datetime
from pathlib import Path
from random import Random

from proofcell.core.logger import get_logger

log = get_logger("data.public")
UA = {"User-Agent": "proofcell-ai-dataset-fetcher/1.0"}
HF_TAT = "https://huggingface.co/datasets/next-tat/TAT-DQA/resolve/main/"
FINQA = "https://raw.githubusercontent.com/czyssrs/FinQA/main/dataset/"
FUNSD = "https://guillaumejaume.github.io/FUNSD/dataset.zip"
DLN_ROWS = "https://datasets-server.huggingface.co/rows?dataset=docling-project/DocLayNet-v1.2&config=default&split={split}&offset={offset}&length={length}"
LICENCES = {"tatdqa": "CC BY 4.0", "finqa": "MIT", "funsd": "research use (see FUNSD site)",
            "doclaynet": "CDLA-Permissive-1.0", "ocr_models": "Apache-2.0 (PaddleOCR models, RapidOCR ONNX export)"}


def download(url: str, dest: Path, retries: int = 6, timeout: int = 120) -> Path:
    """Stream to <dest>.partial with HTTP Range resume; atomically rename on success."""
    if dest.exists():
        return dest
    dest.parent.mkdir(parents=True, exist_ok=True)
    partial = dest.with_name(dest.name + ".partial")
    for attempt in range(1, retries + 1):
        have = partial.stat().st_size if partial.exists() else 0
        req = urllib.request.Request(url, headers={**UA, **({"Range": f"bytes={have}-"} if have else {})})
        try:
            with urllib.request.urlopen(req, timeout=timeout) as resp:
                mode = "ab" if have and resp.status == 206 else "wb"
                with partial.open(mode) as f:
                    while chunk := resp.read(1 << 20):
                        f.write(chunk)
                    written = f.tell()
            total = resp.headers.get("Content-Length")
            if total and written != int(total) + (have if mode == "ab" else 0):
                raise ConnectionError(f"connection closed after {written} bytes")
            partial.replace(dest)
            return dest
        except (urllib.error.URLError, TimeoutError, ConnectionError, OSError) as exc:
            log.warning(f"{dest.name}: attempt {attempt}/{retries} failed ({exc}); retrying")
            time.sleep(min(30, 2 ** attempt))
    raise ConnectionError(f"Could not download {url}")


def sha256(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        while chunk := f.read(1 << 20):
            h.update(chunk)
    return h.hexdigest()


def _record(manifest: Path, name: str, url: str, path: Path, licence: str) -> None:
    data = json.loads(manifest.read_text(encoding="utf-8")) if manifest.exists() else {}
    try:  # relative to the manifest folder: the manifest is versioned, the local absolute path is not
        shown = path.resolve().relative_to(manifest.parent.resolve()).as_posix()
    except ValueError:
        shown = path.name
    data[name] = {"url": url, "file": shown, "bytes": path.stat().st_size if path.is_file() else None,
                  "sha256": sha256(path) if path.is_file() else None, "licence": licence,
                  "retrieved_at": datetime.now(UTC).isoformat(timespec="seconds")}
    manifest.write_text(json.dumps(data, indent=2), encoding="utf-8")


def fetch_tatdqa(raw: Path, include_train_docs: bool = False) -> None:
    out = raw / "tatdqa"
    names = ["tatdqa_dataset_train.json", "tatdqa_dataset_dev.json", "tatdqa_dataset_test.json",
             "tatdqa_dataset_test_gold.json", "tatdqa_docs_dev.zip", "tatdqa_docs_test.zip"]
    if include_train_docs:
        names.append("tatdqa_docs_train.zip")
    for name in names:
        path = download(HF_TAT + name, out / name)
        if path.suffix == ".zip":
            verify_zip(path, HF_TAT + name)
        _record(raw / "sources.json", f"tatdqa/{name}", HF_TAT + name, path, LICENCES["tatdqa"])


def verify_zip(path: Path, url: str, attempts: int = 4) -> None:
    """CRC-check an archive. A just-renamed file inside OneDrive can be briefly locked by sync or
    antivirus and read as garbage, so wait and retry before concluding it is corrupt and re-fetching."""
    for attempt in range(1, attempts + 1):
        try:
            with zipfile.ZipFile(path) as z:
                bad = z.testzip()
            if bad is None:
                return
            raise zipfile.BadZipFile(f"CRC mismatch in {bad}")
        except (zipfile.BadZipFile, OSError) as exc:
            log.warning(f"{path.name}: verify attempt {attempt}/{attempts} failed ({exc})")
            if attempt == attempts - 1:
                path.unlink(missing_ok=True)
                download(url, path)
            else:
                time.sleep(10 * attempt)
    raise ValueError(f"{path.name} is not a valid zip archive")


def fetch_finqa(raw: Path) -> None:
    for name in ("train.json", "dev.json", "test.json"):
        path = download(FINQA + name, raw / "finqa" / name)
        json.loads(path.read_text(encoding="utf-8"))
        _record(raw / "sources.json", f"finqa/{name}", FINQA + name, path, LICENCES["finqa"])


def fetch_funsd(raw: Path) -> None:
    zpath = download(FUNSD, raw / "funsd" / "dataset.zip")
    with zipfile.ZipFile(zpath) as z:
        z.extractall(raw / "funsd")
    _record(raw / "sources.json", "funsd/dataset.zip", FUNSD, zpath, LICENCES["funsd"])


def fetch_doclaynet(raw: Path, pages: int = 600, seed: int = 42,
                    categories: tuple[str, ...] = ("financial_reports", "government_tenders")) -> int:
    """Stream page images + metadata (no 28 GB archive). ~80% train / ~20% validation pages."""
    out = raw / "doclaynet"
    out.mkdir(parents=True, exist_ok=True)
    meta_path = out / "pages.jsonl"
    have = sum(1 for _ in meta_path.open(encoding="utf-8")) if meta_path.exists() else 0
    if have >= pages:
        return have
    rng = Random(seed)
    totals = {"train": 69375, "validation": 6489}
    targets = {"train": int(pages * 0.8), "validation": pages - int(pages * 0.8)}
    seen = set()
    if meta_path.exists():
        for line in meta_path.open(encoding="utf-8"):
            seen.add(json.loads(line)["page_hash"])
    with meta_path.open("a", encoding="utf-8") as meta:
        for split, target in targets.items():
            count = sum(1 for line in meta_path.read_text(encoding="utf-8").splitlines() if f'"split": "{split}"' in line)
            tries = 0
            while count < target and tries < 400:
                tries += 1
                offset = rng.randrange(0, totals[split] - 100)
                url = DLN_ROWS.format(split=split, offset=offset, length=40)
                try:
                    req = urllib.request.Request(url, headers=UA)
                    rows = json.loads(urllib.request.urlopen(req, timeout=120).read())["rows"]
                except (urllib.error.URLError, TimeoutError, OSError, KeyError, json.JSONDecodeError) as exc:
                    log.warning(f"DocLayNet rows offset {offset} failed: {exc}")
                    time.sleep(5)
                    continue
                for r in rows:
                    row, m = r["row"], r["row"]["metadata"]
                    if m["doc_category"] not in categories or m["page_hash"] in seen or count >= target:
                        continue
                    img = out / split / f"{m['page_hash'][:16]}.jpg"
                    try:
                        download(row["image"]["src"], img, retries=3)
                    except ConnectionError:
                        continue
                    seen.add(m["page_hash"])
                    texts = [c["text"] for cell_list in row.get("pdf_cells") or [] for c in (cell_list or []) if c.get("text")]
                    meta.write(json.dumps({"split": split, "file": img.relative_to(out).as_posix(),
                                           "page_hash": m["page_hash"], "doc_category": m["doc_category"],
                                           "original_filename": m["original_filename"], "page_no": m.get("page_no"),
                                           "n_text_cells": len(texts)}) + "\n")
                    meta.flush()
                    count += 1
                log.info(f"DocLayNet {split}: {count}/{target} pages")
    _record(raw / "sources.json", "doclaynet/pages.jsonl", DLN_ROWS.split("&split")[0], meta_path, LICENCES["doclaynet"])
    return sum(1 for _ in meta_path.open(encoding="utf-8"))


def fetch_text_models(models_dir: Path) -> None:
    """Embedder, reranker and NLI model, pinned to exact Hugging Face revisions."""
    from proofcell.rag.onnx_text import TEXT_MODELS

    for name, (repo, revision, onnx_file, licence, digest) in TEXT_MODELS.items():
        base = f"https://huggingface.co/{repo}/resolve/{revision}/"
        out = models_dir / "rag" / name
        for remote, local in (("config.json", "config.json"), ("tokenizer.json", "tokenizer.json"), (onnx_file, "model.onnx")):
            path = download(base + remote, out / local)
            if local == "model.onnx" and sha256(path) != digest:
                path.unlink()
                raise ConnectionError(f"{name}: checksum mismatch (incomplete download); run the command again")
            _record(models_dir / "rag" / "sources.json", f"{name}/{local}", base + remote, path, licence)


OCR_SHA256 = {
    "ch_PP-OCRv4_det_infer.onnx": "d2a7720d45a54257208b1e13e36a8479894cb74155a5efe29462512d42f49da9",
    "ch_PP-OCRv4_rec_infer.onnx": "48fc40f24f6d2a207a2b1091d3437eb3cc3eb6b676dc3ef9c37384005483683b",
    "en_PP-OCRv3_rec_infer.onnx": "ef7abd8bd3629ae57ea2c28b425c1bd258a871b93fd2fe7c433946ade9b5d9ea",
    "ppocr_keys_v1.txt": "28b2362ad4ab2dc38769aa72feb535e3a9ddb3fd2a7585a05920e6393b1dc7f7",
    "en_dict.txt": "5662df9d2d03f0e8ca0d3b0649d6acbab904b6a14b3d3521463c71c37c668ce3"}


def fetch_ocr_models(models_dir: Path) -> None:
    """The two readers. They read money, so a file that differs from the evaluated one is refused."""
    from proofcell.ingestion.ocr import OCR_MODEL_URLS

    out = models_dir / "ocr"
    for name, url in OCR_MODEL_URLS.items():
        path = download(url, out / name)
        if sha256(path) != OCR_SHA256[name]:
            path.unlink()
            raise ConnectionError(f"{name}: checksum mismatch (incomplete or changed download); run the command again")
        _record(out / "sources.json", name, url, path, LICENCES["ocr_models"])
