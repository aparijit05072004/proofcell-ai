"""Build the canonical-document corpora that retrieval runs on.

TAT-DQA reports go through the same Phase 3 pipeline as an audit document, so EXP-2 measures the
real ingestion -> chunking -> retrieval path and not the dataset's own pre-segmented text.
"""

from __future__ import annotations

import json
import zipfile
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

from proofcell.core.config import Settings, get_settings
from proofcell.core.exceptions import DatasetNotFoundError
from proofcell.core.logger import get_logger
from proofcell.ingestion.pipeline import Ingestor, load
from proofcell.ingestion.schema import CanonicalDocument

log = get_logger("rag.corpus")
QA_FILES = {"dev": "tatdqa_dataset_dev.json", "test": "tatdqa_dataset_test_gold.json"}


def _ingest_many(jobs: list[tuple[str, str]]) -> list[str]:
    ing = Ingestor(get_settings())
    failed = []
    for pdf, out in jobs:
        try:
            Path(out).write_text(ing.ingest(pdf).model_dump_json(), encoding="utf-8")
        except Exception as exc:  # one unreadable report must not stop the corpus build
            failed.append(f"{Path(pdf).name}: {type(exc).__name__}: {exc}")
    return failed


def build_tatdqa(split: str, settings: Settings | None = None, workers: int = 2) -> Path:
    """Extract and ingest every report of a TAT-DQA split. Resumable; returns the canonical folder."""
    s = settings or get_settings()
    archive = s.paths.raw_dir / "tatdqa" / f"tatdqa_docs_{split}.zip"
    if not archive.exists():
        raise DatasetNotFoundError(f"{archive} missing: run `proofcell data download --only tatdqa`")
    pdfs = s.paths.data_dir / "interim" / "tatdqa" / split
    out = s.paths.data_dir / "interim" / "tatdqa_canonical" / split
    pdfs.mkdir(parents=True, exist_ok=True)
    out.mkdir(parents=True, exist_ok=True)
    with zipfile.ZipFile(archive) as z:
        for name in z.namelist():
            target = pdfs / Path(name).name
            if "checkpoint" in name:  # Jupyter autosave copies that were packed into the archive
                continue
            if name.endswith((".pdf", ".json")) and not target.exists():
                target.write_bytes(z.read(name))
    jobs = [(str(p), str(out / f"{p.stem}.json")) for p in sorted(pdfs.glob("*.pdf"))
            if not (out / f"{p.stem}.json").exists()]
    if jobs:
        log.info(f"TAT-DQA {split}: ingesting {len(jobs)} reports with {workers} workers")
        with ProcessPoolExecutor(workers) as pool:
            for failed in pool.map(_ingest_many, [jobs[i::workers] for i in range(workers)]):
                for f in failed:
                    log.warning(f"TAT-DQA {split}: {f}")
    return out


def load_canonical(folder: Path) -> dict[str, CanonicalDocument]:
    return {p.stem: load(p) for p in sorted(folder.glob("*.json"))}


def tatdqa_questions(split: str, settings: Settings | None = None) -> list[dict]:
    """Questions with gold evidence as page + normalised box, taken from the dataset's block ids."""
    s = settings or get_settings()
    qa = json.loads((s.paths.raw_dir / "tatdqa" / QA_FILES[split]).read_text(encoding="utf-8"))
    pdfs = s.paths.data_dir / "interim" / "tatdqa" / split
    out = []
    for entry in qa:
        uid = entry["doc"]["uid"]
        pages = json.loads((pdfs / f"{uid}.json").read_text(encoding="utf-8"))["pages"]
        boxes = {}
        for n, page in enumerate(pages, 1):
            w, h = page["bbox"][2], page["bbox"][3]
            for b in page["blocks"]:
                x0, y0, x1, y1 = b["bbox"]
                boxes[b["uuid"]] = {"page": n, "bbox": [x0 / w, y0 / h, x1 / w, y1 / h], "text": b["text"]}
        for q in entry["questions"]:
            gold = [boxes[k] for k in dict.fromkeys(k for m in q["block_mapping"] for k in m) if k in boxes]
            out.append({"qid": q["uid"], "doc": uid, "source": entry["doc"]["source"], "question": q["question"],
                        "answer": q["answer"], "answer_type": q["answer_type"], "scale": q["scale"],
                        "derivation": q.get("derivation", ""), "gold": gold})
    return out
