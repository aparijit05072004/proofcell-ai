from __future__ import annotations

import hashlib
import json
from pathlib import Path

from fastapi import APIRouter, BackgroundTasks, Depends, File, HTTPException, Request, Response, UploadFile
from sqlalchemy import func, select

from proofcell.api.auth import current_user
from proofcell.api.db import Document, User, record_event
from proofcell.api.schemas import DocumentOut, UploadOut
from proofcell.api.service import render_page
from proofcell.ingestion.router import detect

router = APIRouter(prefix="/documents", tags=["documents"])
ALLOWED = {".pdf", ".xlsx", ".csv", ".docx", ".png", ".jpg", ".jpeg", ".tif", ".tiff"}


@router.post("/upload", response_model=list[UploadOut], status_code=202)
async def upload(request: Request, background: BackgroundTasks, files: list[UploadFile] = File(...),
                 user: User = Depends(current_user)) -> list[UploadOut]:
    """Store originals unchanged (named by their SHA-256) and queue ingestion. Poll `/documents/jobs/{job_id}`."""
    s = request.app.state.settings
    if len(files) > s.api.max_files:
        raise HTTPException(413, f"At most {s.api.max_files} files per upload")
    folder = s.paths.data_dir / "uploads"
    folder.mkdir(parents=True, exist_ok=True)
    accepted = []
    for f in files:  # validate everything first, so a bad file cannot leave half an upload behind
        name = Path(f.filename or "file").name[:200]
        suffix = Path(name).suffix.lower()
        if suffix not in ALLOWED:
            raise HTTPException(415, f"{name}: this file type is not supported")
        data = await f.read(s.api.max_upload_mb * 2**20 + 1)
        if len(data) > s.api.max_upload_mb * 2**20:
            raise HTTPException(413, f"{name}: larger than {s.api.max_upload_mb} MB")
        if not data:
            raise HTTPException(400, f"{name}: empty file")
        accepted.append((name, suffix, data, hashlib.sha256(data).hexdigest()))
    out = []
    with request.app.state.sessions() as db:
        for name, suffix, data, sha in accepted:
            path = folder / f"{sha}{suffix}"
            if not path.exists():
                path.write_bytes(data)
            detect(path)  # content must match a supported format, whatever the extension says
            twin = db.scalar(select(Document).where(Document.sha256_hash == sha).order_by(Document.created_at).limit(1))
            version = (db.scalar(select(func.max(Document.version)).where(
                Document.filename == name, Document.uploaded_by == user.user_id, Document.sha256_hash != sha)) or 0) + 1
            row = Document(uploaded_by=user.user_id, filename=name, sha256_hash=sha, storage_path=str(path), version=version)
            db.add(row)
            db.flush()
            record_event(db, user.user_id, "DOCUMENT_UPLOADED", row.doc_id, {"filename": name, "sha256": sha, "version": version})
            out.append(UploadOut(job_id=row.doc_id, status=row.status, duplicate_of=twin.doc_id if twin else None))
        db.commit()
    for o in out:
        background.add_task(request.app.state.service.ingest_job, o.job_id)
    return out


@router.get("/jobs/{job_id}", response_model=DocumentOut)
def job(job_id: str, request: Request, _: User = Depends(current_user)) -> Document:
    with request.app.state.sessions() as db:
        row = db.get(Document, job_id)
    if row is None:
        raise HTTPException(404, "Unknown job")
    return row


@router.get("", response_model=list[DocumentOut])
def list_documents(request: Request, _: User = Depends(current_user)) -> list[Document]:
    with request.app.state.sessions() as db:
        return list(db.scalars(select(Document).order_by(Document.created_at.desc()).limit(200)))


@router.get("/{doc_id}/pages/{page}", response_class=Response, responses={200: {"content": {"image/png": {}}}})
def page_image(doc_id: str, page: int, request: Request, case_id: str | None = None, boxes: str = "[]",
               _: User = Depends(current_user)) -> Response:
    """The original page as PNG, with cited regions highlighted in amber."""
    try:
        parsed = [[min(1.0, max(0.0, float(v))) for v in b] for b in json.loads(boxes)][:50]
        if any(len(b) != 4 for b in parsed):
            raise ValueError
    except (ValueError, TypeError) as exc:
        raise HTTPException(422, "boxes must be a JSON list of [x0, y0, x1, y1]") from exc
    with request.app.state.sessions() as db:
        path = request.app.state.service.original_path(db, doc_id, case_id)
    if path.suffix.lower() in (".xlsx", ".csv", ".docx"):
        raise HTTPException(415, "Spreadsheets are cited by cell; there is no page image")
    return Response(render_page(path, page, parsed), media_type="image/png")
