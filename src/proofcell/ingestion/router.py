"""Format detection by content (magic bytes), never by trusting the file extension alone."""

from __future__ import annotations

import zipfile
from pathlib import Path

from proofcell.core.exceptions import UnsupportedFormatError

MIME = {
    "pdf": "application/pdf",
    "xlsx": "application/vnd.openxmlformats-officedocument.spreadsheetml.sheet",
    "docx": "application/vnd.openxmlformats-officedocument.wordprocessingml.document",
    "image/jpeg": "image/jpeg",
    "image/png": "image/png",
    "image/tiff": "image/tiff",
    "csv": "text/csv",
    "sqlite": "application/vnd.sqlite3",
}


def detect(path: Path) -> tuple[str, str]:
    """Return (family, mime) where family is pdf | xlsx | docx | image | csv | sqlite."""
    with path.open("rb") as f:
        head = f.read(16)
    if head.startswith(b"%PDF"):
        return "pdf", MIME["pdf"]
    if head.startswith(b"PK\x03\x04"):
        try:
            with zipfile.ZipFile(path) as z:
                names = set(z.namelist())
        except zipfile.BadZipFile as exc:
            raise UnsupportedFormatError(f"{path.name}: corrupt ZIP container") from exc
        if "xl/workbook.xml" in names:
            return "xlsx", MIME["xlsx"]
        if "word/document.xml" in names:
            return "docx", MIME["docx"]
        raise UnsupportedFormatError(f"{path.name}: ZIP container is neither XLSX nor DOCX")
    if head.startswith(b"\xff\xd8\xff"):
        return "image", MIME["image/jpeg"]
    if head.startswith(b"\x89PNG\r\n\x1a\n"):
        return "image", MIME["image/png"]
    if head[:4] in (b"II*\x00", b"MM\x00*"):
        return "image", MIME["image/tiff"]
    if head.startswith(b"SQLite format 3\x00"):
        return "sqlite", MIME["sqlite"]
    if path.suffix.lower() in {".csv", ".tsv"}:
        try:
            path.read_bytes()[:4096].decode("utf-8-sig")
        except UnicodeDecodeError as exc:
            raise UnsupportedFormatError(f"{path.name}: CSV is not UTF-8") from exc
        return "csv", MIME["csv"]
    raise UnsupportedFormatError(f"{path.name}: unsupported or unknown format")
