"""Structured logging: readable console output (INFO+) plus JSON lines in logs/proofcell.log (DEBUG+)."""

from __future__ import annotations

import os
import sys
from pathlib import Path

from loguru import logger

_FORMAT = "<green>{time:HH:mm:ss}</green> | <level>{level:<7}</level> | <cyan>{extra[component]}</cyan> | {message}"
_files: set[Path] = set()

logger.remove()
logger.configure(extra={"component": "proofcell"})
logger.add(sys.stderr, level=os.environ.get("PROOFCELL_LOG_LEVEL", "INFO"), format=_FORMAT, colorize=True)


def setup_logging(log_dir: Path | None = None) -> Path:
    """Idempotently attach the JSON file sink. Returns the log file path."""
    from proofcell.core.config import get_settings

    log_file = Path(log_dir or get_settings().paths.logs_dir) / "proofcell.log"
    if log_file not in _files:
        log_file.parent.mkdir(parents=True, exist_ok=True)
        logger.add(log_file, level="DEBUG", serialize=True, rotation="10 MB", retention=5, encoding="utf-8")
        _files.add(log_file)
    return log_file


def get_logger(component: str):
    return logger.bind(component=component)
