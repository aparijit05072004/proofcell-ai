"""Shared fixtures. The tiny synthetic suite (6 vendors x 5 cases, ~3 s) never touches data/."""

from __future__ import annotations

from pathlib import Path

import pytest

from proofcell.core.config import get_settings


@pytest.fixture(scope="session")
def tiny_suite(tmp_path_factory) -> Path:
    from proofcell.data.synthetic_generator import generate

    root = tmp_path_factory.mktemp("suite") / "synthetic"
    generate(root, seed=42, n_vendors=6, cases_per_vendor=5, erp_min=6, erp_max=8)
    return root


@pytest.fixture(scope="session")
def ingestor():
    from proofcell.ingestion.pipeline import Ingestor
    from proofcell.ingestion.registry import DocumentRegistry

    return Ingestor(get_settings(), registry=DocumentRegistry())


@pytest.fixture(scope="session")
def ocr_available() -> bool:
    s = get_settings()
    return (s.paths.models_dir / "ocr" / s.ingestion.ocr_det_model).exists()
