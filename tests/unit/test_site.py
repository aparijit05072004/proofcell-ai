"""The public site may show only numbers and models that the repository can back up."""
import json
import shutil
import subprocess

import pytest

from proofcell.core.config import get_settings
from proofcell.reporting import site

ROOT = get_settings().root


def test_site_numbers_match_the_committed_reports():
    shown = json.loads((ROOT / "site/data/results.json").read_text(encoding="utf-8"))
    assert shown == json.loads(json.dumps(site.results(get_settings())))


@pytest.mark.skipif(not shutil.which("node"), reason="needs Node.js")
def test_browser_engine_repeats_the_python_results():
    done = subprocess.run(["node", "site/engine.test.mjs"], cwd=ROOT, capture_output=True, text=True, encoding="utf-8")
    assert done.returncode == 0, done.stdout + done.stderr
    assert "18 identical" in done.stdout
