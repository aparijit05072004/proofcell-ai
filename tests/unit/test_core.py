"""Phase 1: configuration, logging, money arithmetic, metrics."""

from decimal import Decimal

import numpy as np
import pytest

from proofcell.core import config
from proofcell.core.money import calc, format_inr, paise, to_decimal
from proofcell.eval.metrics import cer_counts, cluster_bootstrap, mcnemar_exact, numeric_tokens, wer_counts


def test_settings_load_yaml_and_resolve_paths():
    s = config.get_settings()
    assert s.seed == 42
    assert s.paths.synthetic_dir.is_absolute()
    assert s.ssl.active().patch_size in (128, 256)
    assert s.anomaly.amount_tolerance_inr == 1.0


def test_env_overrides_yaml(monkeypatch):
    monkeypatch.setenv("PROOFCELL_SEED", "7")
    monkeypatch.setenv("PROOFCELL_SSL__PROFILE", "colab_t4")
    config.get_settings.cache_clear()
    try:
        s = config.get_settings()
        assert s.seed == 7
        assert s.ssl.active().batch_size == 32
    finally:
        config.get_settings.cache_clear()


def test_logger_writes_json(tmp_path):
    from proofcell.core.logger import get_logger, setup_logging

    path = setup_logging(tmp_path)
    get_logger("test").info("hello")
    assert path.exists()


@pytest.mark.parametrize("text,value", [("10,00,000.00", "1000000.00"), ("1,000,000.50", "1000000.50"),
                                        ("₹ 1,250.00", "1250.00"), ("INR 960", "960"), ("-0.48", "-0.48")])
def test_to_decimal_accepts_indian_and_western_grouping(text, value):
    assert to_decimal(text) == Decimal(value)


@pytest.mark.parametrize("bad", ["1,00,0.00", "12,34,5", "abc", ""])
def test_to_decimal_rejects_malformed(bad):
    with pytest.raises(ValueError):
        to_decimal(bad)


def test_money_helpers():
    assert format_inr(Decimal("1000000")) == "10,00,000.00"
    assert paise(Decimal("1.005")) == Decimal("1.01")
    assert calc("multiply", [Decimal("1250"), Decimal("800")]) == Decimal("1000000")
    assert calc("percent", [Decimal("1000000"), Decimal("12")]) == Decimal("120000")
    assert calc("add", [Decimal("1"), Decimal("2.5")]) == Decimal("3.5")


def test_text_metrics():
    assert cer_counts("INV-2026-0001", "INV-2026-0001") == (0, 13)
    assert cer_counts("lNV-2026-0001", "INV-2026-0001")[0] == 1
    assert wer_counts("total payable", "total payable inr") == (1, 3)
    assert numeric_tokens("Qty 1,250.00 at 800.00 each") == ["1,250.00", "800.00"]


def test_cluster_bootstrap_and_mcnemar():
    groups = np.repeat(np.arange(10), 3)
    vals = np.ones(30)
    r = cluster_bootstrap(groups, lambda idx: float(vals[idx].mean()), n=200)
    assert r["ci95"] == [1.0, 1.0] and r["mean"] == 1.0
    m = mcnemar_exact([1, 1, 1, 1], [0, 0, 0, 0], [1, 1, 1, 1])
    assert m["only_b_correct"] == 4 and m["only_a_correct"] == 0
