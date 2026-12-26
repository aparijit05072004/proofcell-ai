"""Phase 2/5: generator, grouped splits, leakage guards, ML detector persistence, CLI."""

import json

import numpy as np
import pandas as pd
import pytest

from proofcell.anomaly.features import FEATURES, LEAKY
from proofcell.data.splits import assert_no_leakage, group_split


def test_tiny_suite_structure(tiny_suite):
    labels = [json.loads(x) for x in (tiny_suite / "labels.jsonl").read_text(encoding="utf-8").splitlines()]
    assert len(labels) == 30
    by_split = {}
    for row in labels:
        by_split.setdefault(row["split"], set()).add(row["vendor"])
    assert not (by_split["train"] & by_split["test"]) and not (by_split["train"] & by_split["val"])
    anchor = next(r for r in labels if r["case_id"] == "PC-0001")
    assert anchor["scenario"] == "quantity_mismatch" and anchor["difference_inr"] == "200000.00"
    for name in ("work_order.pdf", "measurement.xlsx", "invoice.pdf"):
        assert (tiny_suite / "cases" / "PC-0001" / name).exists()
    assert (tiny_suite / "erp_history.csv").exists() and (tiny_suite / "manifest.json").exists()


def test_generator_is_deterministic(tiny_suite, tmp_path):
    from proofcell.data.synthetic_generator import generate

    again = tmp_path / "synthetic"
    generate(again, seed=42, n_vendors=6, cases_per_vendor=5, erp_min=6, erp_max=8)
    assert (again / "labels.jsonl").read_bytes() == (tiny_suite / "labels.jsonl").read_bytes()
    assert (again / "cases/PC-0001/invoice.pdf").read_bytes() == (tiny_suite / "cases/PC-0001/invoice.pdf").read_bytes()


def test_group_split_has_no_leakage():
    groups = list(np.repeat([f"V{i}" for i in range(40)], 5))
    assignment = group_split(groups, (0.7, 0.15, 0.15), seed=1, force_train=["V0"])
    rows = [{"vendor": g, "split": assignment[g]} for g in groups]
    assert_no_leakage(rows, "vendor")
    assert {"train", "val", "test"} == set(assignment.values()) and assignment["V0"] == "train"
    with pytest.raises(AssertionError):
        assert_no_leakage([{"vendor": "A", "split": "train"}, {"vendor": "A", "split": "test"}], "vendor")


def test_feature_list_excludes_label_leaks():
    assert not set(FEATURES) & set(LEAKY)
    assert len(FEATURES) == len(set(FEATURES))


def test_detector_fit_save_load_roundtrip(tmp_path):
    from proofcell.anomaly.ml_detector import AnomalyDetector

    rng = np.random.default_rng(0)
    n = 160
    df = pd.DataFrame(rng.normal(size=(n, len(FEATURES))), columns=FEATURES)
    df["y"] = (df[FEATURES[2]] + 0.3 * rng.normal(size=n) > 0.4).astype(int)
    df["rule_flag"] = 0
    train, val = df.iloc[:110].reset_index(drop=True), df.iloc[110:].reset_index(drop=True)
    det = AnomalyDetector({"n_estimators": 50}, {"n_estimators": 60, "max_depth": 2, "early_stopping_rounds": 10},
                          seed=0).fit(train, val)
    s1 = det.score(val)
    det.save(tmp_path)
    s2 = AnomalyDetector.load(tmp_path).score(val)
    assert np.allclose(s1.to_numpy(float), s2.to_numpy(float))
    assert {"xgb_prob", "if_score"} <= set(s1.columns) and set(det.thresholds) >= {"iforest", "xgboost"}


def test_cli_help_and_parser():
    from proofcell.cli import build_parser

    with pytest.raises(SystemExit) as e:
        build_parser().parse_args(["--help"])
    assert e.value.code == 0
    args = build_parser().parse_args(["audit", "PC-0001", "--scan"])
    assert args.case_id == "PC-0001" and args.scan
