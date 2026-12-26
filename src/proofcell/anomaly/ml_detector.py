"""Isolation Forest (unsupervised, clean-only) + XGBoost (supervised) anomaly detectors.

Isolation Forest score follows Liu et al. (2008): s(x, n) = 2^(-E[h(x)] / c(n)), in (0, 1];
scikit-learn's score_samples returns -s, so s = -score_samples. XGBoost handles class
imbalance with scale_pos_weight = negatives / positives. Thresholds are chosen on the
validation split only; the test split is never touched during fitting.
"""

from __future__ import annotations

import json
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from sklearn.ensemble import IsolationForest
from sklearn.impute import SimpleImputer
from xgboost import XGBClassifier

from proofcell.anomaly.features import FEATURES, LEAKY
from proofcell.eval.metrics import best_f1_threshold

assert not set(FEATURES) & LEAKY, "label/identity columns must never be features"


class AnomalyDetector:
    def __init__(self, iforest_params: dict | None = None, xgb_params: dict | None = None, seed: int = 42):
        self.seed = seed
        self.iforest_params = {"n_estimators": 300, **(iforest_params or {})}
        self.xgb_params = dict(xgb_params or {})
        self.imputer: SimpleImputer | None = None
        self.iforest: IsolationForest | None = None
        self.xgb: XGBClassifier | None = None
        self.thresholds: dict[str, float] = {}
        self.meta: dict = {}

    def _x(self, df: pd.DataFrame) -> np.ndarray:
        return df[FEATURES].astype(float).to_numpy()

    def fit(self, train: pd.DataFrame, val: pd.DataFrame) -> AnomalyDetector:
        clean = train[train["y"] == 0]
        self.imputer = SimpleImputer(strategy="median").fit(self._x(clean))
        self.iforest = IsolationForest(random_state=self.seed, contamination="auto", **self.iforest_params)
        self.iforest.fit(self.imputer.transform(self._x(clean)))
        params = dict(self.xgb_params)
        early = params.pop("early_stopping_rounds", 40)
        pos, neg = int(train["y"].sum()), int((train["y"] == 0).sum())
        self.xgb = XGBClassifier(**params, scale_pos_weight=neg / max(pos, 1), eval_metric="aucpr",
                                 early_stopping_rounds=early, random_state=self.seed, n_jobs=2, tree_method="hist")
        self.xgb.fit(self._x(train), train["y"], eval_set=[(self._x(val), val["y"])], verbose=False)
        s = self.score(val)
        self.thresholds = {
            "iforest": best_f1_threshold(val["y"], s["if_score"]),
            "xgboost": best_f1_threshold(val["y"], s["xgb_prob"]),
            "hybrid_xgb": best_f1_threshold(val["y"], np.maximum(val["rule_flag"], s["xgb_prob"])),
            "hybrid_iforest": best_f1_threshold(val["y"], np.maximum(val["rule_flag"], s["if_score"])),
        }
        self.meta = {"train_rows": len(train), "train_clean_rows": len(clean), "val_rows": len(val),
                     "scale_pos_weight": round(neg / max(pos, 1), 4), "best_iteration": int(self.xgb.best_iteration),
                     "features": FEATURES}
        return self

    def score(self, df: pd.DataFrame) -> pd.DataFrame:
        x = self._x(df)
        return pd.DataFrame({"if_score": -self.iforest.score_samples(self.imputer.transform(x)),
                             "xgb_prob": self.xgb.predict_proba(x)[:, 1]}, index=df.index)

    def save(self, out_dir: Path) -> None:
        out_dir.mkdir(parents=True, exist_ok=True)
        joblib.dump({"imputer": self.imputer, "iforest": self.iforest}, out_dir / "isolation_forest.joblib")
        self.xgb.save_model(out_dir / "xgboost.json")
        (out_dir / "detector.json").write_text(json.dumps(
            {"thresholds": self.thresholds, "meta": self.meta, "seed": self.seed,
             "iforest_params": self.iforest_params, "xgb_params": self.xgb_params}, indent=2), encoding="utf-8")

    @classmethod
    def load(cls, model_dir: Path) -> AnomalyDetector:
        info = json.loads((model_dir / "detector.json").read_text(encoding="utf-8"))
        det = cls(info["iforest_params"], info["xgb_params"], info["seed"])
        parts = joblib.load(model_dir / "isolation_forest.joblib")
        det.imputer, det.iforest = parts["imputer"], parts["iforest"]
        det.xgb = XGBClassifier()
        det.xgb.load_model(model_dir / "xgboost.json")
        det.thresholds, det.meta = info["thresholds"], info["meta"]
        return det
