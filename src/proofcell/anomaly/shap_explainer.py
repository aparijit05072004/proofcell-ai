"""SHAP explanations for the XGBoost detector (Lundberg & Lee, 2017).

Uses shap.TreeExplainer (exact TreeSHAP). If the shap package is unavailable, XGBoost's
native pred_contribs computes the same TreeSHAP values. Values are in log-odds units.
"""

from __future__ import annotations

from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from proofcell.anomaly.features import FEATURES


def shap_values(model, frame: pd.DataFrame) -> tuple[np.ndarray, float]:
    x = frame[FEATURES].astype(float)
    try:
        import shap

        explainer = shap.TreeExplainer(model)
        values = np.asarray(explainer.shap_values(x))
        base = float(np.ravel(explainer.expected_value)[0])
    except ImportError:
        import xgboost as xgb

        contrib = model.get_booster().predict(xgb.DMatrix(x, feature_names=FEATURES), pred_contribs=True)
        values, base = contrib[:, :-1], float(contrib[0, -1])
    return values, base


def explain_row(model, row: pd.DataFrame, top: int = 6) -> dict:
    values, base = shap_values(model, row)
    phi = values[0]
    total = float(np.abs(phi).sum()) or 1.0
    order = np.argsort(-np.abs(phi))[:top]
    return {"base_logit": round(base, 4), "logit": round(base + float(phi.sum()), 4),
            "contributions": [{"feature": FEATURES[i], "value": None if pd.isna(row[FEATURES[i]].iloc[0])
                               else round(float(row[FEATURES[i]].iloc[0]), 4), "shap": round(float(phi[i]), 4),
                               "share_of_abs": round(abs(float(phi[i])) / total, 4)} for i in order]}


def plot_summary(model, frame: pd.DataFrame, path: Path) -> None:
    values, _ = shap_values(model, frame)
    mean_abs = np.abs(values).mean(axis=0)
    order = np.argsort(mean_abs)
    fig, ax = plt.subplots(figsize=(7, 6))
    ax.barh([FEATURES[i] for i in order], mean_abs[order], color="#2F6F8F")
    ax.set_xlabel("mean |SHAP| (log-odds)")
    ax.set_title("XGBoost anomaly detector - global feature importance (test split)")
    fig.tight_layout()
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path, dpi=130)
    plt.close(fig)


def plot_case(explanation: dict, title: str, path: Path) -> None:
    contrib = explanation["contributions"][::-1]
    labels = [f"{c['feature']} = {c['value']}" for c in contrib]
    vals = [c["shap"] for c in contrib]
    fig, ax = plt.subplots(figsize=(7.5, 3.6))
    ax.barh(labels, vals, color=["#B5462F" if v > 0 else "#2F6F8F" for v in vals])
    ax.axvline(0, color="#333", linewidth=0.8)
    ax.set_xlabel("SHAP contribution to anomaly log-odds")
    ax.set_title(title, fontsize=10)
    fig.tight_layout()
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path, dpi=130)
    plt.close(fig)
