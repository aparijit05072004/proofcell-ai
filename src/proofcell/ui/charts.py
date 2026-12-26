"""Plotly figures. Colours are a colour-blind-checked palette; every chart has a table next to it in the UI."""

from __future__ import annotations

import pandas as pd
import plotly.graph_objects as go

INK, MUTED, GRID, SURFACE = "#191919", "#666666", "#e6e8eb", "#ffffff"
SERIES = {"MATCH": "#257de0", "REVIEW": "#f47230", "ABSTAIN": "#00b894"}  # fixed per outcome, whatever is filtered
SYMBOL = {"MATCH": "circle", "REVIEW": "diamond", "ABSTAIN": "square"}
POSITIVE, NEGATIVE = "#ec4647", "#257de0"  # diverging pair: raises / lowers the anomaly score


def _style(fig: go.Figure, height: int, x: str = "", y: str = "") -> go.Figure:
    fig.update_layout(height=height, margin={"l": 8, "r": 16, "t": 28, "b": 8}, paper_bgcolor=SURFACE, plot_bgcolor=SURFACE,
                      font={"color": INK, "size": 13}, hoverlabel={"bgcolor": SURFACE, "font": {"color": INK}},
                      legend={"orientation": "h", "y": 1.08, "x": 0, "font": {"color": MUTED}})
    axis = {"gridcolor": GRID, "zeroline": False, "linecolor": GRID, "tickfont": {"color": MUTED}, "automargin": True}
    fig.update_xaxes(title={"text": x, "font": {"color": MUTED}}, **axis)
    fig.update_yaxes(title={"text": y, "font": {"color": MUTED}}, **axis)
    return fig


def anomaly_scatter(df: pd.DataFrame, threshold: float | None = None, highlight: str | None = None) -> go.Figure:
    fig = go.Figure()
    for status, colour in SERIES.items():
        part = df[df["rule_status"] == status]
        if part.empty:
            continue
        fig.add_scatter(x=part["if_score"], y=part["xgb_prob"], mode="markers", name=status.title(), customdata=part[["case_id", "vendor"]],
                        marker={"size": 9, "color": colour, "symbol": SYMBOL[status], "line": {"width": 2, "color": SURFACE}},
                        hovertemplate="<b>%{customdata[0]}</b> (%{customdata[1]})<br>Isolation score %{x:.3f}<br>"
                                      "Anomaly probability %{y:.3f}<extra></extra>")
    chosen = df[df["case_id"] == highlight] if highlight else df.iloc[0:0]
    if not chosen.empty:
        fig.add_scatter(x=chosen["if_score"], y=chosen["xgb_prob"], mode="markers+text", text=[highlight], textposition="top center",
                        showlegend=False, hoverinfo="skip", marker={"size": 18, "color": "rgba(0,0,0,0)", "line": {"width": 2, "color": INK}})
    if threshold is not None:
        fig.add_hline(y=threshold, line={"color": MUTED, "width": 1}, annotation_text="model threshold",
                      annotation_font={"color": MUTED, "size": 11}, annotation_position="bottom right")
    return _style(fig, 430, "Isolation Forest score (higher = more unusual)", "XGBoost anomaly probability")


def shap_waterfall(contributions: list[dict]) -> go.Figure:
    rows = contributions[::-1]
    names = [f"{c['feature'].replace('_', ' ')} = {'missing' if c['value'] is None else format(c['value'], '.4g')}" for c in rows]
    fig = go.Figure(go.Waterfall(orientation="h", y=names, x=[c["shap"] for c in rows], measure=["relative"] * len(rows),
                                 increasing={"marker": {"color": POSITIVE}}, decreasing={"marker": {"color": NEGATIVE}},
                                 connector={"line": {"color": GRID, "width": 1}}, text=[f"{c['shap']:+.2f}" for c in rows],
                                 textposition="outside", cliponaxis=False, width=0.55,
                                 hovertemplate="%{y}<br>SHAP %{x:+.3f}<extra></extra>"))
    fig.update_layout(showlegend=False)
    return _style(fig, 90 + 42 * len(rows), "Contribution to the anomaly score (log-odds): red raises it, blue lowers it")


def rank_comparison(hits: list[dict]) -> pd.DataFrame:
    """Rank of every passage at each retrieval stage: a table reads better than a chart for exact ranks."""
    return pd.DataFrame([{"Final": i, "Dense rank": h.get("dense_rank"), "BM25 rank": h.get("bm25_rank"), "Cosine": h.get("dense_score"),
                          "BM25": h.get("bm25_score"), "RRF": h.get("rrf_score"), "Cross-encoder": h.get("rerank_score"),
                          "Document": h.get("doc_type"), "Page": h.get("page"), "Passage": h["chunk_id"][-14:]}
                         for i, h in enumerate(hits, 1)])


def three_way_table(lines: list[dict]) -> pd.DataFrame:
    def num(v):
        return None if v in (None, "") else float(v)

    rows = []
    for x in lines:
        mq, bq, sr, br = (num(x.get(k)) for k in ("measured_qty", "billed_qty", "supported_rate", "billed_rate"))
        expected = mq * sr if mq is not None and sr is not None else None
        billed = num(x.get("amount"))
        rows.append({"Item": x.get("item_code"), "Measured qty (MB)": mq, "Billed qty (invoice)": bq, "Supported rate (WO)": sr,
                     "Billed rate (invoice)": br, "Expected amount": expected, "Billed amount": billed,
                     "Difference": None if None in (expected, billed) else round(billed - expected, 2)})
    return pd.DataFrame(rows)
