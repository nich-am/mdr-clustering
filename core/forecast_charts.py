"""
core/forecast_charts.py
-----------------------
Plotly figures for the forecast page. Transparent backgrounds and mid-tone
colours so they stay readable in both Streamlit light and dark themes
(render with st.plotly_chart(..., theme="streamlit")).
"""

import numpy as np
import pandas as pd
import plotly.graph_objects as go

TEAL, AMBER, GREY = "#2A9D8F", "#E9A23B", "#8D99AE"
RED, BLUE, PURPLE = "#E4572E", "#4C8DD6", "#9B6BD6"
CONF_COLORS = {"High": TEAL, "Medium": AMBER, "Low": GREY}
REC_COLORS = {
    "Add to min-max": RED, "Review min-max levels": AMBER,
    "Pre-provision for event": BLUE, "No action": GREY,
}
TYPE_PALETTE = [BLUE, TEAL, AMBER, PURPLE, RED, GREY]


def _layout(fig, height=420, left=10):
    fig.update_layout(
        height=height, paper_bgcolor="rgba(0,0,0,0)", plot_bgcolor="rgba(0,0,0,0)",
        margin=dict(l=left, r=20, t=95, b=40),
        title=dict(y=0.96, yanchor="top"),
        legend=dict(orientation="h", y=1.0, yanchor="bottom", x=0),
    )
    fig.update_xaxes(showgrid=True, gridcolor="rgba(128,128,128,0.2)", zeroline=False)
    fig.update_yaxes(showgrid=True, gridcolor="rgba(128,128,128,0.2)", zeroline=False)
    return fig


def _label(key: str) -> str:
    return key.replace(" | ", " - ")


# ── Forecast: likely findings ──────────────────────────────────────────────
def fig_defect_probability(pred: pd.DataFrame, top_n: int = 15) -> go.Figure:
    d = pred.head(top_n).iloc[::-1]
    fig = go.Figure()
    for conf in ("High", "Medium", "Low"):
        s = d[d["confidence"] == conf]
        if s.empty:
            continue
        fig.add_trace(go.Bar(
            y=[_label(k) for k in s["defect_key"]], x=s["probability"] * 100,
            orientation="h", name=f"{conf} confidence", marker_color=CONF_COLORS[conf],
            error_x=dict(type="data", symmetric=False,
                         array=((s["p_high"] - s["probability"]) * 100).clip(lower=0),
                         arrayminus=((s["probability"] - s["p_low"]) * 100).clip(lower=0),
                         color="rgba(128,128,128,0.8)", thickness=1.2),
            customdata=np.c_[s["baseline"] * 100, s["expected_count"], s["events_seen"]],
            hovertemplate=("<b>%{y}</b><br>Chance: %{x:.0f}%<br>"
                           "Plain frequency (ignoring age): %{customdata[0]:.0f}%<br>"
                           "Expected NRCs: %{customdata[1]:.1f}<br>"
                           "Seen in %{customdata[2]} past events<extra></extra>"),
        ))
    fig.add_trace(go.Scatter(
        y=[_label(k) for k in d["defect_key"]], x=d["baseline"] * 100, mode="markers",
        name="Plain frequency (ignores age)",
        marker=dict(symbol="diamond", size=10, color=PURPLE,
                    line=dict(color="rgba(160,160,160,0.95)", width=1.5)),
        hoverinfo="skip"))
    fig.update_layout(barmode="overlay", title=f"Top {len(d)} likely findings",
                      xaxis_title="Chance this finding appears (%)", xaxis_range=[0, 105])
    return _layout(fig, max(380, 30 * len(d) + 120), left=260)


# ── Forecast: how probability moves with age ───────────────────────────────
def fig_age_curves(curve: pd.DataFrame, target_age=None, event_ages=None) -> go.Figure:
    fig = go.Figure()
    for i, k in enumerate(curve["defect_key"].unique()):
        s = curve[curve["defect_key"] == k]
        fig.add_trace(go.Scatter(x=s["age_years"], y=s["probability"] * 100, mode="lines",
                                 name=_label(k), line=dict(width=2.5)))
    if event_ages is not None and len(event_ages):
        fig.add_trace(go.Scatter(x=list(event_ages), y=[1.5] * len(event_ages), mode="markers",
                                 name="Past events", marker=dict(symbol="line-ns-open", size=12,
                                 color="rgba(128,128,128,0.9)"), hoverinfo="x"))
    if target_age is not None and not pd.isna(target_age):
        fig.add_vline(x=float(target_age), line_dash="dash", line_color=RED,
                      annotation_text="This aircraft", annotation_position="top")
    fig.update_layout(title="How the chance of each finding changes with aircraft age",
                      xaxis_title="Aircraft age at event (years)",
                      yaxis_title="Chance (%)", yaxis_range=[0, 100])
    return _layout(fig, 440)


# ── Forecast: parts ────────────────────────────────────────────────────────
def fig_parts_forecast(parts: pd.DataFrame, top_n: int = 20) -> go.Figure:
    d = parts.sort_values("expected_qty", ascending=False).head(top_n).iloc[::-1].copy()
    d["_lbl"] = [f"{str(r.material_description)[:30]} ({str(r.part_number)[:22]})"
                 for r in d.itertuples()]
    fig = go.Figure()
    for rec, color in REC_COLORS.items():
        s = d[d["recommendation"] == rec]
        if s.empty:
            continue
        fig.add_trace(go.Bar(
            y=s["_lbl"],
            x=s["expected_qty"], orientation="h", name=rec, marker_color=color,
            text=[f"{p*100:.0f}%" for p in s["p_needed"]], textposition="outside",
            customdata=np.c_[s["qty_if_needed"], s["p_needed"] * 100],
            hovertemplate=("<b>%{y}</b><br>Expected qty per event: %{x:.1f}<br>"
                           "Qty when needed: %{customdata[0]:.1f}<br>"
                           "Chance needed: %{customdata[1]:.0f}%<extra></extra>")))
    fig.update_layout(barmode="stack", title=f"Top {len(d)} parts by expected quantity "
                      "(label = chance the part is needed)", xaxis_title="Expected quantity per event")
    fig.update_yaxes(categoryorder="array", categoryarray=d["_lbl"].tolist())
    return _layout(fig, max(400, 28 * len(d) + 130), left=300)


# ── Archive explorer ───────────────────────────────────────────────────────
def fig_archive_scatter(events: pd.DataFrame) -> go.Figure:
    e = events[events["age_years"].notna()]
    fig = go.Figure()
    for i, (typ, g) in enumerate(e.groupby("ac_type")):
        col = TYPE_PALETTE[i % len(TYPE_PALETTE)]
        fig.add_trace(go.Scatter(
            x=g["age_years"], y=g["total_nrcs"], mode="markers", name=str(typ),
            marker=dict(size=11, color=col, line=dict(width=1, color="rgba(0,0,0,0.4)")),
            text=g["ac_reg"] + " / " + g["event_id"],
            hovertemplate="<b>%{text}</b><br>Age %{x:.1f} y<br>%{y} NRCs<extra></extra>"))
        if len(g) >= 4 and g["age_years"].nunique() >= 3:
            m, b = np.polyfit(g["age_years"].astype(float), g["total_nrcs"].astype(float), 1)
            xs = np.array([g["age_years"].min(), g["age_years"].max()])
            fig.add_trace(go.Scatter(x=xs, y=m * xs + b, mode="lines", showlegend=False,
                                     line=dict(color=col, dash="dot", width=2), hoverinfo="skip"))
    fig.update_layout(title="Findings per event vs aircraft age (dotted = linear trend per type)",
                      xaxis_title="Aircraft age at event (years)", yaxis_title="NRCs in event")
    return _layout(fig, 420)


def fig_defect_age_heatmap(freq: pd.DataFrame, n_by_band: pd.Series) -> go.Figure:
    z = freq.to_numpy(float) * 100
    xl = [f"{b} (n={n_by_band[b]})" for b in freq.columns]
    fig = go.Figure(go.Heatmap(
        z=z, x=xl, y=[_label(k) for k in freq.index], colorscale="YlGnBu",
        zmin=0, zmax=100, text=np.round(z).astype(int), texttemplate="%{text}%",
        colorbar=dict(title="% of events"),
        hovertemplate="<b>%{y}</b><br>%{x}<br>Present in %{z:.0f}% of events<extra></extra>"))
    fig.update_layout(title="How often each finding appears, by aircraft age band")
    fig.update_yaxes(autorange="reversed", showgrid=False)
    fig.update_xaxes(showgrid=False)
    return _layout(fig, max(380, 30 * len(freq) + 120), left=260)


# ── Backtest ───────────────────────────────────────────────────────────────
def fig_calibration(cal: pd.DataFrame) -> go.Figure:
    fig = go.Figure()
    fig.add_trace(go.Scatter(x=[0, 100], y=[0, 100], mode="lines", name="Perfect",
                             line=dict(dash="dash", color="rgba(128,128,128,0.8)")))
    fig.add_trace(go.Scatter(
        x=cal["mean_pred"] * 100, y=cal["observed"] * 100, mode="markers+lines",
        name="Forecast", line=dict(color=TEAL, width=2),
        marker=dict(size=np.clip(cal["n"] / cal["n"].max() * 26 + 6, 6, 32), color=TEAL),
        customdata=cal["n"],
        hovertemplate="Said %{x:.0f}% - happened %{y:.0f}%<br>%{customdata} predictions<extra></extra>"))
    fig.update_layout(title="Calibration: when the forecast says X%, how often did it happen?",
                      xaxis_title="Forecast chance (%)", yaxis_title="Actually happened (%)",
                      xaxis_range=[0, 100], yaxis_range=[0, 100])
    return _layout(fig, 400)


def fig_strictness_scan(scan: pd.DataFrame) -> go.Figure:
    fig = go.Figure(go.Scatter(
        x=scan["strictness"], y=scan["improvement_pct"], mode="markers+lines",
        line=dict(color=BLUE, width=2), marker=dict(size=9, color=BLUE),
        hovertemplate="Window %{x}<br>%{y:+.1f}% vs plain frequency<extra></extra>"))
    fig.add_hline(y=0, line_dash="dash", line_color="rgba(128,128,128,0.8)")
    fig.update_layout(title="Does age weighting beat plain frequency? (higher = better)",
                      xaxis_title="Similarity window (1.0 = about one std-dev wide)",
                      yaxis_title="Improvement in accuracy (%)")
    return _layout(fig, 360)
