"""Shared UI components: styling, KPI cards, Plotly theme and small helpers."""
from __future__ import annotations

import html
import math

import numpy as np
import plotly.graph_objects as go
import streamlit as st

from src.financial_metrics import METRIC_DEFINITIONS, currency_symbol

NAVY, TEAL, GREEN, RED, GREY, AMBER = "#1F3A5F", "#2A7F8E", "#2E7D32", "#C0392B", "#8A94A6", "#B7791F"
FONT = "Inter, -apple-system, 'Segoe UI', Roboto, Helvetica, Arial, sans-serif"

CSS = f"""
<style>
html, body, [class*="css"] {{ font-family: {FONT}; }}
.block-container {{ padding-top: 2.2rem; padding-bottom: 3rem; max-width: 1280px; }}
h1, h2, h3 {{ color: {NAVY}; letter-spacing: -0.01em; }}
h1 {{ font-size: 1.7rem !important; margin-bottom: 0.2rem; }}
.page-sub {{ color: #5B6573; font-size: 0.95rem; margin-bottom: 1.1rem; }}
.kpi {{ background: #FFFFFF; border: 1px solid #E1E6ED; border-top: 3px solid {NAVY}; border-radius: 6px;
        padding: 14px 16px 12px 16px; min-height: 128px; }}
.kpi .label {{ font-size: 0.74rem; text-transform: uppercase; letter-spacing: .06em; color: #5B6573; font-weight: 600; }}
.kpi .value {{ font-size: 1.65rem; font-weight: 700; color: #1B2430; margin-top: 4px; line-height: 1.15; }}
.kpi .sub {{ font-size: 0.78rem; color: #5B6573; margin-top: 4px; }}
.kpi.pos .value {{ color: {GREEN}; }} .kpi.neg .value {{ color: {RED}; }}
.kpi.pos {{ border-top-color: {GREEN}; }} .kpi.neg {{ border-top-color: {RED}; }}
.callout {{ background: #F4F6F9; border-left: 4px solid {NAVY}; padding: 12px 16px; border-radius: 4px;
            font-size: 0.93rem; line-height: 1.55; }}
.callout.warn {{ border-left-color: {AMBER}; background: #FBF6EC; }}
.badge {{ display:inline-block; padding: 2px 8px; border-radius: 10px; font-size: .72rem; font-weight:600;
          background:#E8EDF4; color:{NAVY}; }}
[data-testid="stSidebar"] {{ background: #F4F6F9; border-right: 1px solid #E1E6ED; }}
[data-testid="stSidebar"] h1 {{ font-size: 1.15rem !important; }}
.small-note {{ color:#5B6573; font-size:.8rem; }}
</style>
"""


def inject_css() -> None:
    st.markdown(CSS, unsafe_allow_html=True)


def page_header(title: str, subtitle: str) -> None:
    st.markdown(f"# {title}")
    st.markdown(f'<div class="page-sub">{html.escape(subtitle)}</div>', unsafe_allow_html=True)


def metric_help(name: str) -> str:
    """Tooltip text (definition, formula, meaning) for a metric."""
    d = METRIC_DEFINITIONS.get(name)
    if not d:
        return ""
    return f"{d['definition']} Formula: {d['formula']}. {d['meaning']} [{d['kind']}; unit: {d['unit']}]"


def kpi_card(label: str, value: str, sub: str = "", tone: str = "", help_metric: str | None = None) -> None:
    tip = html.escape(metric_help(help_metric or label), quote=True)
    st.markdown(
        f'<div class="kpi {tone}" title="{tip}"><div class="label">{html.escape(label)}</div>'
        f'<div class="value">{html.escape(value)}</div><div class="sub">{html.escape(sub)}</div></div>',
        unsafe_allow_html=True,
    )


def callout(text: str, warn: bool = False) -> None:
    st.markdown(f'<div class="callout{" warn" if warn else ""}">{text}</div>', unsafe_allow_html=True)


def tone_for(x: float) -> str:
    if not math.isfinite(x):
        return ""
    return "pos" if x > 0 else "neg" if x < 0 else ""


def style_fig(fig: go.Figure, title: str, xtitle: str = "", ytitle: str = "", height: int = 380) -> go.Figure:
    fig.update_layout(
        title=dict(text=title, font=dict(size=15, color=NAVY), x=0.0, xanchor="left"),
        xaxis_title=xtitle, yaxis_title=ytitle, height=height,
        font=dict(family=FONT, size=12, color="#1B2430"),
        plot_bgcolor="white", paper_bgcolor="white",
        margin=dict(l=60, r=20, t=55, b=50),
        legend=dict(orientation="h", yanchor="bottom", y=1.02, xanchor="right", x=1, font=dict(size=11)),
        hoverlabel=dict(font_size=12),
    )
    fig.update_xaxes(showgrid=False, linecolor="#C9CFD8", ticks="outside")
    fig.update_yaxes(gridcolor="#EEF1F5", linecolor="#C9CFD8", zeroline=False)
    return fig


def money_tick_prefix(code: str) -> str:
    return currency_symbol(code)


def gaussian_kde(values: np.ndarray, grid: np.ndarray, max_points: int = 5000, seed: int = 0) -> np.ndarray:
    """Gaussian kernel density estimate (Silverman bandwidth) evaluated on ``grid``."""
    v = np.asarray(values, float)
    if v.size > max_points:
        v = np.random.default_rng(seed).choice(v, max_points, replace=False)
    sd = v.std(ddof=1)
    iqr = np.subtract(*np.percentile(v, [75, 25]))
    h = 0.9 * min(sd, iqr / 1.34 if iqr > 0 else sd) * v.size ** (-0.2)
    h = max(h, 1e-9)
    z = (grid[:, None] - v[None, :]) / h
    return np.exp(-0.5 * z * z).sum(axis=1) / (v.size * h * math.sqrt(2 * math.pi))
