"""Page 1: Executive Summary."""
from __future__ import annotations

import math

import numpy as np
import plotly.graph_objects as go
import streamlit as st

from src.financial_metrics import (
    fmt_millions, fmt_money, fmt_pct, margin_of_safety, upside_pct, verdict,
)
from src.pipeline import Analysis
from src.reporting import DISCLAIMER, summary_table_formatted

from .components import GREEN, GREY, NAVY, RED, TEAL, callout, kpi_card, page_header, style_fig, tone_for


def football_field(a: Analysis) -> go.Figure:
    ccy = a.result.inputs.currency
    price, iv, s = a.result.inputs.market_price, a.result.value_per_share, a.stats
    sc = a.scenarios["Value per share"].dropna()
    grid = a.wacc_g.to_numpy()
    grid = grid[np.isfinite(grid)]
    bars = [
        ("WACC / growth grid (min-max)", float(grid.min()), float(grid.max()), GREY),
        ("Bear to bull scenarios", float(sc.min()), float(sc.max()), TEAL),
        ("Monte Carlo P25-P75", s["p25"], s["p75"], NAVY),
        ("Monte Carlo P5-P95", s["p5"], s["p95"], "#5B7DA8"),
    ]
    fig = go.Figure()
    for name, lo, hi, col in bars:
        fig.add_bar(y=[name], x=[hi - lo], base=[lo], orientation="h", marker_color=col, name=name, showlegend=False,
                    hovertemplate=f"{name}<br>{fmt_money(lo, ccy)} to {fmt_money(hi, ccy)}<extra></extra>")
    fig.add_vline(x=iv, line=dict(color=GREEN, width=2), annotation_text=f"Base case {fmt_money(iv, ccy)}",
                  annotation_position="top", annotation_font_color=GREEN)
    fig.add_vline(x=price, line=dict(color=RED, width=2, dash="dash"),
                  annotation_text=f"Market {fmt_money(price, ccy)}", annotation_position="bottom",
                  annotation_font_color=RED)
    style_fig(fig, "Valuation ranges per share vs market price", f"Value per share ({ccy})", "", 340)
    fig.update_layout(margin=dict(l=215, r=30, t=60, b=50))
    fig.update_yaxes(autorange="reversed", showgrid=False)
    fig.update_xaxes(showgrid=True, gridcolor="#EEF1F5")
    return fig


def render(a: Analysis) -> None:
    r, s, inp = a.result, a.stats, a.result.inputs
    ccy = inp.currency
    iv, price = r.value_per_share, inp.market_price
    up, mos = upside_pct(iv, price), margin_of_safety(iv, price)

    page_header(f"Executive Summary: {inp.company}",
                f"{inp.ticker} | {ccy} | Base-case DCF with {a.mc.n_valid:,} Monte Carlo simulations | "
                f"Data: {'illustrative sample' if 'ILLUSTRATIVE' in inp.data_source.upper() else (inp.data_source or 'user-provided')}")

    cols = st.columns(6)
    with cols[0]:
        kpi_card("Current Market Price", fmt_money(price, ccy), "User-provided")
    with cols[1]:
        kpi_card("Intrinsic Value Per Share", fmt_money(iv, ccy), "Base-case DCF", help_metric="Base Case Intrinsic Value")
    with cols[2]:
        kpi_card("Expected Upside/Downside", fmt_pct(up, 1, signed=True), "Base case vs market", tone_for(up))
    with cols[3]:
        kpi_card("Margin of Safety", fmt_pct(mos, 1, signed=True) if math.isfinite(mos) else "n/a",
                 "(Value - price) / value", tone_for(mos))
    with cols[4]:
        kpi_card("Probability of Undervaluation", fmt_pct(s["prob_above_price"], 0),
                 f"of {a.mc.n_valid:,} simulations")
    with cols[5]:
        kpi_card("Enterprise Value", fmt_millions(r.enterprise_value, ccy),
                 f"{fmt_pct(r.terminal_value_share_of_ev, 0)} from terminal value")

    st.write("")
    left, right = st.columns([1, 1.1])
    with left:
        st.markdown("### Valuation summary")
        mc_txt = (
            f"Across {a.mc.n_valid:,} simulations the median value is <b>{fmt_money(s['median'], ccy)}</b> "
            f"(5th-95th percentile: {fmt_money(s['p5'], ccy)} to {fmt_money(s['p95'], ccy)}). "
            f"Value exceeds the market price in <b>{fmt_pct(s['prob_above_price'], 0)}</b> of simulations."
        )
        callout(
            f"<b>{verdict(up)}.</b> The base-case DCF gives {fmt_money(iv, ccy)} per share against a market price of "
            f"{fmt_money(price, ccy)} ({fmt_pct(up, 1, signed=True)}). {mc_txt}"
        )
        st.write("")
        top = a.tornado.iloc[0]["Driver"]
        tvs = r.terminal_value_share_of_ev
        bullets = [
            f"**Main driver:** {top} moves value per share the most among the tested shocks.",
            f"**Terminal value reliance:** {fmt_pct(tvs, 0)} of enterprise value comes from cash flows after Year 5"
            + (" (high; long-run assumptions dominate)." if tvs > 0.75 else "."),
            f"**Uncertainty:** simulated coefficient of variation {s['cv']:.2f}; 90% interval width "
            f"{fmt_money(s['range_90'], ccy)}.",
            f"**Scenarios:** bear {fmt_money(a.scenarios.loc['Bear', 'Value per share'], ccy)}, "
            f"base {fmt_money(a.scenarios.loc['Base', 'Value per share'], ccy)}, "
            f"bull {fmt_money(a.scenarios.loc['Bull', 'Value per share'], ccy)}.",
        ]
        for b in bullets:
            st.markdown(f"- {b}")
        st.caption(DISCLAIMER)
    with right:
        st.plotly_chart(football_field(a), width="stretch")

    st.markdown("### Key metrics")
    st.caption("Hover over a KPI card above for its definition. Type shows whether a figure is an assumption, a deterministic calculation or a Monte Carlo result.")
    st.dataframe(summary_table_formatted(r, s), hide_index=True, width="stretch", height=35 * 19 + 3,
                 column_config={"Metric": st.column_config.TextColumn(width="medium"),
                                "Type": st.column_config.TextColumn(width="small"),
                                "Value": st.column_config.TextColumn(width="small"),
                                "Interpretation": st.column_config.TextColumn(width="large")})
    for w in r.warnings:
        st.warning(w)
