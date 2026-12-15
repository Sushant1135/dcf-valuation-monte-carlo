"""Page 3: Monte Carlo Analysis."""
from __future__ import annotations

import numpy as np
import pandas as pd
import plotly.graph_objects as go
import streamlit as st

from src.financial_metrics import fmt_money, fmt_pct
from src.pipeline import Analysis
from src.reporting import mc_stats_table

from .components import GREEN, GREY, NAVY, RED, TEAL, callout, gaussian_kde, kpi_card, page_header, style_fig


def histogram(a: Analysis) -> go.Figure:
    v, s = a.mc.values, a.stats
    ccy, price = a.result.inputs.currency, a.result.inputs.market_price
    lo, hi = np.percentile(v, [0.2, 99.8])
    shown = v[(v >= lo) & (v <= hi)]
    grid = np.linspace(lo, hi, 400)
    density = gaussian_kde(shown, grid)
    fig = go.Figure()
    fig.add_histogram(x=shown, histnorm="probability density", nbinsx=70, marker_color="#9DB4D1",
                      marker_line=dict(color="white", width=0.5), name="Simulated values",
                      hovertemplate="Value: %{x:,.1f}<br>Density: %{y:.4f}<extra></extra>")
    fig.add_scatter(x=grid, y=density, mode="lines", line=dict(color=NAVY, width=2.5), name="Density curve (KDE)",
                    hoverinfo="skip")
    # shaded 5th-95th band
    band = (grid >= s["p5"]) & (grid <= s["p95"])
    fig.add_scatter(x=np.r_[grid[band], grid[band][::-1]], y=np.r_[density[band], np.zeros(band.sum())],
                    fill="toself", fillcolor="rgba(31,58,95,0.10)", line=dict(width=0), hoverinfo="skip",
                    name="5th-95th percentile", showlegend=True)
    marks = [("P5", s["p5"], GREY, "dot", "bottom left"), ("P25", s["p25"], GREY, "dash", "bottom left"),
             ("Median", s["median"], GREEN, "solid", "top"), ("P75", s["p75"], GREY, "dash", "bottom right"),
             ("P95", s["p95"], GREY, "dot", "bottom right")]
    ymax = float(density.max())
    for i, (name, x, col, dash, _) in enumerate(marks):
        fig.add_vline(x=x, line=dict(color=col, width=2 if name == "Median" else 1.4, dash=dash))
        fig.add_annotation(x=x, y=ymax * (1.08 if i % 2 == 0 else 0.98), text=f"{name}<br>{fmt_money(x, ccy, 1)}",
                           showarrow=False, bgcolor="rgba(255,255,255,0.85)", font=dict(size=10, color=col if name != "Median" else GREEN))
    if lo <= price <= hi:
        fig.add_vline(x=price, line=dict(color=RED, width=2.2))
        fig.add_annotation(x=price, y=ymax * 0.6, text=f"Market price<br>{fmt_money(price, ccy)}", showarrow=False,
                           bgcolor="rgba(255,255,255,0.85)", font=dict(size=11, color=RED), xanchor="right" if price > s["median"] else "left")
    style_fig(fig, "Distribution of simulated intrinsic value per share", f"Intrinsic value per share ({ccy})",
              "Probability density", 440)
    fig.update_layout(bargap=0.02, margin=dict(t=70))
    return fig


def driver_chart(a: Analysis) -> go.Figure:
    d = a.drivers.sort_values("Rank correlation")
    fig = go.Figure(go.Bar(x=d["Rank correlation"], y=d["Driver"], orientation="h",
                           marker_color=[TEAL if x > 0 else RED for x in d["Rank correlation"]],
                           text=[f"{x:+.2f}" for x in d["Rank correlation"]], textposition="outside"))
    style_fig(fig, "Which sampled inputs explain the simulated value?", "Spearman rank correlation with value per share", "", 300)
    fig.update_xaxes(range=[-1.05, 1.05], showgrid=True, gridcolor="#EEF1F5", zeroline=True, zerolinecolor="#8A94A6")
    return fig


def assumptions_frame(a: Analysis) -> pd.DataFrame:
    cfg, inp = a.mc.config, a.result.inputs
    f = lambda spec, centre, unit="pp": (
        spec.kind, f"{centre:.2%}", f"{spec.scale * 100:.2f}{unit}",
        f"{spec.lower:.1%} to {spec.upper:.1%}" if np.isfinite(spec.lower) else "none")
    rows = [
        ("Growth shift", *f(cfg.growth, 0.0)),
        ("WACC", *f(cfg.wacc, inp.wacc)),
        ("Terminal growth", *f(cfg.terminal_growth, inp.terminal_growth)),
        ("FCF margin shift", *f(cfg.margin, 0.0)),
    ]
    return pd.DataFrame(rows, columns=["Parameter", "Dist.", "Centre", "Scale", "Bounds"])


def render(a: Analysis) -> None:
    s, inp, mc = a.stats, a.result.inputs, a.mc
    ccy, price = inp.currency, inp.market_price
    page_header("Monte Carlo Analysis",
                f"{mc.n_valid:,} simulations of intrinsic value per share (seed {mc.config.seed}); growth, WACC and terminal growth are sampled around the base case.")

    c = st.columns(5)
    with c[0]:
        kpi_card("Median Simulated Value", fmt_money(s["median"], ccy), f"Mean {fmt_money(s['mean'], ccy)}")
    with c[1]:
        kpi_card("5th Percentile", fmt_money(s["p5"], ccy), "Downside scenario")
    with c[2]:
        kpi_card("95th Percentile", fmt_money(s["p95"], ccy), "Upside scenario")
    with c[3]:
        kpi_card("Probability of Undervaluation", fmt_pct(s["prob_above_price"], 1), f"value > {fmt_money(price, ccy)}")
    with c[4]:
        kpi_card("Coefficient of Variation", f"{s['cv']:.2f}", f"Std. dev. {fmt_money(s['std'], ccy)}")

    st.plotly_chart(histogram(a), width="stretch")
    callout(
        f"<b>Reading the chart:</b> the shaded band is the 5th-95th percentile valuation range "
        f"({fmt_money(s['p5'], ccy)} to {fmt_money(s['p95'], ccy)}). In {fmt_pct(s['prob_above_price'], 1)} of simulations the modelled value "
        f"exceeds the market price. These are <b>simulated estimates under stated assumptions</b>, not guaranteed or predicted market returns."
    )

    left, right = st.columns([1, 1.1])
    with left:
        st.markdown("### Summary statistics")
        st.dataframe(mc_stats_table(s, ccy), hide_index=True, width="stretch", height=470)
    with right:
        st.plotly_chart(driver_chart(a), width="stretch")
        st.markdown("### Sampling assumptions")
        st.dataframe(assumptions_frame(a), hide_index=True, width="stretch")
        st.caption(f"Truncation and the constraint WACC - g >= {mc.config.min_spread:.1%} are enforced by re-drawing "
                   f"({mc.n_redrawn:,} draws replaced). Draws are independent. " + " ".join(mc.notes))
