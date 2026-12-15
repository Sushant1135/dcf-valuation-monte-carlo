"""Page 4: Sensitivity Analysis."""
from __future__ import annotations

import numpy as np
import pandas as pd
import plotly.graph_objects as go
import streamlit as st

from src.financial_metrics import fmt_money, fmt_pct
from src.pipeline import Analysis

from .components import GREEN, GREY, NAVY, RED, TEAL, callout, page_header, style_fig


def heatmap(df: pd.DataFrame, title: str, xtitle: str, ytitle: str, ccy: str, price: float,
            base_x: float, base_y_label: float, row_decimals: int = 1) -> go.Figure:
    z = df.to_numpy(dtype=float)
    z_plot = np.where(np.isfinite(z), z, np.nan)
    xs = [f"{c:.1%}" for c in df.columns]
    ys = [f"{i:.{row_decimals}%}" for i in df.index]
    text = [["" if not np.isfinite(v) else f"{v:,.1f}" for v in row] for row in z]
    # diverging colour scale centred on the market price: red below, blue/green above
    zmin, zmax = np.nanmin(z_plot), np.nanmax(z_plot)
    span = max(abs(zmax - price), abs(price - zmin), 1e-9)
    fig = go.Figure(go.Heatmap(
        z=z_plot, x=xs, y=ys, text=text, texttemplate="%{text}", textfont=dict(size=12),
        zmin=price - span, zmax=price + span, zmid=price,
        colorscale=[[0, "#C0392B"], [0.5, "#F7F7F7"], [1, "#2A7F8E"]],
        colorbar=dict(title=dict(text=f"Value / share ({ccy})", side="right")),
        hovertemplate=f"{xtitle}: %{{x}}<br>{ytitle}: %{{y}}<br>Value per share: %{{z:,.2f}}<extra></extra>",
        xgap=2, ygap=2,
    ))
    # outline the base case cell
    xi = int(np.argmin(np.abs(df.columns.to_numpy(float) - base_x)))
    yi = int(np.argmin(np.abs(df.index.to_numpy(float) - base_y_label)))
    fig.add_shape(type="rect", x0=xi - 0.5, x1=xi + 0.5, y0=yi - 0.5, y1=yi + 0.5, line=dict(color=NAVY, width=3))
    style_fig(fig, title, xtitle, ytitle, 400)
    fig.update_xaxes(type="category", showgrid=False)
    fig.update_yaxes(type="category", autorange="reversed", showgrid=False)
    return fig


def tornado_chart(a: Analysis) -> go.Figure:
    t = a.tornado.iloc[::-1]
    base, ccy = float(t["Base"].iloc[0]), a.result.inputs.currency
    fig = go.Figure()
    fig.add_bar(y=t["Driver"], x=t["Downside case"] - base, base=base, orientation="h", name="Adverse move",
                marker_color=RED, hovertemplate="%{y}<br>Adverse: " + "%{customdata:,.2f}<extra></extra>", customdata=t["Downside case"])
    fig.add_bar(y=t["Driver"], x=t["Upside case"] - base, base=base, orientation="h", name="Favourable move",
                marker_color=TEAL, hovertemplate="%{y}<br>Favourable: " + "%{customdata:,.2f}<extra></extra>", customdata=t["Upside case"])
    fig.add_vline(x=base, line=dict(color=NAVY, width=1.5), annotation_text=f"Base {fmt_money(base, ccy)}", annotation_position="top")
    fig.update_layout(barmode="overlay")
    style_fig(fig, "What moves the valuation most? (one input at a time)", f"Value per share ({ccy})", "", 330)
    fig.update_layout(margin=dict(l=190))
    return fig


def scenario_chart(a: Analysis) -> go.Figure:
    sc, ccy, price = a.scenarios, a.result.inputs.currency, a.result.inputs.market_price
    fig = go.Figure(go.Bar(x=sc.index, y=sc["Value per share"], marker_color=[RED, NAVY, TEAL],
                           text=[fmt_money(v, ccy) for v in sc["Value per share"]], textposition="outside"))
    fig.add_hline(y=price, line=dict(color=RED, dash="dash"), annotation_text=f"Market {fmt_money(price, ccy)}",
                  annotation_position="top left")
    style_fig(fig, "Bear / base / bull value per share", "Scenario", f"Value per share ({ccy})", 380)
    fig.update_yaxes(rangemode="tozero")
    return fig


def render(a: Analysis) -> None:
    inp, r = a.result.inputs, a.result
    ccy, price = inp.currency, inp.market_price
    page_header("Sensitivity Analysis",
                "How value per share changes with the main assumptions. Colour is centred on the market price: teal cells are above it, red below. The outlined cell is the base case.")

    tab1, tab2, tab3, tab4 = st.tabs(["WACC vs terminal growth", "Revenue growth vs WACC", "FCF margin vs WACC", "Scenarios and drivers"])
    with tab1:
        st.plotly_chart(heatmap(a.wacc_g, "Value per share: WACC vs terminal growth", "WACC", "Terminal growth", ccy, price,
                                inp.wacc, inp.terminal_growth), width="stretch")
        st.caption("Blank cells are excluded because WACC would be less than 0.5 percentage points above terminal growth (Gordon Growth undefined or unstable).")
    with tab2:
        st.plotly_chart(heatmap(a.growth_wacc, "Value per share: revenue growth vs WACC", "WACC", "Avg. revenue growth (Y1-5)", ccy, price,
                                inp.wacc, float(np.mean(inp.growth_rates))), width="stretch")
        st.caption("Rows shift all five yearly growth rates by the same number of points (-4 to +4pp); labels show the resulting average growth.")
    with tab3:
        st.plotly_chart(heatmap(a.margin_wacc, "Value per share: FCF margin vs WACC", "WACC", "Avg. FCF margin (Y1-5)", ccy, price,
                                inp.wacc, float(np.mean(inp.fcf_margins))), width="stretch")
        st.caption("Rows shift all five yearly FCF margins by the same number of points (-4 to +4pp). Combinations with a non-positive margin are excluded.")
    with tab4:
        c1, c2 = st.columns([1, 1])
        with c1:
            st.plotly_chart(scenario_chart(a), width="stretch")
        with c2:
            st.plotly_chart(tornado_chart(a), width="stretch")
        sc = a.scenarios.copy()
        show = pd.DataFrame({
            "Avg. revenue growth": sc["Avg. revenue growth"].map(lambda x: fmt_pct(x)),
            "Avg. FCF margin": sc["Avg. FCF margin"].map(lambda x: fmt_pct(x)),
            "WACC": sc["WACC"].map(lambda x: fmt_pct(x)),
            "Terminal growth": sc["Terminal growth"].map(lambda x: fmt_pct(x)),
            "Value per share": sc["Value per share"].map(lambda x: fmt_money(x, ccy)),
            "vs. market price": sc["vs. market price"].map(lambda x: fmt_pct(x, 1, signed=True)),
        }, index=sc.index).reset_index()
        st.dataframe(show, hide_index=True, width="stretch")
        top = a.tornado.iloc[0]
        callout(f"<b>Main driver:</b> {top['Driver']} produces the largest swing ({fmt_money(top['Swing'], ccy)} per share) "
                "for the shock sizes tested. Bear = growth -3pp, margin -2pp, WACC +1pp, terminal growth -0.5pp; bull is the mirror image.")
