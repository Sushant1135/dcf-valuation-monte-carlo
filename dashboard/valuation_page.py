"""Page 2: DCF Valuation Model."""
from __future__ import annotations

import plotly.graph_objects as go
import streamlit as st

from src.financial_metrics import fmt_millions, fmt_money, fmt_pct
from src.pipeline import Analysis
from src.reporting import assumptions_table, bridge_table, projections_table

from .components import GREEN, GREY, NAVY, RED, TEAL, callout, kpi_card, page_header, style_fig


def fcf_chart(a: Analysis) -> go.Figure:
    p, ccy = a.result.projections, a.result.inputs.currency
    x = [f"Year {y}" for y in p["Year"]]
    fig = go.Figure()
    fig.add_bar(x=x, y=p["FCF"], name="Projected FCF", marker_color=NAVY,
                hovertemplate="%{x}<br>FCF: %{y:,.0f}m<extra></extra>")
    fig.add_bar(x=x, y=p["PV of FCF"], name="Present value of FCF", marker_color=TEAL,
                hovertemplate="%{x}<br>PV: %{y:,.0f}m<extra></extra>")
    fig.update_layout(barmode="group")
    return style_fig(fig, "Projected vs discounted free cash flow", "Forecast year", f"{ccy}, millions")


def bridge_chart(a: Analysis) -> go.Figure:
    r, ccy = a.result, a.result.inputs.currency
    net_label = "Less: net debt" if r.net_debt >= 0 else "Add: net cash"
    fig = go.Figure(go.Waterfall(
        x=["PV of FCF (Y1-5)", "PV of terminal value", "Enterprise value", net_label, "Equity value"],
        measure=["relative", "relative", "total", "relative", "total"],
        y=[r.pv_fcf, r.pv_terminal_value, 0, -r.net_debt, 0],
        connector=dict(line=dict(color=GREY, width=1)),
        increasing=dict(marker=dict(color=TEAL)), decreasing=dict(marker=dict(color=RED)),
        totals=dict(marker=dict(color=NAVY)),
        texttemplate="%{y:,.0f}", textposition="outside",
        hovertemplate="%{x}<br>%{y:,.0f}m<extra></extra>",
    ))
    return style_fig(fig, "Enterprise value to equity value bridge", "", f"{ccy}, millions", 380)


def render(a: Analysis) -> None:
    r, inp = a.result, a.result.inputs
    ccy = inp.currency
    page_header("DCF Valuation Model", "Five-year free cash flow projection, discounting, Gordon Growth terminal value and the bridge to value per share.")

    st.markdown("### 1. Assumptions")
    st.caption("Historical inputs are reported facts; forecast assumptions are judgements and can be changed in the sidebar.")
    at = assumptions_table(r)
    c1, c2 = st.columns(2)
    half = (len(at) + 1) // 2
    c1.dataframe(at.iloc[:half], hide_index=True, width="stretch", height=35 * (half + 1) + 3)
    c2.dataframe(at.iloc[half:], hide_index=True, width="stretch", height=35 * (half + 1) + 3)

    st.markdown("### 2. Five-year FCF projection and discounting")
    st.caption("Revenue_t = Revenue_(t-1) x (1 + growth_t);  FCF_t = Revenue_t x FCF margin_t;  Discount factor = 1 / (1 + WACC)^t;  PV = FCF x discount factor.")
    st.dataframe(projections_table(r), hide_index=True, width="stretch")
    st.plotly_chart(fcf_chart(a), width="stretch")

    st.markdown("### 3. Terminal value (Gordon Growth Model)")
    t1, t2, t3, t4 = st.columns(4)
    with t1:
        kpi_card("Terminal FCF (Year 6)", fmt_millions(r.terminal_fcf, ccy), "FCF_5 x (1 + g)", help_metric="PV of Terminal Value")
    with t2:
        kpi_card("Terminal Value (Year 5)", fmt_millions(r.terminal_value, ccy), f"{r.implied_terminal_fcf_multiple:.1f}x Year-5 FCF",
                 help_metric="PV of Terminal Value")
    with t3:
        kpi_card("PV of Terminal Value", fmt_millions(r.pv_terminal_value, ccy), "TV / (1 + WACC)^5")
    with t4:
        kpi_card("Terminal Value Contribution", fmt_pct(r.terminal_value_share_of_ev, 1), "PV(TV) / enterprise value")
    st.latex(
        rf"TV = \frac{{FCF_5 \times (1+g)}}{{WACC - g}} = \frac{{{r.projections['FCF'].iloc[-1]:,.1f} \times (1 + {inp.terminal_growth:.4f})}}"
        rf"{{{inp.wacc:.4f} - {inp.terminal_growth:.4f}}} = {r.terminal_value:,.1f}"
    )
    st.caption(f"WACC exceeds terminal growth by {(inp.wacc - inp.terminal_growth) * 100:.2f} percentage points (validated).")

    st.markdown("### 4. Enterprise value, equity value and value per share")
    left, right = st.columns([1, 1.2])
    with left:
        st.dataframe(bridge_table(r), hide_index=True, width="stretch")
        callout(
            f"Intrinsic value per share = equity value {fmt_millions(r.equity_value, ccy)} / {inp.shares_outstanding:,.1f}m shares = "
            f"<b>{fmt_money(r.value_per_share, ccy)}</b>."
            + (" The company holds net cash, which is added to enterprise value." if r.net_debt < 0 else "")
        )
    with right:
        st.plotly_chart(bridge_chart(a), width="stretch")
    for w in r.warnings:
        st.warning(w)
