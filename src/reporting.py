"""Report generation: structured report sections, Markdown / CSV / PDF export.

``build_report`` produces a list of :class:`Section` objects that both the Streamlit
"Financial Reporting" page and the PDF exporter render, so the on-screen and exported
reports can never disagree.
"""
from __future__ import annotations

import io
import math
import zipfile
from dataclasses import dataclass, field
from typing import Mapping, Optional
from xml.sax.saxutils import escape

import numpy as np
import pandas as pd

from .dcf_model import DCFResult, enterprise_to_equity_bridge
from .financial_metrics import (
    METRIC_DEFINITIONS,
    TERMINAL_SHARE_WARNING,
    fmt_millions,
    fmt_money,
    fmt_pct,
    format_summary_value,
    margin_of_safety,
    upside_pct,
    valuation_summary,
    verdict,
)
from .monte_carlo import MonteCarloResult

DISCLAIMER = (
    "This report is produced by an educational valuation model. Simulated probabilities describe the "
    "frequency of outcomes under the stated assumptions; they are not forecasts of market prices or "
    "returns and not investment advice."
)


@dataclass
class Section:
    title: str
    paragraphs: list[str] = field(default_factory=list)
    bullets: list[str] = field(default_factory=list)
    tables: list[tuple[str, pd.DataFrame]] = field(default_factory=list)  # (caption, formatted table)
    figures: list[str] = field(default_factory=list)  # keys into the figures dict


# ----------------------------------------------------------------------- helpers ------
def _fmt_table_money(df: pd.DataFrame, code: str, pct_cols=(), money_cols=(), mill_cols=()) -> pd.DataFrame:
    out = df.copy()
    for c in pct_cols:
        out[c] = out[c].map(lambda x: fmt_pct(x, 1))
    for c in money_cols:
        out[c] = out[c].map(lambda x: fmt_money(x, code))
    for c in mill_cols:
        out[c] = out[c].map(lambda x: fmt_millions(x, code))
    return out


def assumptions_table(result: DCFResult) -> pd.DataFrame:
    """Inputs split into *historical* facts and *forecast* assumptions."""
    inp = result.inputs
    ccy = inp.currency
    rows = [("Base-year revenue (t0)", fmt_millions(inp.base_revenue, ccy), "Historical input")]
    if inp.historical_fcf is not None:
        rows.append(("Base-year free cash flow (t0)", fmt_millions(inp.historical_fcf, ccy), "Historical input"))
        rows.append(("Base-year FCF margin", fmt_pct(inp.historical_fcf / inp.base_revenue), "Historical (calculated)"))
    if len(inp.historical_revenue) >= 2:
        yrs = len(inp.historical_revenue) - 1
        cagr = (inp.historical_revenue[-1] / inp.historical_revenue[0]) ** (1 / yrs) - 1
        rows.append((f"Historical revenue CAGR ({yrs}y)", fmt_pct(cagr), "Historical (calculated)"))
    rows += [
        ("Net debt" if inp.net_debt >= 0 else "Net cash", fmt_millions(abs(inp.net_debt), ccy), "Historical input"),
        ("Shares outstanding", f"{inp.shares_outstanding:,.1f}m", "Historical input"),
        ("Current market price", fmt_money(inp.market_price, ccy), "Market input"),
    ]
    for i, (g, m) in enumerate(zip(inp.growth_rates, inp.fcf_margins), start=1):
        rows.append((f"Year {i} revenue growth", fmt_pct(g), "Forecast assumption"))
    for i, m in enumerate(inp.fcf_margins, start=1):
        rows.append((f"Year {i} FCF margin", fmt_pct(m), "Forecast assumption"))
    rows += [
        ("WACC", fmt_pct(inp.wacc, 2), "Forecast assumption"),
        ("Terminal growth rate", fmt_pct(inp.terminal_growth, 2), "Forecast assumption"),
    ]
    return pd.DataFrame(rows, columns=["Item", "Value", "Category"])


def projections_table(result: DCFResult) -> pd.DataFrame:
    p = result.projections
    ccy = result.inputs.currency
    out = pd.DataFrame(
        {
            "Year": [f"Year {y}" for y in p["Year"]],
            "Revenue growth": p["Revenue Growth"].map(lambda x: fmt_pct(x)),
            "Revenue": p["Revenue"].map(lambda x: fmt_millions(x, ccy)),
            "FCF margin": p["FCF Margin"].map(lambda x: fmt_pct(x)),
            "FCF": p["FCF"].map(lambda x: fmt_millions(x, ccy)),
            "Discount factor": p["Discount Factor"].map(lambda x: f"{x:.4f}"),
            "PV of FCF": p["PV of FCF"].map(lambda x: fmt_millions(x, ccy)),
        }
    )
    return out


def bridge_table(result: DCFResult) -> pd.DataFrame:
    ccy = result.inputs.currency
    b = enterprise_to_equity_bridge(result)
    b["Amount"] = b["Amount"].map(lambda x: fmt_millions(x, ccy))
    extra = pd.DataFrame(
        [
            ("Shares outstanding", f"{result.inputs.shares_outstanding:,.1f}m"),
            ("Intrinsic value per share", fmt_money(result.value_per_share, ccy)),
        ],
        columns=["Item", "Amount"],
    )
    return pd.concat([b, extra], ignore_index=True)


def summary_table_formatted(result: DCFResult, stats: Mapping[str, float]) -> pd.DataFrame:
    s = valuation_summary(result, stats)
    ccy = result.inputs.currency
    s["Value"] = [format_summary_value(m, v, u, ccy) for m, v, u in zip(s["Metric"], s["Value"], s["Unit"])]
    return s[["Metric", "Type", "Value", "Interpretation"]]


def mc_stats_table(stats: Mapping[str, float], ccy: str) -> pd.DataFrame:
    rows = [
        ("Mean", fmt_money(stats["mean"], ccy)),
        ("Median", fmt_money(stats["median"], ccy)),
        ("Standard deviation", fmt_money(stats["std"], ccy)),
        ("Coefficient of variation", "n/a" if not math.isfinite(stats["cv"]) else f"{stats['cv']:.2f}"),
        ("5th percentile", fmt_money(stats["p5"], ccy)),
        ("25th percentile", fmt_money(stats["p25"], ccy)),
        ("75th percentile", fmt_money(stats["p75"], ccy)),
        ("95th percentile", fmt_money(stats["p95"], ccy)),
        ("Valuation range (P5-P95)", fmt_money(stats["range_90"], ccy)),
        ("P(value > market price)", fmt_pct(stats["prob_above_price"])),
        ("Expected upside (mean value)", fmt_pct(stats["expected_upside_mean"], 1, signed=True)),
        ("Expected upside (median value)", fmt_pct(stats["expected_upside_median"], 1, signed=True)),
    ]
    return pd.DataFrame(rows, columns=["Statistic", "Value"])


def scenario_table_formatted(sc: pd.DataFrame, ccy: str) -> pd.DataFrame:
    out = sc.copy()
    for c in ["Avg. revenue growth", "Avg. FCF margin", "WACC", "Terminal growth"]:
        out[c] = out[c].map(lambda x: fmt_pct(x, 1))
    out["Enterprise value"] = out["Enterprise value"].map(lambda x: fmt_millions(x, ccy))
    out["Value per share"] = out["Value per share"].map(lambda x: fmt_money(x, ccy))
    out["vs. market price"] = out["vs. market price"].map(lambda x: fmt_pct(x, 1, signed=True))
    return out.reset_index()


def tornado_table_formatted(t: pd.DataFrame, ccy: str) -> pd.DataFrame:
    out = t.copy()
    for c in ["Downside case", "Upside case", "Swing", "Base"]:
        out[c] = out[c].map(lambda x: fmt_money(x, ccy))
    return out


def heatmap_table_formatted(df: pd.DataFrame, ccy: str, row_pct_decimals=1, col_pct_decimals=1) -> pd.DataFrame:
    out = df.copy()
    out = out.map(lambda x: "-" if not math.isfinite(x) else fmt_money(x, ccy, 2))
    out.columns = [f"{c:.{col_pct_decimals}%}" for c in df.columns]
    out.index = [f"{i:.{row_pct_decimals}%}" for i in df.index]
    out.index.name, out.columns.name = df.index.name, df.columns.name
    return out.reset_index()


# ------------------------------------------------------------------ report content ------
def risk_factors(result: DCFResult, stats: Mapping[str, float]) -> list[str]:
    inp = result.inputs
    items = []
    tvs = result.terminal_value_share_of_ev
    if math.isfinite(tvs) and tvs > TERMINAL_SHARE_WARNING:
        items.append(
            f"Terminal value dependence: {tvs:.0%} of enterprise value comes from cash flows beyond Year 5, "
            "so small changes in WACC or terminal growth move the valuation materially."
        )
    else:
        items.append(
            f"Terminal value represents {tvs:.0%} of enterprise value; the long-run assumptions still matter "
            "but the explicit forecast carries a meaningful share."
        )
    if math.isfinite(stats["cv"]) and stats["cv"] > 0.6:
        items.append(f"High valuation uncertainty: the simulated coefficient of variation is {stats['cv']:.2f}.")
    leverage = inp.net_debt / result.enterprise_value if result.enterprise_value > 0 else float("nan")
    if math.isfinite(leverage) and leverage > 0.4:
        items.append(
            f"Financial leverage: net debt is {leverage:.0%} of modelled enterprise value, magnifying the effect of "
            "operating assumptions on equity value."
        )
    if inp.growth_rates[0] > 0.15:
        items.append("Forecast risk: Year-1 growth above 15% may not be sustainable; growth assumptions are the least certain input.")
    items += [
        "Discount-rate risk: WACC is estimated, not observed; a 1 percentage-point error materially changes value (see sensitivity tables).",
        "Cash-flow forecast risk: FCF margins may not be achieved if costs, pricing, competition or capital intensity change.",
        "Market-price risk: the market price used for comparison is a single observation and moves daily.",
    ]
    return items


LIMITATIONS = [
    "Five-year explicit forecast with a Gordon Growth terminal value; companies not yet at steady state after Year 5 are poorly captured.",
    "Cash flows are discounted at year-end (no mid-year convention), which slightly understates value.",
    "Net debt and share count are treated as fixed; dilution, buybacks and changes in capital structure are not modelled (WACC is an input, not derived from a capital-structure model).",
    "Monte Carlo draws for growth, WACC, terminal growth and (optionally) margin are independent; real-world inputs are correlated (for example, WACC and growth often move together).",
    "Distribution parameters are documented assumptions, not estimates fitted to data.",
    "Sample companies are fictional and illustrative; results using them do not describe any real company.",
    "Output is not investment advice and does not predict market prices or returns.",
]


def build_report(
    result: DCFResult,
    mc: MonteCarloResult,
    stats: Mapping[str, float],
    scenarios: pd.DataFrame,
    tornado_df: pd.DataFrame,
    wacc_g: pd.DataFrame,
    growth_wacc: pd.DataFrame,
    margin_wacc: pd.DataFrame,
) -> list[Section]:
    inp = result.inputs
    ccy = inp.currency
    iv, price = result.value_per_share, inp.market_price
    up, mos = upside_pct(iv, price), margin_of_safety(iv, price)
    cfg = mc.config

    s1 = Section("1. Executive Summary")
    s1.paragraphs = [
        f"{inp.company} ({inp.ticker}): the base-case DCF gives an intrinsic value of {fmt_money(iv, ccy)} per share "
        f"against a market price of {fmt_money(price, ccy)}, a gap of {fmt_pct(up, 1, signed=True)}. "
        f"Verdict: {verdict(up).lower()}.",
        f"Across {mc.n_valid:,} simulations the median value is {fmt_money(stats['median'], ccy)} and the 5th-95th "
        f"percentile range is {fmt_money(stats['p5'], ccy)} to {fmt_money(stats['p95'], ccy)}. Intrinsic value exceeds the "
        f"market price in {fmt_pct(stats['prob_above_price'], 0)} of simulations (a model frequency under the stated "
        "assumptions, not a probability of price appreciation).",
        f"Enterprise value is {fmt_millions(result.enterprise_value, ccy)}, of which {fmt_pct(result.terminal_value_share_of_ev, 0)} "
        "comes from the terminal value."
        + ("" if not math.isfinite(mos) else f" Margin of safety is {fmt_pct(mos, 1, signed=True)}."),
        DISCLAIMER,
    ]

    s2 = Section("2. Key Financial Metrics")
    s2.paragraphs = ["Each metric is labelled as an assumption (user input), a calculated result (deterministic DCF) or a simulated result (Monte Carlo)."]
    s2.tables = [("Valuation summary", summary_table_formatted(result, stats))]

    s3 = Section("3. Model Assumptions")
    s3.paragraphs = [
        "Historical inputs are observed or reported figures; forecast assumptions are judgements that drive the valuation. "
        f"Data source: {inp.data_source or 'user-provided'}."
    ]
    s3.tables = [("Inputs by category", assumptions_table(result))]

    s4 = Section("4. DCF Valuation Results")
    s4.paragraphs = [
        "PV(FCF_t) = FCF_t / (1 + WACC)^t.  Terminal value TV = FCF_5 x (1 + g) / (WACC - g), discounted with the Year-5 factor.  "
        "Enterprise value = PV(FCF) + PV(TV); Equity value = EV - net debt; value per share = equity value / shares outstanding.",
        f"Terminal value is {fmt_millions(result.terminal_value, ccy)} at the end of Year 5 "
        f"({result.implied_terminal_fcf_multiple:.1f}x Year-5 FCF), worth {fmt_millions(result.pv_terminal_value, ccy)} today.",
    ]
    s4.tables = [("Five-year projection", projections_table(result)), ("Enterprise value to value per share", bridge_table(result))]
    s4.figures = ["dcf_bridge"]

    s5 = Section("5. Monte Carlo Findings")
    s5.paragraphs = [
        f"{mc.n_valid:,} of {mc.n_requested:,} simulations were valid (seed = {cfg.seed}). Inputs were sampled around the base case: "
        f"growth shift {cfg.growth.kind}(0, {cfg.growth.scale:.1%}), WACC {cfg.wacc.kind}({inp.wacc:.1%}, {cfg.wacc.scale:.1%}), "
        f"terminal growth {cfg.terminal_growth.kind}({inp.terminal_growth:.1%}, {cfg.terminal_growth.scale:.1%}), FCF margin shift "
        f"{cfg.margin.kind}(0, {cfg.margin.scale:.1%}), truncated to economically reasonable bounds with WACC - g >= {cfg.min_spread:.1%} enforced in every draw.",
        "These are simulated estimates under stated assumptions, not guaranteed or predicted market outcomes.",
    ] + list(mc.notes)
    s5.tables = [("Simulated value per share", mc_stats_table(stats, ccy))]
    s5.figures = ["histogram"]

    s6 = Section("6. Sensitivity Analysis")
    top = tornado_df.iloc[0]["Driver"]
    s6.paragraphs = [
        f"Largest single driver for the tested shock sizes: {top}.",
        "Blank ('-') cells are invalid combinations (WACC less than 0.5pp above terminal growth, or a non-positive FCF margin).",
    ]
    s6.tables = [
        ("Bear / base / bull scenarios", scenario_table_formatted(scenarios, ccy)),
        ("One-at-a-time driver ranking (value per share)", tornado_table_formatted(tornado_df, ccy)),
        ("WACC vs terminal growth (value per share)", heatmap_table_formatted(wacc_g, ccy, 1, 1)),
        ("Revenue growth vs WACC (value per share)", heatmap_table_formatted(growth_wacc, ccy)),
        ("FCF margin vs WACC (value per share)", heatmap_table_formatted(margin_wacc, ccy)),
    ]
    s6.figures = ["heatmap"]

    s7 = Section("7. Risk Factors", bullets=risk_factors(result, stats))
    s8 = Section("8. Important Model Limitations", bullets=LIMITATIONS)
    return [s1, s2, s3, s4, s5, s6, s7, s8]


# ------------------------------------------------------------------------ exports ------
def report_to_markdown(title: str, sections: list[Section]) -> str:
    lines = [f"# {title}", ""]
    for s in sections:
        lines += [f"## {s.title}", ""]
        lines += [p + "\n" for p in s.paragraphs]
        lines += [f"- {b}" for b in s.bullets] + ([""] if s.bullets else [])
        for cap, df in s.tables:
            lines += [f"**{cap}**", "", _df_to_md(df), ""]
    return "\n".join(lines)


def _df_to_md(df: pd.DataFrame) -> str:
    cols = [str(c) for c in df.columns]
    out = ["| " + " | ".join(cols) + " |", "|" + "|".join("---" for _ in cols) + "|"]
    for _, r in df.iterrows():
        out.append("| " + " | ".join(str(v) for v in r.tolist()) + " |")
    return "\n".join(out)


def df_to_csv_bytes(df: pd.DataFrame, index: bool = False) -> bytes:
    return df.to_csv(index=index).encode("utf-8")


def export_tables_zip(tables: Mapping[str, pd.DataFrame]) -> bytes:
    """Zip of CSV files (one per table)."""
    buf = io.BytesIO()
    with zipfile.ZipFile(buf, "w", zipfile.ZIP_DEFLATED) as z:
        for name, df in tables.items():
            z.writestr(f"{name}.csv", df.to_csv(index=not isinstance(df.index, pd.RangeIndex)))
    return buf.getvalue()


def collect_export_tables(
    result: DCFResult, mc: MonteCarloResult, stats: Mapping[str, float], scenarios: pd.DataFrame,
    tornado_df: pd.DataFrame, wacc_g: pd.DataFrame, growth_wacc: pd.DataFrame, margin_wacc: pd.DataFrame,
) -> dict[str, pd.DataFrame]:
    """Raw (numeric) tables for CSV export."""
    return {
        "valuation_summary": valuation_summary(result, stats),
        "dcf_projection": result.projections,
        "mc_statistics": pd.DataFrame([stats]).T.rename(columns={0: "value"}).rename_axis("statistic"),
        "mc_simulations": mc.draws,
        "scenarios": scenarios,
        "driver_ranking": tornado_df,
        "sensitivity_wacc_vs_terminal_growth": wacc_g,
        "sensitivity_growth_vs_wacc": growth_wacc,
        "sensitivity_margin_vs_wacc": margin_wacc,
    }


# --------------------------------------------------------------------------- figures ------
def make_figures(
    result: DCFResult, mc: MonteCarloResult, stats: Mapping[str, float], wacc_g: pd.DataFrame
) -> dict[str, bytes]:
    """Static matplotlib / seaborn PNGs used in the PDF report."""
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    import seaborn as sns

    ccy = result.inputs.currency
    price = result.inputs.market_price
    navy, grey, accent = "#1F3A5F", "#8A94A6", "#C0392B"
    figs: dict[str, bytes] = {}

    def to_png(fig) -> bytes:
        b = io.BytesIO()
        fig.savefig(b, format="png", dpi=160, bbox_inches="tight")
        plt.close(fig)
        return b.getvalue()

    # histogram
    fig, ax = plt.subplots(figsize=(7.2, 3.4))
    v = mc.values
    lo, hi = np.percentile(v, [0.5, 99.5])
    ax.hist(v[(v >= lo) & (v <= hi)], bins=60, color=navy, alpha=0.85)
    for label, x, col, ls in [
        ("P5", stats["p5"], grey, "--"), ("Median", stats["median"], "#2E7D32", "-"),
        ("P95", stats["p95"], grey, "--"), ("Market price", price, accent, "-"),
    ]:
        ax.axvline(x, color=col, ls=ls, lw=1.6, label=f"{label}: {fmt_money(x, ccy, 2)}")
    ax.set_xlabel(f"Intrinsic value per share ({ccy})")
    ax.set_ylabel("Number of simulations")
    ax.set_title("Monte Carlo distribution of intrinsic value per share")
    ax.legend(frameon=False, fontsize=8)
    sns.despine(ax=ax)
    figs["histogram"] = to_png(fig)

    # heatmap
    fig, ax = plt.subplots(figsize=(6.4, 3.6))
    hm = wacc_g.copy()
    sns.heatmap(hm, annot=True, fmt=".0f", cmap="YlGnBu", cbar_kws={"label": f"Value per share ({ccy})"}, ax=ax,
                linewidths=0.5, linecolor="white")
    ax.set_xticklabels([f"{c:.1%}" for c in hm.columns])
    ax.set_yticklabels([f"{i:.1%}" for i in hm.index], rotation=0)
    ax.set_title("Value per share: WACC vs terminal growth")
    figs["heatmap"] = to_png(fig)

    # bridge
    b = enterprise_to_equity_bridge(result)
    fig, ax = plt.subplots(figsize=(7.2, 3.2))
    colors = [navy, navy, "#2E7D32", accent if result.net_debt >= 0 else "#2E7D32", "#2E7D32"]
    ax.bar(range(len(b)), b["Amount"], color=colors)
    ax.set_xticks(range(len(b)))
    ax.set_xticklabels([i.replace(" (", "\n(") for i in b["Item"]], fontsize=7)
    ax.set_ylabel(f"{ccy}, millions")
    ax.set_title("Enterprise value to equity value")
    ax.axhline(0, color="black", lw=0.6)
    sns.despine(ax=ax)
    figs["dcf_bridge"] = to_png(fig)
    return figs


def _sanitize(text: str) -> str:
    """Make text safe for ReportLab's built-in Latin-1 fonts."""
    return str(text).replace("₹", "Rs ").replace("‑", "-").replace("–", "-").replace("—", "-")


def build_pdf(title: str, sections: list[Section], figures: Optional[Mapping[str, bytes]] = None) -> bytes:
    """Render the report to a PDF (bytes) using ReportLab."""
    from reportlab.lib import colors
    from reportlab.lib.pagesizes import A4
    from reportlab.lib.styles import ParagraphStyle, getSampleStyleSheet
    from reportlab.lib.units import mm
    from reportlab.platypus import Image, KeepTogether, Paragraph, SimpleDocTemplate, Spacer, Table, TableStyle

    figures = figures or {}
    ss = getSampleStyleSheet()
    navy = colors.HexColor("#1F3A5F")
    h1 = ParagraphStyle("h1", parent=ss["Title"], textColor=navy, fontSize=20, alignment=0, spaceAfter=6)
    h2 = ParagraphStyle("h2", parent=ss["Heading2"], textColor=navy, fontSize=13, spaceBefore=12, spaceAfter=4)
    cap = ParagraphStyle("cap", parent=ss["Normal"], fontName="Helvetica-Bold", fontSize=9, spaceBefore=6, spaceAfter=3)
    body = ParagraphStyle("body", parent=ss["BodyText"], fontSize=9, leading=12.5, spaceAfter=4)
    cell = ParagraphStyle("cell", parent=body, fontSize=7.5, leading=9.5, spaceAfter=0)
    cellb = ParagraphStyle("cellb", parent=cell, fontName="Helvetica-Bold", textColor=colors.white)

    buf = io.BytesIO()
    doc = SimpleDocTemplate(buf, pagesize=A4, leftMargin=16 * mm, rightMargin=16 * mm, topMargin=15 * mm,
                            bottomMargin=15 * mm, title=_sanitize(title), author="DCF Valuation + Monte Carlo")
    width = A4[0] - 32 * mm
    story = [Paragraph(escape(_sanitize(title)), h1)]

    def table_flowable(df: pd.DataFrame):
        data = [[Paragraph(escape(_sanitize(c)), cellb) for c in df.columns]]
        for _, r in df.iterrows():
            data.append([Paragraph(escape(_sanitize(v)), cell) for v in r.tolist()])
        ncol = len(df.columns)
        widths = None
        if ncol == 4 and list(df.columns)[-1] == "Interpretation":
            widths = [width * f for f in (0.24, 0.12, 0.14, 0.50)]
        t = Table(data, colWidths=widths, repeatRows=1)
        t.setStyle(TableStyle([
            ("BACKGROUND", (0, 0), (-1, 0), navy),
            ("ROWBACKGROUNDS", (0, 1), (-1, -1), [colors.white, colors.HexColor("#F3F5F8")]),
            ("GRID", (0, 0), (-1, -1), 0.25, colors.HexColor("#C9CFD8")),
            ("VALIGN", (0, 0), (-1, -1), "TOP"),
            ("TOPPADDING", (0, 0), (-1, -1), 2), ("BOTTOMPADDING", (0, 0), (-1, -1), 2),
        ]))
        return t

    for s in sections:
        story.append(Paragraph(escape(_sanitize(s.title)), h2))
        for p in s.paragraphs:
            story.append(Paragraph(escape(_sanitize(p)), body))
        for b in s.bullets:
            story.append(Paragraph("&bull; " + escape(_sanitize(b)), body))
        for key in s.figures:
            if key in figures:
                img = Image(io.BytesIO(figures[key]))
                scale = min(width / img.imageWidth, 70 * mm / img.imageHeight)
                img.drawWidth, img.drawHeight = img.imageWidth * scale, img.imageHeight * scale
                story += [Spacer(1, 3), img]
        for caption, df in s.tables:
            story.append(KeepTogether([Paragraph(escape(_sanitize(caption)), cap), table_flowable(df)]))
    doc.build(story)
    return buf.getvalue()
