"""DCF Valuation with Monte Carlo Simulation: Streamlit dashboard.

Run with:  streamlit run app.py
"""
from __future__ import annotations

import hashlib
import json
from dataclasses import asdict
from pathlib import Path

import streamlit as st

from dashboard import (
    executive_summary, reporting_page, sensitivity_page, simulation_page, valuation_page,
)
from dashboard.components import inject_css
from src.dcf_model import DCFInputs
from src.monte_carlo import DistributionSpec, MonteCarloConfig, SimulationError
from src.pipeline import Analysis, analyze
from src.validation import ValidationError, parse_company_csv

ROOT = Path(__file__).parent
SAMPLE_CSV = ROOT / "data" / "sample_companies" / "sample_companies.csv"
TEMPLATE_CSV = ROOT / "data" / "sample_companies" / "upload_template.csv"
PAGES = ["Executive Summary", "DCF Valuation Model", "Monte Carlo Analysis", "Sensitivity Analysis", "Financial Reporting"]
PAGE_KEYS = ["summary", "dcf", "montecarlo", "sensitivity", "report"]
DISTS = ["normal", "triangular", "uniform"]

st.set_page_config(page_title="DCF + Monte Carlo Valuation", page_icon=None, layout="wide", initial_sidebar_state="expanded")
inject_css()


@st.cache_data(show_spinner="Running DCF and Monte Carlo simulation...", max_entries=16)
def cached_analysis(inputs_json: str, config_json: str) -> Analysis:
    d = json.loads(inputs_json)
    inputs = DCFInputs(**d)
    c = json.loads(config_json)
    cfg = MonteCarloConfig(
        n_simulations=c["n_simulations"], seed=c["seed"], min_spread=c["min_spread"],
        **{k: DistributionSpec(**c[k]) for k in ("growth", "wacc", "terminal_growth", "margin")},
    )
    return analyze(inputs, cfg)


def _dump(obj) -> str:
    return json.dumps(asdict(obj), sort_keys=True, default=float, allow_nan=True)


@st.cache_data(show_spinner=False)
def load_samples() -> list[DCFInputs]:
    return parse_company_csv(SAMPLE_CSV).inputs


def pct_input(label: str, value: float, key: str, lo: float, hi: float, step: float = 0.5, help: str | None = None) -> float:
    return st.number_input(label, value=round(value * 100, 4), min_value=lo, max_value=hi, step=step, key=key,
                           format="%.2f", help=help) / 100.0


def sidebar() -> tuple[DCFInputs, MonteCarloConfig, str]:
    st.sidebar.markdown("# DCF + Monte Carlo")
    st.sidebar.caption("Intrinsic value per share with simulated uncertainty")

    qp = st.query_params
    if "nav" not in st.session_state:
        st.session_state["nav"] = PAGES[PAGE_KEYS.index(qp["page"])] if qp.get("page") in PAGE_KEYS else PAGES[0]
    page = st.sidebar.radio("Navigation", PAGES, key="nav")
    st.query_params["page"] = PAGE_KEYS[PAGES.index(page)]

    st.sidebar.divider()
    st.sidebar.markdown("**Company data**")
    mode = st.sidebar.radio("Source", ["Sample companies", "Upload CSV", "Manual entry"], label_visibility="collapsed")
    samples = load_samples()
    base: DCFInputs | None = None
    manual = False

    if mode == "Sample companies":
        names = [f"{s.ticker}: {s.company}" for s in samples]
        default = next((i for i, s in enumerate(samples) if s.ticker == qp.get("company")), 0)
        base = samples[st.sidebar.selectbox("Company", range(len(samples)), index=default, format_func=lambda i: names[i])]
        st.sidebar.caption("Illustrative fictional data, not real company financials.")
    elif mode == "Upload CSV":
        st.sidebar.download_button("Download CSV template", TEMPLATE_CSV.read_bytes(), "dcf_upload_template.csv", "text/csv")
        up = st.sidebar.file_uploader("Company CSV", type=["csv"], help="One row per company. See data/README.md for the format.")
        if up is None:
            st.info("Upload a CSV (template in the sidebar) or switch to *Sample companies*.")
            st.stop()
        parsed = parse_company_csv(up)
        if len(parsed.issues):
            errs = parsed.issues[parsed.issues["level"] == "error"]
            warns = parsed.issues[parsed.issues["level"] == "warning"]
            if len(errs):
                st.error(f"{len(errs)} problem(s) found in the uploaded file; affected rows were skipped.")
                st.dataframe(errs, hide_index=True, width="stretch")
            if len(warns):
                with st.expander(f"{len(warns)} warning(s)"):
                    st.dataframe(warns, hide_index=True, width="stretch")
        if not parsed.inputs:
            st.stop()
        base = parsed.inputs[st.sidebar.selectbox("Company", range(len(parsed.inputs)),
                                                  format_func=lambda i: f"{parsed.inputs[i].ticker}: {parsed.inputs[i].company}")]
    else:
        manual = True
        base = samples[0]

    scope = f"{mode}|{base.ticker}|{base.company}" if not manual else "manual"
    k = lambda name: f"{scope}|{name}"

    st.sidebar.divider()
    with st.sidebar.expander("Historical inputs", expanded=manual):
        if manual:
            company = st.text_input("Company name", "My Company", key=k("name"))
            ticker = st.text_input("Ticker", "MYCO", key=k("ticker"))
            currency = st.text_input("Currency code", "USD", key=k("ccy")).upper()
            base_revenue = st.number_input("Base-year revenue (millions)", value=1000.0, step=50.0, key=k("rev"))
            net_debt = st.number_input("Net debt (millions; negative = net cash)", value=200.0, step=50.0, key=k("nd"))
            shares = st.number_input("Shares outstanding (millions)", value=100.0, step=1.0, key=k("sh"),
                                     help="Zero is rejected by validation.")
        else:
            company, ticker, currency = base.company, base.ticker, base.currency
            base_revenue, net_debt, shares = base.base_revenue, base.net_debt, base.shares_outstanding
            st.caption(f"Base revenue {base_revenue:,.0f}m | Net debt {net_debt:,.0f}m | Shares {shares:,.1f}m")
        price = st.number_input("Current market price per share", value=float(base.market_price), step=0.5,
                                key=k("price"), format="%.2f")

    with st.sidebar.expander("Forecast assumptions", expanded=True):
        st.caption("Revenue growth per year (%)")
        gcols = st.columns(2)
        growth = [gcols[i % 2].number_input(f"Year {i + 1}", value=round(base.growth_rates[i] * 100, 2), step=0.5,
                                            min_value=-50.0, max_value=100.0, key=k(f"g{i}"), format="%.1f") / 100
                  for i in range(5)]
        st.caption("FCF margin per year (%)")
        mcols = st.columns(2)
        margins = [mcols[i % 2].number_input(f"Year {i + 1}", value=round(base.fcf_margins[i] * 100, 2), step=0.5,
                                             min_value=-50.0, max_value=95.0, key=k(f"m{i}"), format="%.1f") / 100
                   for i in range(5)]
        wacc = pct_input("WACC (%)", base.wacc, k("wacc"), 0.5, 40.0, 0.25, "Discount rate applied to FCF and terminal value.")
        tg = pct_input("Terminal growth (%)", base.terminal_growth, k("tg"), -10.0, 15.0, 0.25,
                       "Perpetual growth after Year 5. Must be below WACC.")

    with st.sidebar.expander("Monte Carlo settings"):
        n_sims = int(st.number_input("Simulations", 10_000, 200_000, 10_000, 5_000, key="n_sims",
                                     help="At least 10,000."))
        seed = int(st.number_input("Random seed", 0, 2**31 - 1, 42, 1, key="seed", help="Same seed gives identical results."))
        st.caption("Uncertainty around the base case (standard deviation, or half-width for triangular / uniform)")
        gs = st.number_input("Growth shift, all years (pp)", 0.0, 10.0, 2.0, 0.25, key="gs") / 100
        ws = st.number_input("WACC (pp)", 0.0, 5.0, 1.0, 0.25, key="ws") / 100
        ts = st.number_input("Terminal growth (pp)", 0.0, 3.0, 0.5, 0.25, key="ts") / 100
        ms = st.number_input("FCF margin shift, all years (pp)", 0.0, 10.0, 0.0, 0.5, key="ms",
                             help="0 keeps margins fixed at the base case.") / 100
        dg = st.selectbox("Growth distribution", DISTS, key="dg")
        dw = st.selectbox("WACC distribution", DISTS, key="dw")
        dt = st.selectbox("Terminal growth distribution", DISTS, key="dt")
        cfg = MonteCarloConfig(
            n_simulations=n_sims, seed=seed,
            growth=DistributionSpec(dg, gs, -0.10, 0.10),
            wacc=DistributionSpec(dw, ws, 0.04, 0.20),
            terminal_growth=DistributionSpec(dt, ts, -0.01, 0.04),
            margin=DistributionSpec("normal", ms, -0.05, 0.05),
        )

    st.sidebar.divider()
    st.sidebar.caption("Educational model. Not investment advice; simulated results are not predictions of market returns.")

    inputs = DCFInputs(
        company=company, ticker=ticker, base_revenue=base_revenue, growth_rates=growth, fcf_margins=margins,
        wacc=wacc, terminal_growth=tg, net_debt=net_debt, shares_outstanding=shares, market_price=price,
        currency=currency, units="millions",
        historical_revenue=base.historical_revenue if not manual else (),
        historical_fcf=base.historical_fcf if not manual else None,
        data_source=base.data_source if not manual else "Manual entry",
    )
    return inputs, cfg, page


def main() -> None:
    inputs, cfg, page = sidebar()
    try:
        ij, cj = _dump(inputs), _dump(cfg)
        a = cached_analysis(ij, cj)
    except ValidationError as exc:
        st.error("The inputs are not valid, so no valuation was run:")
        for e in exc.errors:
            st.markdown(f"- {e}")
        st.stop()
    except (SimulationError, ValueError) as exc:
        st.error(f"Simulation could not be completed: {exc}")
        st.stop()

    if page == PAGES[0]:
        executive_summary.render(a)
    elif page == PAGES[1]:
        valuation_page.render(a)
    elif page == PAGES[2]:
        simulation_page.render(a)
    elif page == PAGES[3]:
        sensitivity_page.render(a)
    else:
        reporting_page.render(a, hashlib.md5((ij + cj).encode()).hexdigest())


main()
