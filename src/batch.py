"""Batch valuation from a CSV file.

    python -m src.batch data/sample_companies/sample_companies.csv --out reports --pdf

Writes ``batch_valuation_summary.csv`` (one row per company), ``batch_issues.csv`` (validation
problems, if any) and, with ``--pdf``, one PDF report per company.
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

import pandas as pd

from .monte_carlo import MonteCarloConfig
from .pipeline import analyze
from .reporting import build_pdf, make_figures
from .validation import parse_company_csv


def batch_valuation(csv_path, config: MonteCarloConfig | None = None) -> tuple[pd.DataFrame, pd.DataFrame, list]:
    """Return (summary table, validation issues, analyses) for every valid company in the CSV."""
    parsed = parse_company_csv(csv_path)
    rows, analyses = [], []
    for inp in parsed.inputs:
        a = analyze(inp, config)
        s = a.stats
        rows.append({
            "company": inp.company, "ticker": inp.ticker, "currency": inp.currency,
            "market_price": inp.market_price, "base_intrinsic_value": a.result.value_per_share,
            "expected_upside": a.result.value_per_share / inp.market_price - 1,
            "enterprise_value_m": a.result.enterprise_value, "equity_value_m": a.result.equity_value,
            "terminal_value_share_of_ev": a.result.terminal_value_share_of_ev,
            "mc_simulations": a.mc.n_valid, "mc_mean": s["mean"], "mc_median": s["median"], "mc_std": s["std"],
            "mc_cv": s["cv"], "mc_p5": s["p5"], "mc_p25": s["p25"], "mc_p75": s["p75"], "mc_p95": s["p95"],
            "prob_value_above_price": s["prob_above_price"],
            "bear_value": a.scenarios.loc["Bear", "Value per share"], "bull_value": a.scenarios.loc["Bull", "Value per share"],
        })
        analyses.append(a)
    return pd.DataFrame(rows), parsed.issues, analyses


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("csv")
    ap.add_argument("--out", default="reports")
    ap.add_argument("--sims", type=int, default=10_000)
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--pdf", action="store_true", help="also write one PDF report per company")
    args = ap.parse_args(argv)

    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    summary, issues, analyses = batch_valuation(args.csv, MonteCarloConfig(n_simulations=args.sims, seed=args.seed))
    if len(issues):
        issues.to_csv(out / "batch_issues.csv", index=False)
        print(f"{(issues['level'] == 'error').sum()} error(s), {(issues['level'] == 'warning').sum()} warning(s): see batch_issues.csv")
    if summary.empty:
        print("No valid companies to value.", file=sys.stderr)
        return 1
    summary.to_csv(out / "batch_valuation_summary.csv", index=False)
    if args.pdf:
        for a in analyses:
            inp = a.result.inputs
            pdf = build_pdf(f"Valuation Report: {inp.company} ({inp.ticker})", a.report(),
                            make_figures(a.result, a.mc, a.stats, a.wacc_g))
            (out / f"{inp.ticker.lower()}_valuation_report.pdf").write_bytes(pdf)
    print(summary[["ticker", "market_price", "base_intrinsic_value", "mc_median", "mc_p5", "mc_p95", "prob_value_above_price"]]
          .round(3).to_string(index=False))
    return 0


if __name__ == "__main__":
    sys.exit(main())
