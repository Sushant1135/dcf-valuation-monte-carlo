import math
import zipfile
import io

import pandas as pd
import pytest

from src.batch import batch_valuation
from src.dcf_model import run_dcf
from src.financial_metrics import (
    METRIC_DEFINITIONS, fmt_millions, fmt_money, fmt_pct, margin_of_safety, upside_pct, valuation_summary, verdict,
)
from src.monte_carlo import MonteCarloConfig
from src.pipeline import analyze
from src.reporting import build_pdf, export_tables_zip, make_figures, report_to_markdown

SAMPLE = "data/sample_companies/sample_companies.csv"


def test_upside_and_margin_of_safety_formulas():
    assert upside_pct(120, 100) == pytest.approx(0.20)
    assert upside_pct(80, 100) == pytest.approx(-0.20)
    assert margin_of_safety(120, 100) == pytest.approx(20 / 120)      # relative to intrinsic value
    assert margin_of_safety(80, 100) == pytest.approx(-20 / 80)
    assert math.isnan(margin_of_safety(-5, 10))


def test_verdict_labels():
    assert "above" in verdict(0.2) and "below" in verdict(-0.2) and "close" in verdict(0.05)
    assert verdict(float("nan")) == "Not determinable"


def test_formatting():
    assert fmt_money(1234.5, "USD") == "$1,234.50" and fmt_money(-3, "USD") == "-$3.00"
    assert fmt_millions(1775, "USD") == "$1,775m" and fmt_millions(29016, "USD") == "$29.02bn"
    assert fmt_pct(0.1234, 1) == "12.3%" and fmt_pct(0.05, 1, signed=True) == "+5.0%"
    assert fmt_money(float("nan")) == "n/a"


def test_summary_has_every_required_metric(hand_inputs):
    a = analyze(hand_inputs, MonteCarloConfig(n_simulations=2000))
    table = valuation_summary(a.result, a.stats)
    required = ["Current Market Price", "Base Case Intrinsic Value", "Expected Upside/Downside", "Enterprise Value",
                "Equity Value", "Margin of Safety", "Median Simulated Value", "5th Percentile", "95th Percentile",
                "Probability of Undervaluation", "Terminal Value Contribution", "WACC", "Terminal Growth Rate"]
    assert set(required) <= set(table["Metric"])
    assert set(table["Type"]) <= {"Assumption", "Calculated", "Simulated"}
    assert all(m in METRIC_DEFINITIONS for m in table["Metric"])
    row = table.set_index("Metric")["Value"]
    assert row["Base Case Intrinsic Value"] == pytest.approx(33.5)
    assert row["Expected Upside/Downside"] == pytest.approx(33.5 / 30 - 1)
    assert row["Margin of Safety"] == pytest.approx((33.5 - 30) / 33.5)
    assert row["Terminal Value Contribution"] == pytest.approx(1275 / 1775)


def test_report_pdf_markdown_and_zip(varied_inputs):
    a = analyze(varied_inputs, MonteCarloConfig(n_simulations=2000))
    sections = a.report()
    assert [s.title.split(".")[0] for s in sections] == [str(i) for i in range(1, 9)]
    pdf = build_pdf("T", sections, make_figures(a.result, a.mc, a.stats, a.wacc_g))
    assert pdf.startswith(b"%PDF") and len(pdf) > 20_000
    md = report_to_markdown("T", sections)
    assert "not investment advice" in md and "Risk Factors" in md and "Limitations" in md
    z = zipfile.ZipFile(io.BytesIO(export_tables_zip(a.export_tables())))
    assert {"valuation_summary.csv", "mc_simulations.csv", "dcf_projection.csv"} <= set(z.namelist())
    assert len(pd.read_csv(z.open("mc_simulations.csv"))) == 2000


def test_full_pipeline_on_samples_is_reproducible():
    s1, issues, _ = batch_valuation(SAMPLE, MonteCarloConfig(seed=1))
    s2, _, _ = batch_valuation(SAMPLE, MonteCarloConfig(seed=1))
    pd.testing.assert_frame_equal(s1, s2)
    assert len(s1) == 4 and (s1["mc_simulations"] == 10_000).all()
    assert (s1["mc_p5"] < s1["mc_median"]).all() and (s1["mc_median"] < s1["mc_p95"]).all()
    assert (s1["bear_value"] < s1["base_intrinsic_value"]).all() and (s1["base_intrinsic_value"] < s1["bull_value"]).all()
    assert (issues["level"] != "error").all()
