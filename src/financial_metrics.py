"""Financial metrics: definitions, calculations and interpretations.

Every metric exposed in the dashboard / report has an entry in :data:`METRIC_DEFINITIONS`
(definition, formula, unit and whether it is an *assumption* or a *calculated result*).
"""
from __future__ import annotations

import math
from typing import Mapping

import numpy as np
import pandas as pd

from .dcf_model import DCFResult

# ------------------------------------------------------------------ definitions ------
# kind: "Assumption" (user input) | "Calculated" (model output) | "Simulated" (Monte Carlo output)
METRIC_DEFINITIONS: dict[str, dict[str, str]] = {
    "Current Market Price": dict(
        kind="Assumption", unit="currency / share", formula="User input",
        definition="Latest observed trading price of one share, supplied by the user.",
        meaning="The benchmark the model's intrinsic value is compared against."),
    "Base Case Intrinsic Value": dict(
        kind="Calculated", unit="currency / share", formula="(EV - Net debt) / Shares",
        definition="Equity value per share implied by the base-case DCF.",
        meaning="What one share is worth if the base-case assumptions hold; it is only as reliable as those assumptions."),
    "Expected Upside/Downside": dict(
        kind="Calculated", unit="% of market price", formula="Intrinsic value / Market price - 1",
        definition="Percentage gap between base-case intrinsic value and the market price.",
        meaning="Positive: the model values the share above the market price. Negative: below."),
    "Enterprise Value": dict(
        kind="Calculated", unit="currency, millions", formula="PV(FCF 1-5) + PV(TV)",
        definition="Present value of all operating cash flows to all capital providers.",
        meaning="Value of the operating business before deducting debt or adding cash."),
    "Equity Value": dict(
        kind="Calculated", unit="currency, millions", formula="EV - Net debt",
        definition="Enterprise value attributable to shareholders after net debt (or plus net cash).",
        meaning="Total value of the shares; divide by shares outstanding for the per-share value."),
    "Margin of Safety": dict(
        kind="Calculated", unit="% of intrinsic value", formula="(Intrinsic value - Price) / Intrinsic value",
        definition="How far the market price sits below intrinsic value, relative to intrinsic value.",
        meaning="Positive values are a cushion against estimation error; negative means the price exceeds modelled value."),
    "Median Simulated Value": dict(
        kind="Simulated", unit="currency / share", formula="50th percentile of simulated values",
        definition="Middle value of the Monte Carlo distribution of intrinsic value per share.",
        meaning="Robust central estimate; less affected by extreme draws than the mean."),
    "5th Percentile": dict(
        kind="Simulated", unit="currency / share", formula="5th percentile of simulated values",
        definition="Value below which 5% of simulated outcomes fall.",
        meaning="A downside scenario under the sampled uncertainty (not a worst case)."),
    "95th Percentile": dict(
        kind="Simulated", unit="currency / share", formula="95th percentile of simulated values",
        definition="Value below which 95% of simulated outcomes fall.",
        meaning="An upside scenario under the sampled uncertainty (not a best case)."),
    "Probability of Undervaluation": dict(
        kind="Simulated", unit="% of simulations", formula="count(value > price) / valid simulations",
        definition="Share of simulations in which intrinsic value exceeds the market price.",
        meaning="A model-based frequency under the stated assumptions. It is not the probability that the stock will rise."),
    "Terminal Value Contribution": dict(
        kind="Calculated", unit="% of EV", formula="PV(TV) / EV",
        definition="Share of enterprise value that comes from the terminal value.",
        meaning="High shares (above ~75%) mean the valuation depends mainly on long-run assumptions, not the explicit forecast."),
    "WACC": dict(
        kind="Assumption", unit="% per year", formula="User input",
        definition="Weighted average cost of capital: the blended required return on debt and equity.",
        meaning="The annual rate used to discount future cash flows. Higher WACC means lower value."),
    "Terminal Growth Rate": dict(
        kind="Assumption", unit="% per year", formula="User input",
        definition="Perpetual growth rate of FCF after Year 5.",
        meaning="Should not exceed long-run nominal economic growth; must be below WACC."),
    "PV of Forecast FCF": dict(
        kind="Calculated", unit="currency, millions", formula="sum FCF_t / (1 + WACC)^t, t = 1..5",
        definition="Present value of the five explicit free cash flows.",
        meaning="Value created during the explicit forecast period."),
    "PV of Terminal Value": dict(
        kind="Calculated", unit="currency, millions", formula="[FCF_5 (1+g) / (WACC - g)] / (1 + WACC)^5",
        definition="Present value of all cash flows after Year 5 under the Gordon Growth Model.",
        meaning="Value attributed to the business beyond the forecast horizon."),
    "Simulated Mean": dict(
        kind="Simulated", unit="currency / share", formula="mean of simulated values",
        definition="Average of simulated intrinsic values per share.",
        meaning="Pulled above the median when the distribution is right-skewed (typical for DCFs)."),
    "Standard Deviation": dict(
        kind="Simulated", unit="currency / share", formula="sample std. dev. (ddof = 1)",
        definition="Dispersion of simulated values around the mean.",
        meaning="Larger values mean the valuation is more sensitive to the uncertain inputs."),
    "Coefficient of Variation": dict(
        kind="Simulated", unit="ratio (std / mean)", formula="Standard deviation / Mean",
        definition="Standard deviation relative to the mean; a unit-free measure of valuation uncertainty.",
        meaning="Compare uncertainty across companies: below ~0.3 is a tight distribution, above ~0.6 is wide."),
    "Valuation Range": dict(
        kind="Simulated", unit="currency / share", formula="95th percentile - 5th percentile",
        definition="Width of the central 90% interval of simulated values.",
        meaning="How wide the plausible valuation band is under the sampled uncertainty."),
}

TERMINAL_SHARE_WARNING = 0.75


# ----------------------------------------------------------------- calculations ------
def upside_pct(value: float, price: float) -> float:
    """Value / price - 1 (NaN if price is not positive)."""
    return value / price - 1.0 if price > 0 else float("nan")


def margin_of_safety(value: float, price: float) -> float:
    """(value - price) / value; NaN when intrinsic value is not positive (undefined)."""
    return (value - price) / value if value > 0 else float("nan")


def simulation_statistics(values: np.ndarray, market_price: float) -> dict[str, float]:
    """Summary statistics of simulated intrinsic values per share."""
    v = np.asarray(values, dtype=float)
    v = v[np.isfinite(v)]
    if v.size == 0:
        raise ValueError("No valid simulated values to summarise.")
    mean = float(v.mean())
    std = float(v.std(ddof=1)) if v.size > 1 else 0.0
    p5, p25, p50, p75, p95 = (float(x) for x in np.percentile(v, [5, 25, 50, 75, 95]))
    return {
        "n": int(v.size),
        "mean": mean,
        "median": p50,
        "std": std,
        "p5": p5,
        "p25": p25,
        "p75": p75,
        "p95": p95,
        "min": float(v.min()),
        "max": float(v.max()),
        "prob_above_price": float((v > market_price).mean()),
        "expected_upside_mean": upside_pct(mean, market_price),
        "expected_upside_median": upside_pct(p50, market_price),
        "cv": std / mean if mean > 0 else float("nan"),
        "range_90": p95 - p5,
    }


def verdict(base_upside: float, threshold: float = 0.10) -> str:
    """Label for the base-case gap to market price. A model description, not advice."""
    if not math.isfinite(base_upside):
        return "Not determinable"
    if base_upside > threshold:
        return "Model value above market price"
    if base_upside < -threshold:
        return "Model value below market price"
    return "Model value close to market price"


def valuation_summary(result: DCFResult, stats: Mapping[str, float]) -> pd.DataFrame:
    """The decision-oriented summary table (one row per metric)."""
    inp = result.inputs
    ccy = inp.currency
    iv, price = result.value_per_share, inp.market_price
    up = upside_pct(iv, price)
    mos = margin_of_safety(iv, price)
    tvs = result.terminal_value_share_of_ev

    def mos_note() -> str:
        if not math.isfinite(mos):
            return "Undefined because intrinsic value is not positive."
        return (f"Price is {abs(mos):.1%} {'below' if mos > 0 else 'above'} intrinsic value.")

    rows = [
        ("Current Market Price", price, f"{ccy}/share", "Observed price supplied by the user."),
        ("Base Case Intrinsic Value", iv, f"{ccy}/share", "DCF value under base-case assumptions."),
        ("Expected Upside/Downside", up, "%", "Positive = model value above market price."),
        ("Enterprise Value", result.enterprise_value, f"{ccy} m", "PV of forecast FCF plus PV of terminal value."),
        ("Equity Value", result.equity_value, f"{ccy} m",
         "Net cash added." if result.net_debt < 0 else "Net debt deducted."),
        ("Margin of Safety", mos, "%", mos_note()),
        ("Median Simulated Value", stats["median"], f"{ccy}/share", "Middle of the Monte Carlo distribution."),
        ("5th Percentile", stats["p5"], f"{ccy}/share", "Downside scenario: 5% of simulations fall below."),
        ("95th Percentile", stats["p95"], f"{ccy}/share", "Upside scenario: 95% of simulations fall below."),
        ("Probability of Undervaluation", stats["prob_above_price"], "%",
         "Share of simulations with value above price (not a market forecast)."),
        ("Terminal Value Contribution", tvs, "% of EV",
         "Above 75%: valuation relies heavily on long-run assumptions." if tvs > TERMINAL_SHARE_WARNING
         else "Explicit forecast contributes a meaningful share of value."),
        ("WACC", inp.wacc, "%", "Assumption: annual discount rate."),
        ("Terminal Growth Rate", inp.terminal_growth, "%", "Assumption: perpetual growth after Year 5."),
        ("PV of Forecast FCF", result.pv_fcf, f"{ccy} m", "Present value of Years 1-5 free cash flow."),
        ("PV of Terminal Value", result.pv_terminal_value, f"{ccy} m", "Present value of cash flows beyond Year 5."),
        ("Standard Deviation", stats["std"], f"{ccy}/share", "Spread of simulated values."),
        ("Coefficient of Variation", stats["cv"], "ratio", "Std. dev. / mean: relative valuation uncertainty."),
        ("Valuation Range", stats["range_90"], f"{ccy}/share", "95th minus 5th percentile."),
    ]
    out = pd.DataFrame(rows, columns=["Metric", "Value", "Unit", "Interpretation"])
    out.insert(1, "Type", out["Metric"].map(lambda m: METRIC_DEFINITIONS[m]["kind"]))
    return out


# ------------------------------------------------------------------- formatting ------
CURRENCY_SYMBOLS = {"USD": "$", "EUR": "€", "GBP": "£", "INR": "₹", "JPY": "¥", "CNY": "¥", "CAD": "C$", "AUD": "A$"}


def currency_symbol(code: str) -> str:
    return CURRENCY_SYMBOLS.get(str(code).upper(), f"{str(code).upper()} ")


def fmt_money(x: float, code: str = "USD", decimals: int = 2) -> str:
    if x is None or not math.isfinite(x):
        return "n/a"
    sym = currency_symbol(code)
    sign = "-" if x < 0 else ""
    return f"{sign}{sym}{abs(x):,.{decimals}f}"


def fmt_millions(x: float, code: str = "USD") -> str:
    """Format a value held in millions, switching to billions above 10,000m."""
    if x is None or not math.isfinite(x):
        return "n/a"
    sym = currency_symbol(code)
    sign = "-" if x < 0 else ""
    a = abs(x)
    return f"{sign}{sym}{a / 1000:,.2f}bn" if a >= 10_000 else f"{sign}{sym}{a:,.0f}m"


def fmt_pct(x: float, decimals: int = 1, signed: bool = False) -> str:
    if x is None or not math.isfinite(x):
        return "n/a"
    return f"{x:+.{decimals}%}" if signed else f"{x:.{decimals}%}"


def format_summary_value(metric: str, value: float, unit: str, code: str) -> str:
    """Human-readable string for one row of :func:`valuation_summary`."""
    if unit.startswith("%"):
        return fmt_pct(value, 1, signed=metric in ("Expected Upside/Downside",))
    if unit.endswith("m"):
        return fmt_millions(value, code)
    if unit == "ratio":
        return "n/a" if not math.isfinite(value) else f"{value:.2f}"
    return fmt_money(value, code)
