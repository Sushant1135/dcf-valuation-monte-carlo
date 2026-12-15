"""Deterministic DCF valuation engine.

All monetary quantities are held in **millions** of the company's reporting currency and
shares in **millions**, so equity value (millions) / shares (millions) = value per share
in currency units.

Timing convention: cash flows arrive at the *end* of each forecast year, t = 1..5, and
the terminal value is computed at the end of year 5 and discounted with the year-5 factor.

Formulas
--------
    Revenue_t = Revenue_{t-1} * (1 + growth_t)           (historical Revenue_0 is an input)
    FCF_t     = Revenue_t * FCF_margin_t
    PV(FCF_t) = FCF_t / (1 + WACC)^t
    TV        = FCF_5 * (1 + g) / (WACC - g)             (Gordon Growth, requires WACC > g)
    PV(TV)    = TV / (1 + WACC)^5
    EV        = sum PV(FCF_t) + PV(TV)
    Equity    = EV - Net debt                            (net debt < 0 means net cash)
    Value/sh  = Equity / Shares outstanding
"""
from __future__ import annotations

from dataclasses import dataclass, field, replace
from typing import Sequence

import numpy as np
import pandas as pd

from .validation import N_FORECAST_YEARS, validate_inputs


def _as_tuple(x, n: int) -> tuple[float, ...]:
    """Broadcast a scalar to ``n`` values or convert a sequence to a tuple of floats."""
    if np.isscalar(x):
        return (float(x),) * n
    return tuple(float(v) for v in x)


@dataclass(frozen=True)
class DCFInputs:
    """All inputs of one valuation.

    *Historical inputs* (observed facts): ``base_revenue`` (last reported fiscal year),
    ``historical_revenue``, ``historical_fcf``, ``net_debt``, ``shares_outstanding``,
    ``market_price``.
    *Forecast assumptions* (judgement): ``growth_rates``, ``fcf_margins``, ``wacc``,
    ``terminal_growth``.
    """

    company: str
    ticker: str
    base_revenue: float
    growth_rates: Sequence[float]
    fcf_margins: Sequence[float]
    wacc: float
    terminal_growth: float
    net_debt: float
    shares_outstanding: float
    market_price: float
    currency: str = "USD"
    units: str = "millions"
    historical_revenue: Sequence[float] = field(default_factory=tuple)  # oldest -> t0
    historical_fcf: float | None = None
    data_source: str = ""

    def __post_init__(self) -> None:
        n = N_FORECAST_YEARS
        object.__setattr__(self, "growth_rates", _as_tuple(self.growth_rates, n))
        object.__setattr__(self, "fcf_margins", _as_tuple(self.fcf_margins, n))
        object.__setattr__(self, "historical_revenue", tuple(float(v) for v in self.historical_revenue))

    @property
    def forecast_years(self) -> int:
        return len(self.growth_rates)

    def with_changes(self, **kwargs) -> "DCFInputs":
        return replace(self, **kwargs)


@dataclass(frozen=True)
class DCFResult:
    """Output of :func:`run_dcf`."""

    inputs: DCFInputs
    projections: pd.DataFrame
    pv_fcf: float
    terminal_fcf: float  # FCF_5 * (1 + g)
    terminal_value: float
    pv_terminal_value: float
    enterprise_value: float
    net_debt: float
    equity_value: float
    value_per_share: float
    warnings: tuple[str, ...] = ()

    @property
    def terminal_value_share_of_ev(self) -> float:
        """PV(TV) / EV, or NaN if EV is not positive."""
        return self.pv_terminal_value / self.enterprise_value if self.enterprise_value > 0 else float("nan")

    @property
    def implied_terminal_fcf_multiple(self) -> float:
        """TV / FCF_5: the exit multiple on year-5 FCF implied by the Gordon Growth assumptions."""
        fcf5 = float(self.projections["FCF"].iloc[-1])
        return self.terminal_value / fcf5 if fcf5 > 0 else float("nan")


def value_per_share_vec(
    base_revenue: float,
    growth,
    margin,
    wacc,
    g,
    net_debt: float,
    shares: float,
    *,
    components: bool = False,
):
    """Vectorised DCF used by the Monte Carlo and sensitivity modules.

    ``growth`` and ``margin`` have shape ``(..., T)`` (one column per forecast year);
    ``wacc`` and ``g`` have shape ``(...)``. The leading dimensions broadcast, so one call
    can value 10,000 scenarios or a whole sensitivity grid. Where ``wacc <= g`` the result
    is NaN (the Gordon Growth Model is undefined there).
    """
    growth = np.asarray(growth, dtype=float)
    margin = np.broadcast_to(np.asarray(margin, dtype=float), np.broadcast_shapes(growth.shape, np.shape(margin)))
    wacc = np.asarray(wacc, dtype=float)
    g = np.asarray(g, dtype=float)
    t = np.arange(1, growth.shape[-1] + 1)

    revenue = base_revenue * np.cumprod(1.0 + growth, axis=-1)
    fcf = revenue * margin
    disc = (1.0 + wacc)[..., None] ** (-t)
    pv_fcf = (fcf * disc).sum(axis=-1)
    valid = wacc > g
    spread = np.where(valid, wacc - g, np.nan)
    tv = fcf[..., -1] * (1.0 + g) / spread
    pv_tv = tv * disc[..., -1]
    ev = pv_fcf + pv_tv
    per_share = (ev - net_debt) / shares
    if components:
        return per_share, ev, pv_fcf, pv_tv
    return per_share


def project_fcf(inputs: DCFInputs) -> pd.DataFrame:
    """Five-year revenue and FCF projection (before discounting)."""
    growth = np.array(inputs.growth_rates)
    margins = np.array(inputs.fcf_margins)
    revenue = inputs.base_revenue * np.cumprod(1.0 + growth)
    years = np.arange(1, len(growth) + 1)
    return pd.DataFrame(
        {
            "Year": years,
            "Revenue Growth": growth,
            "Revenue": revenue,
            "FCF Margin": margins,
            "FCF": revenue * margins,
        }
    )


def terminal_value(final_fcf: float, wacc: float, g: float) -> float:
    """Gordon Growth terminal value at the end of the final forecast year."""
    if wacc <= g:
        raise ValueError(f"WACC ({wacc:.4f}) must be greater than terminal growth ({g:.4f}).")
    return final_fcf * (1.0 + g) / (wacc - g)


def run_dcf(inputs: DCFInputs) -> DCFResult:
    """Run the full DCF. Raises ``ValidationError`` for invalid inputs."""
    warnings = validate_inputs(inputs)
    proj = project_fcf(inputs)
    proj["Discount Factor"] = (1.0 + inputs.wacc) ** (-proj["Year"].to_numpy())
    proj["PV of FCF"] = proj["FCF"] * proj["Discount Factor"]

    pv_fcf = float(proj["PV of FCF"].sum())
    final_fcf = float(proj["FCF"].iloc[-1])
    tv = terminal_value(final_fcf, inputs.wacc, inputs.terminal_growth)
    pv_tv = tv * float(proj["Discount Factor"].iloc[-1])
    ev = pv_fcf + pv_tv
    equity = ev - inputs.net_debt
    per_share = equity / inputs.shares_outstanding
    if equity <= 0:
        warnings = warnings + ["Equity value is not positive: net debt exceeds enterprise value."]
    return DCFResult(
        inputs=inputs,
        projections=proj,
        pv_fcf=pv_fcf,
        terminal_fcf=final_fcf * (1.0 + inputs.terminal_growth),
        terminal_value=tv,
        pv_terminal_value=pv_tv,
        enterprise_value=ev,
        net_debt=inputs.net_debt,
        equity_value=equity,
        value_per_share=per_share,
        warnings=tuple(warnings),
    )


def enterprise_to_equity_bridge(result: DCFResult) -> pd.DataFrame:
    """Rows of the EV -> equity -> per-share bridge (for tables and waterfall charts)."""
    return pd.DataFrame(
        [
            ("PV of forecast FCF (Years 1-5)", result.pv_fcf),
            ("PV of terminal value", result.pv_terminal_value),
            ("Enterprise value", result.enterprise_value),
            ("Less: net debt" if result.net_debt >= 0 else "Add: net cash", -result.net_debt),
            ("Equity value", result.equity_value),
        ],
        columns=["Item", "Amount"],
    )
