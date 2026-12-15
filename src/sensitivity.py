"""Sensitivity analysis: two-way tables/heatmaps, bull/base/bear scenarios and driver ranking.

Every grid is built *around the base case* with financially reasonable step sizes.
Combinations that are invalid (WACC - g below the minimum spread, or a non-positive FCF
margin) are returned as NaN and therefore left blank in tables and heatmaps.
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import Sequence

import numpy as np
import pandas as pd

from .dcf_model import DCFInputs, value_per_share_vec
from .monte_carlo import MonteCarloResult
from .validation import MIN_SPREAD, SPREAD_TOL


def _value(inputs: DCFInputs, growth, margin, wacc, g, min_spread: float = MIN_SPREAD):
    """Per-share value, NaN where WACC - g < min_spread."""
    wacc, g = np.asarray(wacc, float), np.asarray(g, float)
    v = value_per_share_vec(inputs.base_revenue, growth, margin, wacc, g, inputs.net_debt, inputs.shares_outstanding)
    return np.where(wacc - g >= min_spread - SPREAD_TOL, v, np.nan)


def default_axis(centre: float, step: float, points: int = 5, floor: float | None = None) -> np.ndarray:
    """Symmetric axis around ``centre`` with ``points`` values (odd), optionally floored."""
    half = points // 2
    axis = centre + step * np.arange(-half, half + 1)
    if floor is not None:
        axis = axis[axis >= floor - 1e-12]
    return np.round(axis, 6)


def wacc_vs_terminal_growth(
    inputs: DCFInputs,
    waccs: Sequence[float] | None = None,
    growths: Sequence[float] | None = None,
    min_spread: float = MIN_SPREAD,
) -> pd.DataFrame:
    """Value per share; rows = terminal growth, columns = WACC."""
    waccs = np.asarray(waccs if waccs is not None else default_axis(inputs.wacc, 0.01, 5, floor=0.02), float)
    growths = np.asarray(
        growths if growths is not None else default_axis(inputs.terminal_growth, 0.005, 5, floor=-0.02), float
    )
    grid = _value(inputs, np.array(inputs.growth_rates), np.array(inputs.fcf_margins),
                  waccs[None, :], growths[:, None], min_spread)
    return pd.DataFrame(grid, index=pd.Index(growths, name="Terminal growth"), columns=pd.Index(waccs, name="WACC"))


def growth_vs_wacc(
    inputs: DCFInputs,
    growth_shifts: Sequence[float] | None = None,
    waccs: Sequence[float] | None = None,
    min_spread: float = MIN_SPREAD,
) -> pd.DataFrame:
    """Value per share; rows = average forecast revenue growth, columns = WACC.

    Each row shifts all five yearly growth rates by the same number of growth points; the
    row label is the resulting average growth rate over Years 1-5.
    """
    shifts = np.asarray(growth_shifts if growth_shifts is not None else [-0.04, -0.02, 0.0, 0.02, 0.04], float)
    waccs = np.asarray(waccs if waccs is not None else default_axis(inputs.wacc, 0.01, 5, floor=0.02), float)
    base = np.array(inputs.growth_rates)
    growth = np.maximum(base[None, None, :] + shifts[:, None, None], -0.95)
    grid = _value(inputs, growth, np.array(inputs.fcf_margins), waccs[None, :], inputs.terminal_growth, min_spread)
    index = pd.Index(np.round(base.mean() + shifts, 6), name="Avg. revenue growth (Y1-5)")
    return pd.DataFrame(grid, index=index, columns=pd.Index(waccs, name="WACC"))


def margin_vs_wacc(
    inputs: DCFInputs,
    margin_shifts: Sequence[float] | None = None,
    waccs: Sequence[float] | None = None,
    min_spread: float = MIN_SPREAD,
) -> pd.DataFrame:
    """Value per share; rows = average FCF margin, columns = WACC. Non-positive margins are excluded."""
    shifts = np.asarray(margin_shifts if margin_shifts is not None else [-0.04, -0.02, 0.0, 0.02, 0.04], float)
    waccs = np.asarray(waccs if waccs is not None else default_axis(inputs.wacc, 0.01, 5, floor=0.02), float)
    base = np.array(inputs.fcf_margins)
    margin = base[None, None, :] + shifts[:, None, None]
    grid = _value(inputs, np.array(inputs.growth_rates), margin, waccs[None, :], inputs.terminal_growth, min_spread)
    invalid_margin = (margin[:, 0, :].min(axis=-1) <= 0)[:, None]
    grid = np.where(invalid_margin, np.nan, grid)
    index = pd.Index(np.round(base.mean() + shifts, 6), name="Avg. FCF margin (Y1-5)")
    return pd.DataFrame(grid, index=index, columns=pd.Index(waccs, name="WACC"))


# ------------------------------------------------------------------ scenarios ------
@dataclass(frozen=True)
class Scenario:
    """Deviation from the base case. Shifts are absolute (0.01 = 1 percentage point)."""

    name: str
    growth_shift: float = 0.0
    margin_shift: float = 0.0
    wacc_shift: float = 0.0
    terminal_growth_shift: float = 0.0


DEFAULT_SCENARIOS = (
    Scenario("Bear", growth_shift=-0.03, margin_shift=-0.02, wacc_shift=+0.01, terminal_growth_shift=-0.005),
    Scenario("Base"),
    Scenario("Bull", growth_shift=+0.03, margin_shift=+0.02, wacc_shift=-0.01, terminal_growth_shift=+0.005),
)


def scenario_analysis(
    inputs: DCFInputs, scenarios: Sequence[Scenario] = DEFAULT_SCENARIOS, min_spread: float = MIN_SPREAD
) -> pd.DataFrame:
    """Value per share and assumptions for each scenario (rows)."""
    rows = []
    for sc in scenarios:
        growth = np.maximum(np.array(inputs.growth_rates) + sc.growth_shift, -0.95)
        margin = np.array(inputs.fcf_margins) + sc.margin_shift
        wacc = inputs.wacc + sc.wacc_shift
        g = inputs.terminal_growth + sc.terminal_growth_shift
        v, ev, _, pv_tv = value_per_share_vec(
            inputs.base_revenue, growth, margin, wacc, g, inputs.net_debt, inputs.shares_outstanding, components=True
        )
        valid = wacc - g >= min_spread - SPREAD_TOL
        v = float(v) if valid else float("nan")
        rows.append(
            {
                "Scenario": sc.name,
                "Avg. revenue growth": float(growth.mean()),
                "Avg. FCF margin": float(margin.mean()),
                "WACC": wacc,
                "Terminal growth": g,
                "Enterprise value": float(ev) if valid else float("nan"),
                "Value per share": v,
                "vs. market price": v / inputs.market_price - 1 if valid else float("nan"),
            }
        )
    return pd.DataFrame(rows).set_index("Scenario")


# ----------------------------------------------------------------- driver ranking ------
def tornado(
    inputs: DCFInputs,
    growth_delta: float = 0.02,
    margin_delta: float = 0.02,
    wacc_delta: float = 0.01,
    tg_delta: float = 0.005,
    min_spread: float = MIN_SPREAD,
) -> pd.DataFrame:
    """One-at-a-time sensitivity: value per share when each driver moves by +/- its delta.

    Sorted by the size of the swing, so the first row is the main valuation driver for
    the stated shock sizes.
    """
    g0, m0 = np.array(inputs.growth_rates), np.array(inputs.fcf_margins)
    w0, t0 = inputs.wacc, inputs.terminal_growth
    base = float(_value(inputs, g0, m0, w0, t0, min_spread))
    cases = {
        f"Revenue growth (+/-{growth_delta * 100:.1f}pp)": lambda s: (g0 + s * growth_delta, m0, w0, t0),
        f"FCF margin (+/-{margin_delta * 100:.1f}pp)": lambda s: (g0, m0 + s * margin_delta, w0, t0),
        f"WACC (+/-{wacc_delta * 100:.1f}pp)": lambda s: (g0, m0, w0 - s * wacc_delta, t0),  # lower WACC = "up"
        f"Terminal growth (+/-{tg_delta * 100:.1f}pp)": lambda s: (g0, m0, w0, t0 + s * tg_delta),
    }
    rows = []
    for name, f in cases.items():
        low = float(_value(inputs, *f(-1), min_spread))
        high = float(_value(inputs, *f(+1), min_spread))
        rows.append({"Driver": name, "Downside case": low, "Upside case": high, "Swing": abs(high - low),
                     "Base": base})
    return pd.DataFrame(rows).sort_values("Swing", ascending=False).reset_index(drop=True)


def simulation_driver_importance(mc: MonteCarloResult) -> pd.DataFrame:
    """Rank correlation (Spearman) between each simulated input and the simulated value.

    A larger absolute value means that input explains more of the simulated variation.
    Inputs held constant (e.g. margin when its scale is 0) are omitted.
    """
    d = mc.draws
    ranks = d[["growth_shift", "margin_shift", "wacc", "terminal_growth", "value_per_share"]].rank()
    labels = {
        "growth_shift": "Revenue growth shift",
        "margin_shift": "FCF margin shift",
        "wacc": "WACC",
        "terminal_growth": "Terminal growth",
    }
    rows = []
    for col, label in labels.items():
        if d[col].nunique() < 2:
            continue
        rows.append({"Driver": label, "Rank correlation": float(np.corrcoef(ranks[col], ranks["value_per_share"])[0, 1])})
    out = pd.DataFrame(rows)
    return out.reindex(out["Rank correlation"].abs().sort_values(ascending=False).index).reset_index(drop=True)
