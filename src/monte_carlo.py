"""Vectorised Monte Carlo simulation of intrinsic value per share.

Uncertain parameters (all sampled *around the base-case assumptions*):

==================  ===========================================================  =================
Parameter           Meaning                                                      Default dist.
==================  ===========================================================  =================
``growth``          additive shift (in absolute growth points, e.g. 0.02 = +2pp)  Normal(0, 2.0pp)
                    applied to every one of the five yearly growth rates
``wacc``            discount rate                                                 Normal(base, 1.0pp)
``terminal_growth`` perpetual growth rate                                         Normal(base, 0.5pp)
``margin``          additive shift to every yearly FCF margin                     Normal(0, 0.0pp) (off)
==================  ===========================================================  =================

Each parameter can use a ``normal``, ``triangular`` or ``uniform`` distribution
(:class:`DistributionSpec`) and is hard-bounded so that economically impossible values
are never drawn. Draws are made independently, then *jointly* filtered so that
``WACC - g >= min_spread`` in every simulation: invalid pairs are re-drawn until the
constraint holds, so every reported simulation is a valid Gordon Growth scenario.

Results are simulated estimates under stated assumptions, **not** forecasts of market prices
or returns.
"""
from __future__ import annotations

from dataclasses import dataclass, field, replace
from typing import Optional

import numpy as np
import pandas as pd

from .dcf_model import DCFInputs, value_per_share_vec
from .validation import MIN_SPREAD, SPREAD_TOL, ValidationError, validate_inputs

MAX_REDRAW_ROUNDS = 200
_KINDS = ("normal", "triangular", "uniform")


class SimulationError(RuntimeError):
    """Raised when a simulation cannot produce enough valid scenarios."""


@dataclass(frozen=True)
class DistributionSpec:
    """Distribution of one uncertain parameter around its centre.

    * ``normal``      : N(centre, scale)  -- ``scale`` is the standard deviation
    * ``triangular``  : Triangular(centre - scale, centre, centre + scale)
    * ``uniform``     : U(centre - scale, centre + scale)

    ``lower`` / ``upper`` are hard bounds on the *final parameter value*; draws outside are
    rejected and re-drawn (truncation). The bounds are always widened to contain the
    centre so the base case is always feasible. ``scale = 0`` collapses to a constant.
    """

    kind: str = "normal"
    scale: float = 0.01
    lower: float = -np.inf
    upper: float = np.inf

    def __post_init__(self) -> None:
        if self.kind not in _KINDS:
            raise ValueError(f"Unknown distribution '{self.kind}'. Choose from {_KINDS}.")
        if not np.isfinite(self.scale) or self.scale < 0:
            raise ValueError("Distribution scale must be a finite, non-negative number.")
        if self.lower > self.upper:
            raise ValueError("Distribution lower bound exceeds upper bound.")


@dataclass(frozen=True)
class MonteCarloConfig:
    """Simulation settings. Defaults are documented assumptions, not universal truths."""

    n_simulations: int = 10_000
    seed: Optional[int] = 42
    growth: DistributionSpec = DistributionSpec("normal", 0.02, -0.10, 0.10)
    wacc: DistributionSpec = DistributionSpec("normal", 0.01, 0.04, 0.20)
    terminal_growth: DistributionSpec = DistributionSpec("normal", 0.005, -0.01, 0.04)
    margin: DistributionSpec = DistributionSpec("normal", 0.0, -0.05, 0.05)
    min_spread: float = MIN_SPREAD

    def __post_init__(self) -> None:
        if not isinstance(self.n_simulations, (int, np.integer)) or self.n_simulations < 1:
            raise ValueError("n_simulations must be a positive integer.")
        if self.min_spread <= 0:
            raise ValueError("min_spread must be positive.")


@dataclass(frozen=True)
class MonteCarloResult:
    """Simulated valuations and the parameter draws that produced them."""

    values: np.ndarray  # intrinsic value per share, one per valid simulation
    draws: pd.DataFrame  # parameter draws + value_per_share, aligned with ``values``
    config: MonteCarloConfig
    n_requested: int
    n_valid: int
    n_redrawn: int  # number of draws replaced to satisfy bounds / WACC > g
    notes: tuple[str, ...] = ()


def _draw(rng: np.random.Generator, spec: DistributionSpec, centre: float, size: int) -> np.ndarray:
    """Draw ``size`` values from ``spec`` around ``centre`` with hard truncation."""
    if spec.scale == 0:
        return np.full(size, centre, dtype=float)
    lo, hi = min(spec.lower, centre), max(spec.upper, centre)
    out = np.empty(size, dtype=float)
    pending = np.arange(size)
    for _ in range(MAX_REDRAW_ROUNDS):
        m = pending.size
        if spec.kind == "normal":
            x = rng.normal(centre, spec.scale, m)
        elif spec.kind == "triangular":
            x = rng.triangular(centre - spec.scale, centre, centre + spec.scale, m)
        else:
            x = rng.uniform(centre - spec.scale, centre + spec.scale, m)
        ok = (x >= lo) & (x <= hi)
        out[pending[ok]] = x[ok]
        pending = pending[~ok]
        if pending.size == 0:
            return out
    out[pending] = np.clip(centre, lo, hi)  # pathological spec: fall back to the centre
    return out


def run_monte_carlo(inputs: DCFInputs, config: MonteCarloConfig | None = None) -> MonteCarloResult:
    """Simulate intrinsic value per share.

    Raises ``ValidationError`` if the base-case inputs are invalid and ``SimulationError``
    if fewer than 90% of the requested simulations produce a finite valuation.
    """
    config = config or MonteCarloConfig()
    validate_inputs(inputs, min_spread=config.min_spread)  # fail fast on bad inputs
    rng = np.random.default_rng(config.seed)
    n = int(config.n_simulations)
    notes: list[str] = []

    base_growth = np.asarray(inputs.growth_rates, dtype=float)
    base_margin = np.asarray(inputs.fcf_margins, dtype=float)

    growth_shift = _draw(rng, config.growth, 0.0, n)
    margin_shift = _draw(rng, config.margin, 0.0, n)
    wacc = _draw(rng, config.wacc, inputs.wacc, n)
    tg = _draw(rng, config.terminal_growth, inputs.terminal_growth, n)

    # Joint constraint: re-draw (wacc, g) pairs until WACC - g >= min_spread everywhere.
    redrawn = 0
    bad = np.flatnonzero(wacc - tg < config.min_spread - SPREAD_TOL)
    rounds = 0
    while bad.size and rounds < MAX_REDRAW_ROUNDS:
        redrawn += bad.size
        wacc[bad] = _draw(rng, config.wacc, inputs.wacc, bad.size)
        tg[bad] = _draw(rng, config.terminal_growth, inputs.terminal_growth, bad.size)
        bad = np.flatnonzero(wacc - tg < config.min_spread - SPREAD_TOL)
        rounds += 1
    if bad.size:
        notes.append(f"{bad.size} simulations could not satisfy WACC - g >= {config.min_spread:.2%} and were dropped.")

    growth = base_growth[None, :] + growth_shift[:, None]
    margin = base_margin[None, :] + margin_shift[:, None]
    # Revenue must stay positive: growth of -100% or worse is impossible.
    growth = np.maximum(growth, -0.95)

    values = value_per_share_vec(
        inputs.base_revenue, growth, margin, wacc, tg, inputs.net_debt, inputs.shares_outstanding
    )
    keep = np.isfinite(values) & (wacc - tg >= config.min_spread - SPREAD_TOL)
    n_valid = int(keep.sum())
    if n_valid < 0.9 * n:
        raise SimulationError(
            f"Only {n_valid} of {n} simulations produced a valid valuation; check the distribution settings."
        )
    if n_valid < n:
        notes.append(f"{n - n_valid} of {n} simulations were invalid and excluded from the statistics.")

    draws = pd.DataFrame(
        {
            "growth_shift": growth_shift,
            "avg_growth": growth.mean(axis=1),
            "margin_shift": margin_shift,
            "avg_margin": margin.mean(axis=1),
            "wacc": wacc,
            "terminal_growth": tg,
            "value_per_share": values,
        }
    )[keep].reset_index(drop=True)
    return MonteCarloResult(
        values=draws["value_per_share"].to_numpy(),
        draws=draws,
        config=config,
        n_requested=n,
        n_valid=n_valid,
        n_redrawn=redrawn,
        notes=tuple(notes),
    )
