import numpy as np
import pytest

from src.dcf_model import run_dcf
from src.financial_metrics import simulation_statistics
from src.monte_carlo import (
    DistributionSpec, MonteCarloConfig, SimulationError, run_monte_carlo,
)
from src.validation import ValidationError


def test_default_is_10000_simulations(varied_inputs):
    mc = run_monte_carlo(varied_inputs)
    assert mc.n_requested == 10_000 and mc.n_valid == 10_000 and mc.values.shape == (10_000,)


def test_reproducible_with_seed(varied_inputs):
    a = run_monte_carlo(varied_inputs, MonteCarloConfig(seed=7))
    b = run_monte_carlo(varied_inputs, MonteCarloConfig(seed=7))
    c = run_monte_carlo(varied_inputs, MonteCarloConfig(seed=8))
    np.testing.assert_array_equal(a.values, b.values)
    assert not np.array_equal(a.values, c.values)


def test_distribution_validity(varied_inputs):
    mc = run_monte_carlo(varied_inputs)
    d, cfg = mc.draws, mc.config
    assert np.isfinite(mc.values).all()
    assert (d["wacc"] - d["terminal_growth"] >= cfg.min_spread - 1e-12).all()   # WACC > g in every draw
    assert d["wacc"].between(cfg.wacc.lower, cfg.wacc.upper).all()
    assert d["terminal_growth"].between(cfg.terminal_growth.lower, cfg.terminal_growth.upper).all()
    assert d["growth_shift"].between(cfg.growth.lower, cfg.growth.upper).all()
    # sample moments match the specified distributions (large n, generous tolerance)
    assert d["wacc"].mean() == pytest.approx(varied_inputs.wacc, abs=5e-4)
    assert d["wacc"].std() == pytest.approx(0.01, rel=0.05)
    assert d["growth_shift"].mean() == pytest.approx(0.0, abs=1e-3)
    assert d["growth_shift"].std() == pytest.approx(0.02, rel=0.05)


def test_central_tendency_near_base_case(varied_inputs):
    base = run_dcf(varied_inputs).value_per_share
    s = simulation_statistics(run_monte_carlo(varied_inputs).values, varied_inputs.market_price)
    assert s["median"] == pytest.approx(base, rel=0.03)
    assert s["mean"] > s["median"]          # convexity in WACC gives right skew
    assert s["p5"] < s["p25"] < s["median"] < s["p75"] < s["p95"]


def test_zero_uncertainty_reproduces_base_case(varied_inputs):
    zero = DistributionSpec("normal", 0.0)
    cfg = MonteCarloConfig(n_simulations=50, growth=zero, wacc=zero, terminal_growth=zero, margin=zero)
    mc = run_monte_carlo(varied_inputs, cfg)
    np.testing.assert_allclose(mc.values, run_dcf(varied_inputs).value_per_share)


def test_constraint_enforced_even_when_spread_is_tight(hand_inputs):
    tight = hand_inputs.with_changes(wacc=0.05, terminal_growth=0.04)  # base spread 1pp
    cfg = MonteCarloConfig(n_simulations=5000, wacc=DistributionSpec("normal", 0.01, 0.04, 0.2),
                           terminal_growth=DistributionSpec("normal", 0.01, -0.01, 0.045), min_spread=0.005)
    mc = run_monte_carlo(tight, cfg)
    assert mc.n_valid == 5000 and mc.n_redrawn > 0
    assert (mc.draws["wacc"] - mc.draws["terminal_growth"] >= 0.005 - 1e-12).all()
    assert np.isfinite(mc.values).all()


@pytest.mark.parametrize("kind", ["normal", "triangular", "uniform"])
def test_all_distribution_kinds(varied_inputs, kind):
    spec = DistributionSpec(kind, 0.01, 0.04, 0.2)
    mc = run_monte_carlo(varied_inputs, MonteCarloConfig(n_simulations=2000, wacc=spec))
    w = mc.draws["wacc"]
    assert w.between(0.04, 0.2).all()
    if kind != "normal":
        assert w.between(varied_inputs.wacc - 0.01, varied_inputs.wacc + 0.01).all()


def test_invalid_config_and_inputs_fail_safely(varied_inputs):
    with pytest.raises(ValueError):
        DistributionSpec("lognormal", 0.01)
    with pytest.raises(ValueError):
        DistributionSpec("normal", -0.01)
    with pytest.raises(ValueError):
        MonteCarloConfig(n_simulations=0)
    with pytest.raises(ValidationError):
        run_monte_carlo(varied_inputs.with_changes(shares_outstanding=0), MonteCarloConfig(n_simulations=100))
    with pytest.raises(ValidationError):
        run_monte_carlo(varied_inputs.with_changes(terminal_growth=0.2), MonteCarloConfig(n_simulations=100))


def test_too_many_invalid_simulations_raises(varied_inputs):
    # The base case sits exactly on the minimum spread (20pp) and the bounds only allow draws that
    # are worse (WACC <= 20%, g >= 0%), so essentially every draw is invalid: fail loudly.
    inputs = varied_inputs.with_changes(wacc=0.2, terminal_growth=0.0)
    cfg = MonteCarloConfig(n_simulations=200, min_spread=0.2,
                           wacc=DistributionSpec("normal", 0.01, 0.04, 0.2),
                           terminal_growth=DistributionSpec("normal", 0.01, 0.0, 0.04))
    with pytest.raises(SimulationError):
        run_monte_carlo(inputs, cfg)


def test_statistics_definitions():
    v = np.arange(1, 101, dtype=float)
    s = simulation_statistics(v, market_price=50.5)
    assert s["mean"] == 50.5 and s["median"] == 50.5
    assert s["std"] == pytest.approx(np.std(v, ddof=1))
    assert s["p5"] == pytest.approx(np.percentile(v, 5)) and s["p95"] == pytest.approx(np.percentile(v, 95))
    assert s["prob_above_price"] == 0.5
    assert s["expected_upside_mean"] == pytest.approx(0.0)
    assert s["cv"] == pytest.approx(s["std"] / s["mean"])
    assert s["range_90"] == pytest.approx(s["p95"] - s["p5"])
    with pytest.raises(ValueError):
        simulation_statistics(np.array([np.nan]), 1.0)
