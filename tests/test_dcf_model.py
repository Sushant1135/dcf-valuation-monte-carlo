import math

import numpy as np
import pytest

from src.dcf_model import DCFInputs, run_dcf, terminal_value, value_per_share_vec
from src.validation import ValidationError


def test_hand_verified_example(hand_inputs):
    # Revenue_t = 1000*1.1^t, FCF_t = 0.1*Revenue_t = 100*1.1^t, so PV(FCF_t) = 100 for every t.
    r = run_dcf(hand_inputs)
    assert r.projections["FCF"].tolist() == pytest.approx([110, 121, 133.1, 146.41, 161.051])
    assert r.projections["PV of FCF"].tolist() == pytest.approx([100] * 5)
    assert r.pv_fcf == pytest.approx(500.0)
    # TV = 161.051 * 1.02 / 0.08 = 2053.40025 ; PV(TV) = TV / 1.1^5 = 1275 exactly
    assert r.terminal_value == pytest.approx(2053.40025)
    assert r.pv_terminal_value == pytest.approx(1275.0)
    assert r.enterprise_value == pytest.approx(1775.0)
    assert r.equity_value == pytest.approx(1675.0)
    assert r.value_per_share == pytest.approx(33.5)
    assert r.terminal_value_share_of_ev == pytest.approx(1275 / 1775)


def test_discount_factors(hand_inputs):
    r = run_dcf(hand_inputs)
    expected = [1 / 1.1 ** t for t in range(1, 6)]
    assert r.projections["Discount Factor"].tolist() == pytest.approx(expected)


def test_terminal_value_function():
    assert terminal_value(100.0, 0.10, 0.02) == pytest.approx(100 * 1.02 / 0.08)
    with pytest.raises(ValueError):
        terminal_value(100.0, 0.05, 0.05)
    with pytest.raises(ValueError):
        terminal_value(100.0, 0.04, 0.05)


def test_equity_bridge_net_debt_and_net_cash(hand_inputs):
    debt = run_dcf(hand_inputs)
    cash = run_dcf(hand_inputs.with_changes(net_debt=-100.0))
    assert debt.equity_value == pytest.approx(debt.enterprise_value - 100)
    assert cash.equity_value == pytest.approx(cash.enterprise_value + 100)  # net cash is added
    assert cash.value_per_share - debt.value_per_share == pytest.approx(200 / 50)
    assert any("net cash" in w.lower() for w in cash.warnings)


def test_per_year_assumptions_are_used(varied_inputs):
    r = run_dcf(varied_inputs)
    rev = 4200 * np.cumprod([1.18, 1.16, 1.14, 1.12, 1.10])
    assert r.projections["Revenue"].tolist() == pytest.approx(rev.tolist())
    assert r.projections["FCF"].tolist() == pytest.approx((rev * [0.22, 0.24, 0.26, 0.27, 0.28]).tolist())


def test_vectorised_matches_scalar(varied_inputs):
    r = run_dcf(varied_inputs)
    v = value_per_share_vec(4200.0, list(varied_inputs.growth_rates), list(varied_inputs.fcf_margins),
                            0.095, 0.03, -600.0, 310.0)
    assert float(v) == pytest.approx(r.value_per_share)


def test_vectorised_nan_when_wacc_not_above_g():
    v = value_per_share_vec(100.0, np.full(5, 0.05), np.full(5, 0.1), np.array([0.03, 0.05, 0.08]), 0.05, 0.0, 10.0)
    assert np.isnan(v[0]) and np.isnan(v[1]) and np.isfinite(v[2])


def test_wacc_must_exceed_growth(hand_inputs):
    with pytest.raises(ValidationError):
        run_dcf(hand_inputs.with_changes(terminal_growth=0.10))
    with pytest.raises(ValidationError):
        run_dcf(hand_inputs.with_changes(terminal_growth=0.12))


def test_zero_shares_rejected(hand_inputs):
    with pytest.raises(ValidationError, match="greater than zero"):
        run_dcf(hand_inputs.with_changes(shares_outstanding=0.0))


def test_negative_equity_is_reported(hand_inputs):
    r = run_dcf(hand_inputs.with_changes(net_debt=5000.0))
    assert r.equity_value < 0 and r.value_per_share < 0
    assert any("not positive" in w for w in r.warnings)


def test_value_decreases_with_wacc_and_increases_with_growth(varied_inputs):
    base = run_dcf(varied_inputs).value_per_share
    assert run_dcf(varied_inputs.with_changes(wacc=0.105)).value_per_share < base
    assert run_dcf(varied_inputs.with_changes(terminal_growth=0.035)).value_per_share > base
    assert run_dcf(varied_inputs.with_changes(growth_rates=[0.2] * 5)).value_per_share > base


def test_scalar_assumptions_broadcast(hand_inputs):
    assert len(hand_inputs.growth_rates) == 5 and len(hand_inputs.fcf_margins) == 5
    assert math.isclose(sum(hand_inputs.growth_rates), 0.5)
