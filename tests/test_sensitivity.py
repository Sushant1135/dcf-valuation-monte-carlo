import numpy as np
import pytest

from src.dcf_model import run_dcf
from src.sensitivity import (
    Scenario, growth_vs_wacc, margin_vs_wacc, scenario_analysis, tornado, wacc_vs_terminal_growth,
)


def test_base_cell_equals_dcf(varied_inputs):
    base = run_dcf(varied_inputs).value_per_share
    t = wacc_vs_terminal_growth(varied_inputs)
    assert t.loc[0.03, 0.095] == pytest.approx(base)
    assert growth_vs_wacc(varied_inputs).iloc[2][0.095] == pytest.approx(base)
    assert margin_vs_wacc(varied_inputs).iloc[2][0.095] == pytest.approx(base)


def test_monotonic_directions(varied_inputs):
    t = wacc_vs_terminal_growth(varied_inputs)
    assert (t.diff(axis=1).iloc[:, 1:] < 0).all().all()   # value falls as WACC rises
    assert (t.diff(axis=0).iloc[1:, :] > 0).all().all()   # value rises with terminal growth
    assert (growth_vs_wacc(varied_inputs).diff(axis=0).iloc[1:] > 0).all().all()
    assert (margin_vs_wacc(varied_inputs).diff(axis=0).iloc[1:] > 0).all().all()


def test_invalid_combinations_excluded(hand_inputs):
    # rows = terminal growth, columns = WACC
    t = wacc_vs_terminal_growth(hand_inputs, waccs=[0.03, 0.04, 0.05, 0.08], growths=[0.02, 0.03, 0.04])
    assert np.isnan(t.loc[0.03, 0.03]) and np.isnan(t.loc[0.04, 0.04])   # WACC == g
    assert np.isnan(t.loc[0.04, 0.03])                                   # WACC < g
    assert np.isfinite(t.loc[0.04, 0.05])   # spread 1pp >= 0.5pp minimum
    assert np.isfinite(t.loc[0.02, 0.08])


def test_exact_minimum_spread_rule(hand_inputs):
    t = wacc_vs_terminal_growth(hand_inputs, waccs=[0.045, 0.0449], growths=[0.04])
    assert np.isfinite(t.loc[0.04, 0.045])      # spread exactly 0.5pp allowed
    assert np.isnan(t.loc[0.04, 0.0449])


def test_negative_margin_rows_excluded(hand_inputs):
    m = margin_vs_wacc(hand_inputs, margin_shifts=[-0.12, -0.05, 0.0])  # base margin 10%
    assert m.iloc[0].isna().all()
    assert m.iloc[1].notna().all()


def test_scenarios_ordering_and_base(varied_inputs):
    sc = scenario_analysis(varied_inputs)
    assert list(sc.index) == ["Bear", "Base", "Bull"]
    assert sc.loc["Base", "Value per share"] == pytest.approx(run_dcf(varied_inputs).value_per_share)
    assert sc.loc["Bear", "Value per share"] < sc.loc["Base", "Value per share"] < sc.loc["Bull", "Value per share"]
    assert sc.loc["Base", "vs. market price"] == pytest.approx(sc.loc["Base", "Value per share"] / 84 - 1)


def test_invalid_scenario_is_nan(hand_inputs):
    sc = scenario_analysis(hand_inputs, [Scenario("Broken", terminal_growth_shift=0.08)])
    assert np.isnan(sc.loc["Broken", "Value per share"])


def test_tornado_sorted_and_consistent(varied_inputs):
    t = tornado(varied_inputs)
    assert t["Swing"].is_monotonic_decreasing and len(t) == 4
    assert (t["Upside case"] > t["Base"]).all() and (t["Downside case"] < t["Base"]).all()
    wacc_row = t[t["Driver"].str.startswith("WACC")].iloc[0]
    assert wacc_row["Upside case"] == pytest.approx(run_dcf(varied_inputs.with_changes(wacc=0.085)).value_per_share)
