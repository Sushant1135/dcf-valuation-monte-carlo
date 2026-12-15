"""One-call analysis pipeline shared by the dashboard, the batch CLI and the tests."""
from __future__ import annotations

from dataclasses import dataclass
from typing import Mapping, Sequence

import pandas as pd

from .dcf_model import DCFInputs, DCFResult, run_dcf
from .financial_metrics import simulation_statistics
from .monte_carlo import MonteCarloConfig, MonteCarloResult, run_monte_carlo
from .reporting import Section, build_report, collect_export_tables
from .sensitivity import (
    DEFAULT_SCENARIOS, Scenario, growth_vs_wacc, margin_vs_wacc, scenario_analysis,
    simulation_driver_importance, tornado, wacc_vs_terminal_growth,
)


@dataclass(frozen=True)
class Analysis:
    """Everything computed for one company."""

    result: DCFResult
    mc: MonteCarloResult
    stats: Mapping[str, float]
    scenarios: pd.DataFrame
    tornado: pd.DataFrame
    drivers: pd.DataFrame
    wacc_g: pd.DataFrame
    growth_wacc: pd.DataFrame
    margin_wacc: pd.DataFrame

    def report(self) -> list[Section]:
        return build_report(self.result, self.mc, self.stats, self.scenarios, self.tornado,
                            self.wacc_g, self.growth_wacc, self.margin_wacc)

    def export_tables(self) -> dict[str, pd.DataFrame]:
        return collect_export_tables(self.result, self.mc, self.stats, self.scenarios, self.tornado,
                                     self.wacc_g, self.growth_wacc, self.margin_wacc)


def analyze(
    inputs: DCFInputs,
    config: MonteCarloConfig | None = None,
    scenarios: Sequence[Scenario] = DEFAULT_SCENARIOS,
) -> Analysis:
    config = config or MonteCarloConfig()
    result = run_dcf(inputs)
    mc = run_monte_carlo(inputs, config)
    return Analysis(
        result=result,
        mc=mc,
        stats=simulation_statistics(mc.values, inputs.market_price),
        scenarios=scenario_analysis(inputs, scenarios, config.min_spread),
        tornado=tornado(inputs, min_spread=config.min_spread),
        drivers=simulation_driver_importance(mc),
        wacc_g=wacc_vs_terminal_growth(inputs, min_spread=config.min_spread),
        growth_wacc=growth_vs_wacc(inputs, min_spread=config.min_spread),
        margin_wacc=margin_vs_wacc(inputs, min_spread=config.min_spread),
    )
