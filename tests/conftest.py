import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from src.dcf_model import DCFInputs  # noqa: E402


@pytest.fixture
def hand_inputs() -> DCFInputs:
    """Hand-checkable case: every year's PV of FCF is exactly 100 (see test_dcf_model)."""
    return DCFInputs(
        company="Hand Co", ticker="HAND", base_revenue=1000.0, growth_rates=0.10, fcf_margins=0.10,
        wacc=0.10, terminal_growth=0.02, net_debt=100.0, shares_outstanding=50.0, market_price=30.0,
    )


@pytest.fixture
def varied_inputs() -> DCFInputs:
    return DCFInputs(
        company="Varied Co", ticker="VAR", base_revenue=4200.0,
        growth_rates=[0.18, 0.16, 0.14, 0.12, 0.10], fcf_margins=[0.22, 0.24, 0.26, 0.27, 0.28],
        wacc=0.095, terminal_growth=0.03, net_debt=-600.0, shares_outstanding=310.0, market_price=84.0,
    )
