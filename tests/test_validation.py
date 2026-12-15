import io

import numpy as np
import pandas as pd
import pytest

from src.dcf_model import DCFInputs
from src.validation import ValidationError, parse_company_csv, validate_inputs

GOOD = (
    "company,ticker,currency,units,revenue_t0,growth_y1,growth_y2,growth_y3,growth_y4,growth_y5,fcf_margin,"
    "wacc,terminal_growth,net_debt,shares_outstanding,market_price\n"
)
ROW = "Alpha,ALP,USD,millions,1000,0.05,0.05,0.05,0.05,0.05,0.1,0.09,0.025,100,50,20\n"


def parse(text):
    return parse_company_csv(io.StringIO(text))


def errors(res):
    return res.issues[res.issues["level"] == "error"]["message"].tolist() if len(res.issues) else []


def base(**kw):
    d = dict(company="X", ticker="X", base_revenue=1000.0, growth_rates=0.05, fcf_margins=0.1, wacc=0.09,
             terminal_growth=0.02, net_debt=0.0, shares_outstanding=10.0, market_price=10.0)
    d.update(kw)
    return DCFInputs(**d)


def test_valid_inputs_pass():
    assert validate_inputs(base()) == []


@pytest.mark.parametrize("kw,fragment", [
    (dict(shares_outstanding=0.0), "greater than zero"),
    (dict(shares_outstanding=-5.0), "greater than zero"),
    (dict(base_revenue=-1.0), "Base revenue must be positive"),
    (dict(market_price=0.0), "market price must be positive"),
    (dict(wacc=-0.01), "WACC must be positive"),
    (dict(wacc=9.0), "not plausible"),
    (dict(wacc=0.02, terminal_growth=0.03), "must exceed terminal growth"),
    (dict(wacc=0.05, terminal_growth=0.05), "must exceed terminal growth"),
    (dict(wacc=0.05, terminal_growth=0.048), "must exceed terminal growth"),  # spread < 0.5pp
    (dict(terminal_growth=0.2), "outside the allowed range"),
    (dict(growth_rates=[-1.0, 0.1, 0.1, 0.1, 0.1]), "zero or negative"),
    (dict(fcf_margins=[0.1, 0.1, 0.1, 0.1, 1.5]), "plausible range"),
    (dict(growth_rates=[0.1, 0.1, 0.1]), "Exactly 5 annual growth"),
    (dict(net_debt=float("nan")), "finite number"),
    (dict(market_price="abc"), "finite number"),
    (dict(units="thousands"), "millions"),
    (dict(company="  "), "Company name"),
])
def test_invalid_inputs_raise(kw, fragment):
    with pytest.raises(ValidationError) as exc:
        validate_inputs(base(**kw))
    assert any(fragment.lower() in e.lower() for e in exc.value.errors), exc.value.errors


def test_all_errors_collected():
    with pytest.raises(ValidationError) as exc:
        validate_inputs(base(shares_outstanding=0, market_price=-1))
    assert len(exc.value.errors) >= 2


def test_warnings_for_soft_issues():
    w = validate_inputs(base(net_debt=-50.0, terminal_growth=0.045, wacc=0.09))
    assert any("net cash" in x for x in w) and any("exceeds typical" in x for x in w)
    w = validate_inputs(base(market_price=10_000.0))  # market cap / revenue = 100x
    assert any("inconsistent units" in x for x in w)


def test_csv_valid_row_and_unit_conversion():
    res = parse(GOOD + ROW)
    assert not res.has_errors and len(res.inputs) == 1
    inp = res.inputs[0]
    assert inp.base_revenue == 1000 and inp.fcf_margins == (0.1,) * 5

    b = parse(GOOD + "Beta,BET,USD,billions,2,0.05,0.05,0.05,0.05,0.05,0.1,0.09,0.025,0.5,0.1,20\n").inputs[0]
    assert b.base_revenue == pytest.approx(2000) and b.net_debt == pytest.approx(500)
    assert b.shares_outstanding == pytest.approx(100)


def test_csv_missing_value_and_wrong_type_and_bad_rows_isolated():
    text = (GOOD + ROW
            + "NoWacc,NW,USD,millions,1000,0.05,0.05,0.05,0.05,0.05,0.1,,0.025,100,50,20\n"
            + "BadType,BT,USD,millions,abc,0.05,0.05,0.05,0.05,0.05,0.1,0.09,0.025,100,50,20\n"
            + "ZeroSh,ZS,USD,millions,1000,0.05,0.05,0.05,0.05,0.05,0.1,0.09,0.025,100,0,20\n"
            + "BadSpread,BS,USD,millions,1000,0.05,0.05,0.05,0.05,0.05,0.1,0.03,0.04,100,50,20\n"
            + "BadUnits,BU,USD,lakhs,1000,0.05,0.05,0.05,0.05,0.05,0.1,0.09,0.025,100,50,20\n")
    res = parse(text)
    assert [i.company for i in res.inputs] == ["Alpha"]  # only the good row survives
    msgs = " | ".join(errors(res))
    assert "Missing value for required column 'wacc'" in msgs
    assert "non-numeric" in msgs
    assert "greater than zero" in msgs
    assert "must exceed terminal growth" in msgs
    assert "Unknown units" in msgs
    assert set(res.issues[res.issues["level"] == "error"]["row"]) == {3, 4, 5, 6, 7}


def test_csv_file_level_errors():
    assert "Missing required column" in errors(parse("company,ticker\nA,B\n"))[0]
    assert "no data rows" in errors(parse(GOOD))[0]
    res = parse_company_csv(io.StringIO(""))
    assert res.has_errors and not res.inputs
    no_margin = GOOD.replace("fcf_margin,", "") + ROW.replace("0.1,0.09", "0.09")
    assert "fcf_margin" in errors(parse(no_margin))[0]


def test_csv_duplicate_company_and_per_year_margins():
    res = parse(GOOD + ROW + ROW)
    assert len(res.inputs) == 1 and any("Duplicate" in e for e in errors(res))
    per_year = ("company,ticker,currency,units,revenue_t0,growth_y1,growth_y2,growth_y3,growth_y4,growth_y5,"
                "fcf_margin_y1,fcf_margin_y2,fcf_margin_y3,fcf_margin_y4,fcf_margin_y5,wacc,terminal_growth,"
                "net_debt,shares_outstanding,market_price\n"
                "P,P,USD,millions,1000,0.05,0.05,0.05,0.05,0.05,0.1,0.11,0.12,0.13,0.14,0.09,0.025,100,50,20\n")
    assert parse(per_year).inputs[0].fcf_margins == (0.1, 0.11, 0.12, 0.13, 0.14)


def test_csv_accepts_dataframe_and_thousands_separators():
    df = pd.read_csv(io.StringIO(GOOD + ROW.replace("1000,", '"1,000",')), dtype=str)
    assert parse_company_csv(df).inputs[0].base_revenue == 1000


def test_shipped_sample_files_are_valid():
    from pathlib import Path
    root = Path(__file__).resolve().parents[1] / "data" / "sample_companies"
    res = parse_company_csv(root / "sample_companies.csv")
    assert not res.has_errors and len(res.inputs) >= 3
    assert all("ILLUSTRATIVE" in i.data_source for i in res.inputs)
    assert not parse_company_csv(root / "upload_template.csv").has_errors
