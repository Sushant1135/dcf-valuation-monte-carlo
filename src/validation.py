"""Input validation for DCF assumptions and CSV company data.

Two layers:

* :func:`validate_inputs` checks one fully-built ``DCFInputs`` object and either
  raises :class:`ValidationError` (hard errors) or returns a list of soft warnings.
* :func:`parse_company_csv` reads a CSV of one-company-per-row data, validates every
  row independently (missing values, wrong data types, negative or impossible
  assumptions, zero shares, WACC <= g, inconsistent units) and returns the rows that
  are valid together with an issue log for the rows that are not.
"""
from __future__ import annotations

import math
from dataclasses import dataclass
from numbers import Real
from typing import TYPE_CHECKING, Iterable

import pandas as pd

if TYPE_CHECKING:  # pragma: no cover
    from .dcf_model import DCFInputs

# Smallest allowed gap between WACC and terminal growth (absolute, e.g. 0.005 = 0.5pp).
# The Gordon Growth formula divides by (WACC - g); a tiny gap gives absurd values.
MIN_SPREAD = 0.005
SPREAD_TOL = 1e-9  # floating-point tolerance when comparing WACC - g with the minimum spread

N_FORECAST_YEARS = 5

# Multiplier that converts a stated unit into millions.
UNIT_TO_MILLIONS = {"units": 1e-6, "thousands": 1e-3, "millions": 1.0, "billions": 1e3}

REQUIRED_COLUMNS = (
    ["company", "ticker", "currency", "units", "revenue_t0"]
    + [f"growth_y{i}" for i in range(1, N_FORECAST_YEARS + 1)]
    + ["wacc", "terminal_growth", "net_debt", "shares_outstanding", "market_price"]
)
# Margin may be given as one ``fcf_margin`` column or five ``fcf_margin_y{i}`` columns.
MARGIN_COLUMNS = [f"fcf_margin_y{i}" for i in range(1, N_FORECAST_YEARS + 1)]
OPTIONAL_COLUMNS = ["fcf_margin", "revenue_tm1", "revenue_tm2", "fcf_t0", "data_source"] + MARGIN_COLUMNS
NUMERIC_COLUMNS = (
    ["revenue_t0", "revenue_tm1", "revenue_tm2", "fcf_t0", "wacc", "terminal_growth",
     "net_debt", "shares_outstanding", "market_price", "fcf_margin"]
    + [f"growth_y{i}" for i in range(1, N_FORECAST_YEARS + 1)]
    + MARGIN_COLUMNS
)


class ValidationError(ValueError):
    """Raised when inputs are invalid. ``errors`` holds every problem found."""

    def __init__(self, errors: Iterable[str]):
        self.errors = list(errors)
        super().__init__("; ".join(self.errors))


def _is_number(x) -> bool:
    return isinstance(x, Real) and not isinstance(x, bool) and math.isfinite(float(x))


def validate_inputs(inputs: "DCFInputs", min_spread: float = MIN_SPREAD) -> list[str]:
    """Validate a ``DCFInputs`` object.

    Returns a list of non-fatal warnings. Raises :class:`ValidationError` listing all
    fatal problems if any are found.
    """
    errors: list[str] = []
    warnings: list[str] = []

    def num(name: str, value) -> bool:
        if not _is_number(value):
            errors.append(f"{name} must be a finite number (got {value!r}).")
            return False
        return True

    if not str(inputs.company).strip():
        errors.append("Company name must not be empty.")

    # --- scalar inputs ------------------------------------------------------------
    if num("Base revenue", inputs.base_revenue) and inputs.base_revenue <= 0:
        errors.append("Base revenue must be positive.")
    if num("Shares outstanding", inputs.shares_outstanding) and inputs.shares_outstanding <= 0:
        errors.append("Shares outstanding must be greater than zero.")
    if num("Market price", inputs.market_price) and inputs.market_price <= 0:
        errors.append("Current market price must be positive.")
    num("Net debt", inputs.net_debt)

    wacc_ok = num("WACC", inputs.wacc)
    g_ok = num("Terminal growth", inputs.terminal_growth)
    if wacc_ok:
        if inputs.wacc <= 0:
            errors.append("WACC must be positive.")
        elif inputs.wacc >= 0.5:
            errors.append(f"WACC of {inputs.wacc:.1%} is not plausible; enter it as a decimal (e.g. 0.09).")
        elif inputs.wacc < 0.03:
            warnings.append(f"WACC of {inputs.wacc:.1%} is unusually low.")
        elif inputs.wacc > 0.20:
            warnings.append(f"WACC of {inputs.wacc:.1%} is unusually high.")
    if g_ok:
        if inputs.terminal_growth < -0.05 or inputs.terminal_growth > 0.10:
            errors.append(
                f"Terminal growth of {inputs.terminal_growth:.1%} is outside the allowed range of -5% to 10%."
            )
        elif inputs.terminal_growth > 0.04:
            warnings.append(
                f"Terminal growth of {inputs.terminal_growth:.1%} exceeds typical long-run nominal GDP growth."
            )
    if wacc_ok and g_ok and inputs.wacc - inputs.terminal_growth < min_spread - SPREAD_TOL:
        errors.append(
            f"WACC ({inputs.wacc:.2%}) must exceed terminal growth ({inputs.terminal_growth:.2%}) "
            f"by at least {min_spread:.2%} for the Gordon Growth Model to be valid."
        )

    # --- per-year forecast assumptions -------------------------------------------
    n = N_FORECAST_YEARS
    growth = list(inputs.growth_rates)
    margins = list(inputs.fcf_margins)
    if len(growth) != n:
        errors.append(f"Exactly {n} annual growth rates are required (got {len(growth)}).")
    if len(margins) != n:
        errors.append(f"Exactly {n} annual FCF margins are required (got {len(margins)}).")
    for i, gr in enumerate(growth, start=1):
        if not _is_number(gr):
            errors.append(f"Growth rate for year {i} must be a finite number (got {gr!r}).")
        elif gr <= -1:
            errors.append(f"Growth rate for year {i} ({gr:.1%}) would make revenue zero or negative.")
        elif gr < -0.5 or gr > 1.0:
            warnings.append(f"Growth rate for year {i} ({gr:.1%}) is extreme.")
    for i, m in enumerate(margins, start=1):
        if not _is_number(m):
            errors.append(f"FCF margin for year {i} must be a finite number (got {m!r}).")
        elif m >= 1 or m <= -1:
            errors.append(f"FCF margin for year {i} ({m:.1%}) is outside the plausible range (-100%, 100%).")
        elif m < 0:
            warnings.append(f"FCF margin for year {i} is negative ({m:.1%}).")
    if margins and _is_number(margins[-1]) and margins[-1] <= 0:
        warnings.append("Terminal-year FCF margin is not positive, so terminal value will be zero or negative.")

    # --- unit consistency ---------------------------------------------------------
    if str(inputs.units).lower() != "millions":
        errors.append("Internal model units must be 'millions'; convert inputs with normalize_units first.")
    if all(_is_number(v) for v in (inputs.market_price, inputs.shares_outstanding, inputs.base_revenue)) \
            and inputs.base_revenue > 0 and inputs.shares_outstanding > 0 and inputs.market_price > 0:
        ratio = inputs.market_price * inputs.shares_outstanding / inputs.base_revenue
        if ratio < 0.05 or ratio > 50:
            warnings.append(
                f"Market cap / revenue is {ratio:.3g}x, which suggests revenue, shares and price may be "
                "in inconsistent units (e.g. shares in units but revenue in millions)."
            )
    if inputs.net_debt < 0 and _is_number(inputs.net_debt):
        warnings.append("Net debt is negative: the company holds net cash, which is added to equity value.")
    if errors:
        raise ValidationError(errors)
    return warnings


# ----------------------------------------------------------------------------------
# CSV handling
# ----------------------------------------------------------------------------------
@dataclass
class ParseResult:
    """Outcome of parsing a company CSV."""

    inputs: list  # list[DCFInputs]
    issues: pd.DataFrame  # columns: row, company, level, message

    @property
    def has_errors(self) -> bool:
        return bool((self.issues["level"] == "error").any()) if len(self.issues) else False


def _issue(rows: list, row: int, company: str, level: str, message: str) -> None:
    rows.append({"row": row, "company": company, "level": level, "message": message})


def parse_company_csv(source) -> ParseResult:
    """Read and validate a CSV (path, file-like object or DataFrame).

    Invalid rows are skipped and reported in ``issues``; valid rows become ``DCFInputs``.
    File-level problems (missing required columns, empty file) are reported as errors
    with ``row == 0`` and no inputs are returned.
    """
    from .dcf_model import DCFInputs  # local import avoids a circular dependency

    issues: list[dict] = []
    if isinstance(source, pd.DataFrame):
        df = source.copy()
    else:
        try:
            df = pd.read_csv(source, dtype=str, skipinitialspace=True)
        except Exception as exc:  # unreadable / empty / malformed CSV
            _issue(issues, 0, "", "error", f"Could not read CSV: {exc}")
            return ParseResult([], pd.DataFrame(issues))
    df.columns = [str(c).strip().lower() for c in df.columns]

    if df.empty:
        _issue(issues, 0, "", "error", "The CSV contains no data rows.")
        return ParseResult([], pd.DataFrame(issues))
    missing_cols = [c for c in REQUIRED_COLUMNS if c not in df.columns]
    if missing_cols:
        _issue(issues, 0, "", "error", f"Missing required column(s): {', '.join(missing_cols)}.")
        return ParseResult([], pd.DataFrame(issues))
    if "fcf_margin" not in df.columns and not all(c in df.columns for c in MARGIN_COLUMNS):
        _issue(issues, 0, "", "error",
               "Provide either 'fcf_margin' or all of fcf_margin_y1 ... fcf_margin_y5.")
        return ParseResult([], pd.DataFrame(issues))

    inputs: list = []
    seen: set[str] = set()
    for idx, raw in df.iterrows():
        row_no = int(idx) + 2  # +1 header, +1 for 1-based numbering as seen in a spreadsheet
        company = str(raw.get("company") or "").strip()
        label = company or f"row {row_no}"
        errs_before = sum(1 for i in issues if i["level"] == "error")

        if not company or company.lower() == "nan":
            _issue(issues, row_no, label, "error", "Missing company name.")
        elif company in seen:
            _issue(issues, row_no, label, "error", f"Duplicate company name '{company}'.")
        seen.add(company)

        # numeric coercion: distinguish blank (missing) from non-numeric (wrong type)
        values: dict[str, float | None] = {}
        for col in NUMERIC_COLUMNS:
            if col not in df.columns:
                values[col] = None
                continue
            cell = raw.get(col)
            if cell is None or (isinstance(cell, float) and math.isnan(cell)) or str(cell).strip() == "":
                values[col] = None
                continue
            try:
                values[col] = float(str(cell).replace(",", "").strip())
            except ValueError:
                values[col] = None
                _issue(issues, row_no, label, "error", f"Column '{col}' has non-numeric value {cell!r}.")
                continue
            if not math.isfinite(values[col]):
                _issue(issues, row_no, label, "error", f"Column '{col}' must be finite (got {cell!r}).")
                values[col] = None

        required_numeric = [c for c in REQUIRED_COLUMNS if c in NUMERIC_COLUMNS]
        for col in required_numeric:
            if values[col] is None and not any(
                i["row"] == row_no and f"'{col}'" in i["message"] for i in issues
            ):
                _issue(issues, row_no, label, "error", f"Missing value for required column '{col}'.")

        units = str(raw.get("units") or "").strip().lower()
        if units not in UNIT_TO_MILLIONS:
            _issue(issues, row_no, label, "error",
                   f"Unknown units '{units}'. Use one of: {', '.join(UNIT_TO_MILLIONS)}.")
        currency = str(raw.get("currency") or "").strip().upper()
        if not currency or currency == "NAN":
            _issue(issues, row_no, label, "error", "Missing currency code.")

        # margins: per-year columns take precedence, otherwise broadcast the single value
        margins: list[float | None]
        if all(values.get(c) is not None for c in MARGIN_COLUMNS):
            margins = [values[c] for c in MARGIN_COLUMNS]
        elif values.get("fcf_margin") is not None:
            margins = [values["fcf_margin"]] * N_FORECAST_YEARS
        else:
            margins = []
            _issue(issues, row_no, label, "error", "Missing FCF margin(s).")

        if sum(1 for i in issues if i["level"] == "error") > errs_before:
            continue  # row has hard data problems; skip further checks

        factor = UNIT_TO_MILLIONS[units]
        hist = tuple(
            values[c] * factor for c in ("revenue_tm2", "revenue_tm1", "revenue_t0") if values[c] is not None
        )
        candidate = DCFInputs(
            company=company,
            ticker=str(raw.get("ticker") or "").strip().upper(),
            base_revenue=values["revenue_t0"] * factor,
            growth_rates=tuple(values[f"growth_y{i}"] for i in range(1, N_FORECAST_YEARS + 1)),
            fcf_margins=tuple(margins),
            wacc=values["wacc"],
            terminal_growth=values["terminal_growth"],
            net_debt=values["net_debt"] * factor,
            shares_outstanding=values["shares_outstanding"] * factor,
            market_price=values["market_price"],
            currency=currency,
            units="millions",
            historical_revenue=hist,
            historical_fcf=None if values["fcf_t0"] is None else values["fcf_t0"] * factor,
            data_source=str(raw.get("data_source") or "").strip() if str(raw.get("data_source")) != "nan" else "",
        )
        try:
            for w in validate_inputs(candidate):
                _issue(issues, row_no, label, "warning", w)
            inputs.append(candidate)
        except ValidationError as exc:
            for e in exc.errors:
                _issue(issues, row_no, label, "error", e)

    return ParseResult(inputs, pd.DataFrame(issues, columns=["row", "company", "level", "message"]))
