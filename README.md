# DCF Valuation with Monte Carlo Simulation

An interactive financial analytics project that estimates the **intrinsic value per share** of a company with a
five-year discounted cash flow (DCF) model and quantifies the uncertainty around that estimate with **10,000+
reproducible Monte Carlo simulations** of growth, WACC and terminal growth. It ships with a Streamlit dashboard,
sensitivity analysis, a decision-oriented report (PDF / Markdown / CSV), input validation, a batch CSV workflow and a
pytest suite.

> **Educational project.** Sample companies are **fictional and illustrative**. Nothing here is investment advice, and
> simulated probabilities are *not* predictions of market prices or returns.

![Executive Summary](assets/dashboard_screenshots/executive_summary.png)

*All screenshots in this README were captured from the running Streamlit app (`scripts/capture_screenshots.py`).*

---

## 1. Business problem

A share price is an opinion; a DCF turns assumptions about cash generation into an explicit value. But a single-point DCF
hides how fragile it is: small changes in WACC or growth move the answer a lot, and most of the value usually sits in the
terminal value. Analysts therefore need (a) a transparent base-case valuation and (b) a view of the *range* of
valuations implied by reasonable uncertainty in the inputs.

## 2. Objectives

- Build a mathematically correct, modular DCF engine (5-year FCF, WACC, Gordon Growth terminal value, EV, equity, per-share).
- Quantify valuation uncertainty with vectorised Monte Carlo simulation (>= 10,000 runs, seeded, constraint-safe).
- Show which assumptions matter via two-way sensitivity tables, heatmaps, bear/base/bull scenarios and driver ranking.
- Report every metric with a definition, formula, unit and interpretation, and label it *assumption*, *calculated* or *simulated*.
- Validate inputs (missing values, wrong types, negatives, zero shares, WACC <= g, inconsistent units) and fail safely.

## 3. Financial modelling methodology

Cash flows arrive at the end of each forecast year *t = 1..5*; all money is held in **millions** of the reporting currency.

| Step | Formula |
|---|---|
| Revenue | `Revenue_t = Revenue_(t-1) x (1 + growth_t)` (growth can differ every year; `Revenue_0` is historical) |
| Free cash flow | `FCF_t = Revenue_t x FCF margin_t` (margin can differ every year) |
| PV of forecast FCF | `PV(FCF_t) = FCF_t / (1 + WACC)^t` |
| Terminal value (Gordon Growth) | `TV = FCF_5 x (1 + g) / (WACC - g)`, requires `WACC > g` |
| PV of terminal value | `PV(TV) = TV / (1 + WACC)^5` |
| Enterprise value | `EV = sum PV(FCF_t) + PV(TV)` |
| Equity value | `Equity = EV - Net debt` (negative net debt = net cash, which is *added*) |
| Intrinsic value per share | `Equity / Shares outstanding` |

Historical inputs (base revenue, base FCF, net debt, shares, market price) are kept separate from forecast assumptions
(growth, margins, WACC, g) in the model, the dashboard and the report. The hand-checkable unit test uses 10% growth,
10% margin, 10% WACC, 2% g: every PV(FCF_t) is exactly 100, PV(TV) = 1,275, EV = 1,775, and with net debt 100 and 50
shares the value is 33.50 per share.

## 4. Monte Carlo methodology

Each simulation draws a full set of uncertain inputs around the base case and re-values the company. All 10,000 runs are
computed in one NumPy broadcast (no Python loop over simulations).

| Parameter | Default distribution (centre, scale) | Hard bounds |
|---|---|---|
| Revenue growth: additive shift applied to all 5 yearly rates | Normal(0, 2.0pp) | -10pp to +10pp |
| WACC | Normal(base WACC, 1.0pp) | 4% to 20% |
| Terminal growth | Normal(base g, 0.5pp) | -1% to 4% |
| FCF margin: additive shift (off by default) | Normal(0, 0.0pp) | -5pp to +5pp |

- Normal, triangular and uniform families are selectable; scale = std. dev. (normal) or half-width (others).
- Out-of-bound draws are rejected and re-drawn (truncation), and `(WACC, g)` pairs are re-drawn until `WACC - g >= 0.5pp`, so
  every reported simulation is a valid Gordon Growth scenario. Growth is floored so revenue stays positive.
- `numpy.random.default_rng(seed)` makes runs reproducible (default seed 42). A run with fewer than 90% valid simulations
  raises `SimulationError` instead of returning misleading statistics.
- **Assumptions are independent draws with analyst-chosen scales, not fitted to data.** Results describe the valuation
  distribution under those assumptions only.

## 5. Financial metrics and interpretation

| Metric | Definition / formula | Interpretation |
|---|---|---|
| Intrinsic value per share | `(EV - net debt) / shares` | Value if base-case assumptions hold |
| Expected upside/downside | `value / price - 1` | Positive: model value above market price |
| Margin of safety | `(value - price) / value` | Cushion between price and modelled value (undefined if value <= 0) |
| Enterprise / equity value | see section 3 | Operating value / value to shareholders |
| Terminal value contribution | `PV(TV) / EV` | Above ~75% means the answer rests mostly on long-run assumptions |
| Median, 5th, 25th, 75th, 95th percentile | percentiles of simulated values | Central estimate and downside/upside scenarios |
| Mean, standard deviation | simulated sample moments (ddof = 1) | Mean exceeds median when the distribution is right-skewed |
| Coefficient of variation | `std / mean` | Unit-free uncertainty; compare across companies |
| Valuation range | `P95 - P5` | Width of the central 90% interval |
| Probability of undervaluation | `share of simulations with value > price` | A *model frequency under stated assumptions*, not a probability the stock will rise |

Every metric carries a tooltip (definition, formula, unit, meaning) in the dashboard and is typed as
*Assumption / Calculated / Simulated* in the summary table and the report.

## 6. Sensitivity analysis methodology

All grids are built around the base case (WACC +/-2pp in 1pp steps, terminal growth +/-1pp in 0.5pp steps, growth and
margin shifts of -4pp to +4pp in 2pp steps) using the same vectorised valuation function as the simulation.

1. **WACC vs terminal growth** table and heatmap.
2. **Average revenue growth vs WACC**.
3. **Average FCF margin vs WACC**.
4. **Bear / base / bull** scenarios. Bear: growth -3pp, margin -2pp, WACC +1pp, g -0.5pp. Bull is the mirror image.
5. **Driver ranking:** a one-at-a-time tornado (growth +/-2pp, margin +/-2pp, WACC +/-1pp, g +/-0.5pp) and the Spearman rank
   correlation between each sampled input and simulated value.

Invalid combinations (WACC less than 0.5pp above g, or a non-positive FCF margin) are blank, never plotted. Heatmap colour is
centred on the market price (teal above, red below) and the base case is outlined.

## 7. Dashboard

Run it, then use the sidebar to navigate. The sidebar also holds the data source (samples / CSV upload / manual entry), every
forecast assumption and the Monte Carlo settings; changing anything recomputes the whole model.

![DCF Valuation Model](assets/dashboard_screenshots/dcf_valuation.png)

![Monte Carlo Analysis](assets/dashboard_screenshots/monte_carlo.png)

![Sensitivity Analysis](assets/dashboard_screenshots/sensitivity_analysis.png)

![Sensitivity: scenarios and drivers](assets/dashboard_screenshots/sensitivity_scenarios.png)

![Financial Reporting](assets/dashboard_screenshots/financial_reporting.png)

The Financial Reporting page exports the report as **PDF** and **Markdown**, the summary as **CSV**, and all underlying tables
(including every simulated draw) as a **ZIP of CSVs**.

## 8. Tech stack

Python 3.10+, NumPy (vectorised simulation), pandas (tables, CSV I/O), Plotly (interactive charts), Matplotlib + Seaborn
(static PDF figures), Streamlit (dashboard), ReportLab (PDF), pytest, Playwright (screenshots), Git/GitHub.

## 9. Project architecture

```
dcf-valuation-monte-carlo/
├── app.py                     # Streamlit entry point: sidebar, data loading, page routing
├── requirements.txt
├── README.md
├── .gitignore
├── .streamlit/config.toml     # theme
├── src/
│   ├── dcf_model.py           # DCFInputs, run_dcf, terminal_value, vectorised value_per_share_vec
│   ├── monte_carlo.py         # DistributionSpec, MonteCarloConfig, run_monte_carlo
│   ├── sensitivity.py         # two-way tables, scenarios, tornado, driver importance
│   ├── financial_metrics.py   # metric definitions, statistics, summary table, formatting
│   ├── validation.py          # input + CSV validation (ValidationError, parse_company_csv)
│   ├── reporting.py           # report sections, Markdown / CSV / PDF export
│   ├── pipeline.py            # analyze(): one call -> everything for one company
│   └── batch.py               # CLI: batch valuation of a CSV
├── dashboard/                 # one module per page + shared components
│   ├── executive_summary.py  valuation_page.py  simulation_page.py
│   ├── sensitivity_page.py   reporting_page.py  components.py
├── data/
│   ├── README.md              # CSV format
│   └── sample_companies/      # sample_companies.csv (4 fictional companies), upload_template.csv
├── tests/                     # test_dcf_model / monte_carlo / sensitivity / validation / metrics_reporting
├── reports/                   # sample batch output (summary CSV + PDFs)
├── scripts/capture_screenshots.py
└── assets/dashboard_screenshots/
```

## 10. Installation

```bash
git clone https://github.com/<your-username>/dcf-valuation-monte-carlo.git
cd dcf-valuation-monte-carlo
python -m venv .venv && source .venv/bin/activate      # Windows: .venv\Scripts\activate
pip install -r requirements.txt
```

## 11. Run the dashboard

```bash
streamlit run app.py
```

Open http://localhost:8501. Deep links work, e.g. `/?page=montecarlo&company=MRDN` (pages: `summary`, `dcf`, `montecarlo`,
`sensitivity`, `report`).

Batch mode (CSV in, CSV and PDFs out; this is how `reports/` was produced):

```bash
python -m src.batch data/sample_companies/sample_companies.csv --out reports --pdf
```

## 12. Input data format

One row per company; see [`data/README.md`](data/README.md) for all columns. Minimal example:

```csv
company,ticker,currency,units,revenue_t0,growth_y1,growth_y2,growth_y3,growth_y4,growth_y5,fcf_margin,wacc,terminal_growth,net_debt,shares_outstanding,market_price
Example Co.,EXMP,USD,millions,1000,0.08,0.07,0.06,0.05,0.04,0.12,0.09,0.025,300,100,15.00
```

`units` (`units`/`thousands`/`millions`/`billions`) applies to all money and share columns of the row and is normalised to
millions. Bad rows are skipped with a row-numbered message; valid rows in the same file still run.

## 13. Testing

```bash
python -m pytest -q
```

64 tests covering: a hand-verified DCF example, discount factors, terminal value, EV / equity / per-share and net cash, the
vectorised-vs-scalar match, Monte Carlo reproducibility, distribution moments and bounds, the WACC > g constraint, failure
handling, statistics definitions, sensitivity monotonicity and invalid-cell exclusion, scenario/tornado consistency, input and
CSV validation (missing, wrong type, negative, zero shares, WACC <= g, unknown units, duplicates), report/PDF/ZIP generation and
an end-to-end batch run.

## 14. Sample results

Illustrative companies, **10,000 simulations, seed 42**, default distributions above (values per share, USD):

| Company (fictional) | Price | Base value | Upside | MC median | P5 | P95 | P(value > price) | CV | TV % of EV | Bear / Bull |
|---|---|---|---|---|---|---|---|---|---|---|
| NWSW (net cash) | 84.00 | 95.54 | +13.7% | 95.20 | 71.62 | 134.68 | 75.4% | 0.20 | 78% | 64.66 / 148.78 |
| MRDN | 46.50 | 39.19 | -15.7% | 39.23 | 25.43 | 65.22 | 27.3% | 0.32 | 78% | 17.30 / 81.78 |
| HRBR | 14.30 | 14.72 | +2.9% | 14.73 | 9.77 | 23.11 | 54.7% | 0.28 | 75% | 3.96 / 34.50 |
| LMNU (high leverage) | 31.00 | 38.42 | +23.9% | 38.30 | 15.59 | 86.59 | 66.1% | 0.56 | 81% | 7.04 / 106.72 |

Reading it: the share of simulations above the price is a statement about the *assumed* input distributions, e.g. for NWSW
"in 75% of simulated assumption sets the DCF value exceeds $84". The highly leveraged LMNU has the widest relative range
(CV 0.56) because a fixed net debt amplifies changes in enterprise value. Terminal value is 75-81% of EV for every sample
company, so the long-run assumptions matter a great deal: WACC is the largest one-at-a-time driver for NWSW and LMNU, and FCF margin for MRDN and HRBR.
Full outputs are in [`reports/`](reports/).

## 15. Limitations and disclaimers

- Five-year explicit forecast plus Gordon Growth; firms far from steady state after Year 5 are poorly captured.
- End-of-year discounting (no mid-year convention); net debt and share count are fixed (no dilution or buybacks); WACC is an input, not derived from a capital-structure model.
- Monte Carlo inputs are drawn independently although WACC, growth and margins are correlated in reality; distribution scales are judgemental, not calibrated.
- Value per share can be negative when net debt exceeds EV (reported, not floored).
- Sample data are fictional; real use requires your own sourced financials.
- Educational use only: **not investment advice**, and simulated outcomes are **not predictions** of market returns.
