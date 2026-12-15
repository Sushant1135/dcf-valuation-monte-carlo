# Data

## `sample_companies/sample_companies.csv`

Four **fictional, illustrative** companies used to demonstrate the model. The figures were
invented for this project; they are **not** the financials of any real company and must not be
read as such (every row's `data_source` column says so). One company (NWSW) holds net cash, one
(LMNU) is highly leveraged, so the sample set covers both signs of net debt.

## CSV format (one row per company)

| Column | Required | Meaning |
|---|---|---|
| `company`, `ticker`, `currency` | yes | Name (unique), ticker, ISO currency code (e.g. `USD`) |
| `units` | yes | Unit of **all** monetary amounts and share counts in the row: `units`, `thousands`, `millions` or `billions`. Converted to millions internally |
| `revenue_t0` | yes | Last reported annual revenue (historical) |
| `revenue_tm1`, `revenue_tm2` | optional | Revenue one / two years earlier (historical; used for CAGR) |
| `fcf_t0` | optional | Last reported free cash flow (historical; used for FCF margin) |
| `growth_y1` ... `growth_y5` | yes | Forecast revenue growth per year, as decimals (`0.08` = 8%) |
| `fcf_margin` **or** `fcf_margin_y1` ... `fcf_margin_y5` | yes | Forecast FCF / revenue, one value or one per year |
| `wacc` | yes | Discount rate (decimal) |
| `terminal_growth` | yes | Perpetual growth rate (decimal); must be below WACC |
| `net_debt` | yes | Debt minus cash, in `units`. Negative = net cash |
| `shares_outstanding` | yes | Shares, in the same `units` as the money columns (e.g. millions of shares when `units=millions`) |
| `market_price` | yes | Current price per share, in `currency` |
| `data_source` | optional | Where the numbers came from |

`upload_template.csv` is a blank starting point. Invalid rows (missing or non-numeric values, zero
shares, negative revenue, WACC <= growth, unknown units, ...) are rejected with a row-by-row
message; valid rows in the same file are still processed.
