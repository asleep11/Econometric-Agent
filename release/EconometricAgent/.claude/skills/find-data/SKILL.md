---
name: find-data
description: Turn the research question into data_request.csv — one row per variable with instrument, range, frequency, unit, price basis, availability rule, required flag and missing-data handling. Use before any fetching.
---

# find-data

## Purpose
Produce `data_request.csv` (engine schema: `econ_agent/schemas.py::REQUEST_COLUMNS`).

## Inputs
- `research_spec.md`, `identification.md`
- `case_config.json` (event_date, main_window, sensitivity_windows, price_basis)

## Procedure
1. For the event-attribution case the standard variables are:
   - `stock_return` — equity, instrument e.g. `300308.SZ`, required=true
   - `market_return` — index, e.g. `000300.SH` (沪深300), required=true
   - `industry_return` — index, optional (required=false), e.g. `801770.SW` (申万一级行业"通信").
     OpenBB/yfinance has no mapping for `.SW` codes, so akshare's `index_hist_sw` serves it. The
     Shenwan feed has occasional missing dates: intervals with missing industry returns are dropped
     and the spec takes the last `window` valid pairs (logged in ledger `notes`). If the variable
     is not requested at all, the main analysis continues and the industry check is reported as `skipped`.
2. Set `start_date` far enough back for the largest window (default windows 60/120/250 → request
   ≥ 260 sessions; `init-case --history-days 420` is the default). `end_date` = event date T.
   Future rows after T may exist in the raw data; `integrate` drops them and reports the count.
3. Columns (exact names): `variable, instrument, asset_class, market, start_date, end_date, frequency,
   unit, timezone, price_basis, available_by, required, purpose, missing_handling, provider_preference`.
   - `asset_class`: `equity` | `index` (news/announcements are local files in `inputs/events.csv`,
     not fetched)
   - `price_basis`: `price_return` (default) or `total_return`; must be the same for all series
   - `provider_preference`: `openbb,akshare` (OpenBB first, akshare fallback)
4. Simplest path: `econ-agent init-case --case cases/<id> --event-date <T> --stock <sym> --market <sym>
   [--industry <sym>] [--stock-name …] [--market-name …]`. Then edit `data_request.csv` only if needed.
5. Fill `purpose` (what the variable is used for) and `missing_handling` (what happens if missing) —
   these feed the report's limitations section.

## Outputs
- `data_request.csv`, `case_config.json`, `inputs/events.csv` (template)

## Exit gate
Every row has frequency, unit, price basis and availability rule; required/optional is explicit.

## Return upstream
If the data cannot separate the comparison objects the design needs (e.g. no usable benchmark), return
to `select-model` / `check-identification`.
