---
name: integrate-data
description: Build analysis_sample.parquet from snapshots with identical return intervals, no zero-fill, no look-ahead, and event-time alignment. Use after fetch-openbb.
---

# integrate-data

## Command
```
econ-agent integrate --case cases/<case_id>
```

## What the engine does (design doc §3.3)
- Single-day returns per series on adjacent trading dates; each return keeps `start_date` and
  `end_date`. Stock and market returns are merged only on identical `(start_date, end_date)` pairs —
  a multi-day gap across a suspension is never paired with a one-day index move, and missing prices
  are never zero-filled.
- Rows dated after T are dropped before any return is computed; the count is reported in
  `integration_summary.json` (`future_rows_excluded`).
- Events in `inputs/events.csv` are aligned in `events_aligned.csv`: an announcement first public at
  or before the close of trading day d → `available_session = d` (`same_session` if d = T);
  after close / weekend / holiday → next trading session (`after_event`); earlier → `prior`.
- `sample_role`: `fit` for intervals ending before T, `event` for the interval ending at T.
- `snapshot_id` on every sample row is the composite id of the member snapshots
  (`snapshot_set.json` maps composite → variables).

## Procedure
1. Run the command; read the printed summary (`sample`, `fit`, `event`, `excluded`, `industry_present`).
2. Inspect `exclusions.csv` for `suspension_or_missing_price`, `missing_price`, `missing_both`.
3. Inspect `events_aligned.csv`: any `after_event` row must not be used to explain day T.
4. If events are supplied, verify `first_public_at` + `timezone` against the original source link;
   never guess a publication time.

## Outputs
- `analysis_sample.parquet` (columns: start_date, end_date, stock_return, market_return,
  [industry_return], sample_role, snapshot_id)
- `exclusions.csv`, `events_aligned.csv`, `snapshot_set.json`, `integration_summary.json`

## Exit gate
Coverage matches the inputs (or the shortfall is recorded); no row ends after T; no interval spans a
suspended date.

## Return upstream
Date misalignment, future information leaking in, or abnormal sample loss → return to `fetch-openbb`
/ `find-data`.
