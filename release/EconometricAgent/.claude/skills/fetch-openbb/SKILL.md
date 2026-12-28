---
name: fetch-openbb
description: Fetch data with OpenBB-first and akshare fallback through the engine, verify provider coverage and record provenance in data_manifest.csv. Use after find-data.
---

# fetch-openbb

## Purpose
Acquire each requested price variable into the immutable snapshot store with full provenance.

## Command
```
econ-agent fetch --case cases/<case_id> [--refresh]
# or simply: econ-agent run-all --case cases/<case_id>
```

## What the engine does
- Tries providers in `provider_preference` order: **openbb** (`obb.equity.price.historical` /
  `obb.index.price.historical` with `provider="yfinance"`), then **akshare**
  (`ak.stock_zh_a_hist`, `ak.stock_zh_index_daily`, `ak.index_hist_sw` for `.SW` Shenwan codes).
- Coverage check (`coverage_problem`): a response is rejected as `empty response` or
  `coverage_insufficient` when it has fewer rows than `min_coverage_ratio` × expected business days
  or is stale. Known live behavior: OpenBB/yfinance returns only the latest row for CSI 300
  (`000300.SS`), so the index typically falls back to akshare.
- Each accepted batch is stored under `snapshots/<snapshot_id>/` (content hash; new data → new
  version) and a row is appended to `data_manifest.csv`: snapshot_id, variable, provider, raw_symbol,
  endpoint, params, extension_version, fetched_at, available_at_basis, license_scope, checksum,
  row_count, range, status, notes (incl. fallback reason).
- Existing snapshots whose range covers the request are reused, so reruns never silently refresh data.

## Procedure
1. Run the fetch command and read its summary (and `fetch_summary.json`).
2. If a variable failed: read `notes` in `data_manifest.csv` for the provider error. Check whether a
   different authorized source or local file exists; changing source requires overlapping-date checks
   (units, adjustment method) before splicing — otherwise record the failure and continue to validate.
3. Check symbol identity: row_count/range plausible, prices spot-checked in `validate` (`data_checks.md`).
4. Secrets stay in local credential config; never write keys into manifest params.

## Outputs
- `snapshots/<snapshot_id>/data.parquet` + `meta.json`
- `data_manifest.csv`, `fetch_summary.json`

## Exit gate
Every required variable has an `ok` manifest row with provider, endpoint and checksum recorded, or is
reported as failed with the reason.

## Return upstream
Permission/coverage failures on required variables → return to `find-data` (adjust request or source);
never fabricate or zero-fill missing data.
