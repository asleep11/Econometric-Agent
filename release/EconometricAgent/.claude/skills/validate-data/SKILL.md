---
name: validate-data
description: Run the data checks and read data_checks.md + data_status.json; honour the pass/partial/pause gate. Use before any estimation.
---

# validate-data

## Command
```
econ-agent validate --case cases/<case_id>
econ-agent status --case cases/<case_id>      # print data_status.json
```

## What the engine checks
- Source inventory: required variables have an `ok` manifest row whose snapshot exists and matches its
  checksum; non-positive prices flagged.
- Sample: event row exists, fit rows ≥ main window, finite returns, no rows after T.
- Optional: industry series present and covering the main window; sensitivity windows (60/250)
  available or marked unavailable.
- Time: future rows excluded count, suspension dates, event alignment counts.

## Status domain (design doc §3.4) — not negotiable
| status | meaning | next action |
| --- | --- | --- |
| `pass` (通过) | required + optional complete, sample meets preset size | continue to `run-econometrics` |
| `partial` (部分通过) | main analysis possible, an optional series or sensitivity window missing | continue; say in the summary which checks are missing |
| `pause` (暂停) | required variable missing, misaligned, adjustment unknown, or sample too small | **stop**; list what is missing and what can still be answered; return to fetch or design |

Reason codes include `missing_required:<var>`, `insufficient_fit_rows`, `missing_event_row`,
`lookahead_violation`, `non_finite_returns`, `industry_missing`, `window_unavailable:<w>`.

## Procedure
1. Run `validate`; read `data_status.json.reasons` and `reason_codes`.
2. If `pause` and `insufficient_fit_rows`: `run-all` extends history automatically (non-offline);
   manually: `find-data` → widen `start_date` → `fetch` (creates a new snapshot version) → rerun.
3. If `pause` on `missing_required:*`: do not estimate, do not fill with zero — report the gap.
4. If `partial`: note every missing check so `explain-results` and `generate-report` disclose it.

## Outputs
- `data_checks.md` (human-readable), `data_status.json` (machine-readable status + checks)

## Exit gate
Status is `pass` or `partial` before estimation. `pause` blocks `estimate` and `robustness`.

## Return upstream
`pause` → `find-data` / `fetch-openbb` / `integrate-data` as indicated by `reason_codes`.
