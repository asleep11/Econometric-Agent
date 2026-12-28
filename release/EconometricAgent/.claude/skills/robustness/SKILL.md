---
name: robustness
description: Run alternative windows, standard-error conventions and industry benchmark through the engine, produce sensitivity.md, and disclose any conclusion reversals instead of hiding them.
---

# robustness

## Command
```
econ-agent robustness --case cases/<case_id>
```

## What it does
- Specs run as `adopted=false` rows in `specification_ledger.csv`:
  - each window in `sensitivity_windows` (default 60, 250) with the main SE;
  - alternative SE conventions `classical` and `hc3`;
  - industry benchmark (`benchmark="industry"`) when `industry_return` has enough non-missing fit rows,
    else a `status=skipped` row with reason `industry_benchmark_missing`.
- Windows with too few fit rows get `status=skipped` rows (e.g. 250-day window with only 120 fit pairs)
  and are listed in `sensitivity.md`.
- `sensitivity.md` compares each spec against the adopted main spec: sign flip / significance flip.

## Procedure
1. Run `robustness`; read `sensitivity.md` and the printed `reversals` count.
2. If any reversal: investigate why (data, window, benchmark overlap) and **disclose it** in the
   report's limitations. Never rerun specs with tweaks until one is significant.
3. If the industry index heavily weights the target stock, state that overlap in the report.
4. Do not delete skipped rows — they document the bounds of what the data supports.

## Outputs
- `sensitivity.md`, ledger rows (`adopted=false`), `runs/<run_id>.json` for estimated specs

## Exit gate
At least the configured alternative specs are attempted (ok or skipped with reason); reversals disclosed.

## Return upstream
Reversal caused by data problem → `integrate-data` / `validate-data`; caused by the design →
`select-model`.
