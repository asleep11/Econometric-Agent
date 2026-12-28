---
name: run-econometrics
description: Run the main OLS through the engine, read the decomposition and abnormality statistics, and keep specification_ledger.csv complete. Use after validate-data passes (not pause).
---

# run-econometrics

## Precondition
`data_status.json.status` is `pass` or `partial`. If `pause`, stop — the engine refuses and no ledger
row is written (market contribution is never zero-filled).

## Command
```
econ-agent estimate --case cases/<case_id>
```
(`run-all` runs validate → estimate → robustness → plot → report in order.)

## What the engine computes and logs
- Fit: OLS with intercept on the last `main_window` fit intervals; `se_type` from config (`hac` default;
  `hc3` / `classical` available).
- Event day: `benchmark_contribution = beta * benchmark_return_T`,
  `intercept_contribution = intercept`, `unexplained_return = actual - (intercept + beta * benchmark_T)`.
- Abnormality: prediction SE `sigma * sqrt(1 + 1/n + (x_T - xbar)^2 / Sxx)`, t-stat, two-sided p-value
  (t with n−2 df), percentile of the event residual among fit-period residuals.
- Ledger row: `run_id, created_at, case_id, model, benchmark, window, sample_start, sample_end, n,
  snapshot_id, se_type, formula, alpha, intercept(+SE, CI), beta(+SE, CI), r2, sigma, event_date,
  actual_return, benchmark_return, benchmark_contribution, intercept_contribution,
  unexplained_return, pred_se, t_stat, p_value, residual_percentile, status, adopted, rationale, notes`.
- Full output incl. fit residuals: `runs/<run_id>.json`.

## Procedure
1. Run `estimate`.
2. Read the adopted row from `specification_ledger.csv`. Check the decomposition sums to
   `actual_return` (the engine guarantees this — do not hand-adjust).
3. Report p-value and percentile as statements about abnormality relative to the fit-period residual
   distribution, NOT as the probability that "news caused it".
4. Every additional model you try must go through `econ-agent robustness` or `run_estimate(...,
   adopted=False)` so it lands in the ledger. Never edit the ledger by hand.
5. If `InsufficientWindow` / non-convergence / singular matrix: record the failure as a skipped row
   (the engine does) and return to `select-model`.

## Outputs
- `specification_ledger.csv`, `runs/<run_id>.json`

## Exit gate
Adopted row present with `status=ok`, `snapshot_id` set, `n` = window, decomposition consistent.

## Return upstream
Spec doesn't match the target quantity, or model cannot be estimated → `select-model`.
