---
name: diagnostics
description: Inspect the fitted model and residuals from runs/<run_id>.json and write the diagnostics section of review_report.md — residual distribution, coefficient CIs, stability, leverage — without over-claiming.
---

# diagnostics

## Inputs
- `runs/<run_id>.json` of the adopted run (fit residuals, x, y, dates)
- `specification_ledger.csv` (coefficients, SE, CI, r2, sigma)
- `analysis_sample.parquet`

## Checks to perform (read-only; write findings as text, never change numbers)
1. **Fit quality**: R², sigma; β and intercept with 95% CI; is β economically plausible?
2. **Residual distribution**: skew/outliers among fit residuals; whether the event residual sits in a
   tail (percentile, p-value from ledger). Note: the event-day p-value is descriptive.
3. **Stability**: compare adopted β across the 60 / 120 / 250 windows in the ledger; flag large drift.
4. **Leverage**: is the event-day benchmark return inside the fit-period range of x? If outside,
   the linear extrapolation is less reliable — say so.
5. **Parameter uncertainty vs residual uncertainty**: `pred_se` already includes both (prediction SE).

## Procedure
- Delegate the recomputation to the `compute-verifier` subagent if the summary cites any number not
  directly copied from the ledger.
- Write "## 诊断" in `review_report.md`: bullet per check with the artifact value it relies on.

## Outputs
- "## 诊断" section in `review_report.md` (create the file if missing)

## Exit gate
Every diagnostic statement cites a ledger/run value; no causal claim added.
