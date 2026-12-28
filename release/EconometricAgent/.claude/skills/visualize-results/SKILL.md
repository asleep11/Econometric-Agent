---
name: visualize-results
description: Draw the two case figures (return decomposition, event residual in historical residual distribution) via the engine and confirm they match the ledger row.
---

# visualize-results

## Command
```
econ-agent plot --case cases/<case_id>
```

## Figures produced (from the adopted ledger row + runs/<run_id>.json)
1. `figures/decomposition.png` — waterfall: 市场联动 (β × benchmark return), 截距, 未解释部分, 合计 (actual return).
2. `figures/residual_distribution.png` — histogram of fit-period residuals with the event-day residual
   marked, annotated with percentile and two-sided p-value.

## Procedure
1. Run `plot`.
2. Open both images (Read tool) and eyeball: labels not clipped, Chinese text renders, annotated
   numbers equal the ledger row (`benchmark_contribution`, `intercept_contribution`,
   `unexplained_return`, `actual_return`, `p_value`, `residual_percentile`).
3. Do not create ad-hoc charts outside `econ_agent/plots.py`; if a new chart is needed, add it to the
   engine so it is reproducible.

## Outputs
- `figures/decomposition.png`, `figures/residual_distribution.png`

## Exit gate
Chart numbers and report text agree with the ledger.
