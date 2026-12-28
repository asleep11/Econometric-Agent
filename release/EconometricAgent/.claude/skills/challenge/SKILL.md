---
name: challenge
description: Run reasonable specification variations (windows, SE conventions, zero-intercept, industry/peer benchmarks, two-factor OLS) and surface reversals. Ported from Sant'Anna workflow.
---

# challenge

## Command
```
econ-agent robustness --case cases/<case_id>
econ-agent analyze --case cases/<case_id> --task did
```

## Steps
1. Re-run `robustness` across the same immutable `snapshot_id` (60/120/250 windows, HAC/HC3/classical SE, zero-intercept, industry, self-excluded peer, market+industry two-factor OLS).
2. Inspect `sensitivity.md` and `specification_ledger.csv` for sign flips, significance flips, or non-overlapping β CIs.
3. Disclose the full range of results honestly; never delete or hide unfavorable specifications.
