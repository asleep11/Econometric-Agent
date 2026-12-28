---
name: audit-reproducibility
description: Confirm offline determinism from immutable snapshots and exact agreement between ledger, runs/, figures, and report.md. Ported from Sant'Anna workflow.
---

# audit-reproducibility

## Command
```
econ-agent run-all --offline --case cases/<case_id>
econ-agent review --case cases/<case_id>
```

## Checks
1. `snapshot_set.json` matches `snapshot_id` on every row of `analysis_sample.parquet` and `specification_ledger.csv`.
2. Re-running offline reproduces sample, exclusions, and ledger numerics within `1e-9`.
3. `environment.json` and `checksums.sha256` exist in the replication bundle.
