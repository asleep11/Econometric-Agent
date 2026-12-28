---
name: generate-report
description: Generate report.md and README.md from the artifacts via the engine, then verify the report's numbers against the ledger and record the verification in review_report.md.
---

# generate-report

## Command
```
econ-agent report --case cases/<case_id>
```

## What the engine assembles in `report.md`
1. 摘要（给用户的回答） — from the adopted ledger row + `events_aligned.csv`
2. 事件日收益分解 — table (market / intercept / unexplained / total), coefficients with CIs, abnormality stats, two figures
3. 稳健性与敏感性 — ledger specs (`adopted=false`), skipped specs, link to `sensitivity.md`
4. 事件与信息时间 — `events_aligned.csv` table
5. 数据来源与口径 — manifest rows, snapshot ids, exclusion counts, future-row counts
6. 局限与未回答的问题 — from `data_status.json` reasons + model limits
7. 复现 — offline command, composite snapshot, ledger/run pointers, environment

`README.md` lists the workflow files and commands.

## Procedure
1. Run `report`.
2. Run the `compute-verifier` subagent: it must confirm every number in `report.md` matches
   `specification_ledger.csv` / `runs/` / `analysis_sample.parquet` and that wording stays within
   the evidence (no causal claim, missing checks disclosed). Record the outcome in `review_report.md`.
3. If a mismatch is found, fix the engine or inputs and rerun the affected stage — never patch the
   report text with a different number.
4. Confirm `checkpoint.md` shows all stages done.

## Outputs
- `report.md`, `README.md`, updated `review_report.md`, `checkpoint.md`

## Exit gate
Figures, summary and engine outputs are mutually consistent; every claim traceable to an artifact.
