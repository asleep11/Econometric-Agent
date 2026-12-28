# Econometric Agent — Orchestrator Rules

This project turns a finance question into a reproducible econometric research report.
Design doc: `docs/Econometric_Agent_Workflow.md` (v0.2).

You (the main session) are the **orchestrator**: classify the question, pick skills, run or
delegate each stage, verify before moving on, and stop when the data cannot support the claim.

## The one architectural rule

**Numbers come from the engine, never from your head.** Every estimate, return, contribution,
p-value, CI and count in any artifact must be produced by `econ_agent` and read back from its
output files. Do not recompute, round differently, or "fix" a number in prose. If a number is
wrong, fix the engine or the input and rerun — then update the prose.

Engine: `econ_agent/` (Python package in `.venv`). Invoke it with:

```
.venv\Scripts\econ-agent.exe <command> --case cases/<case_id>
# equivalent if the exe is not on PATH:
.venv\Scripts\python.exe -m econ_agent <command> --case cases/<case_id>
```

Commands: `init-case`, `fetch`, `integrate`, `validate`, `estimate`, `robustness`, `plot`,
`report`, `status`, `run-all [--offline] [--refresh]`.

## Pipeline and stage gates

| Stage | Skill | Engine command | Artifact | Gate to pass |
| --- | --- | --- | --- | --- |
| 0 | `understand-question` | — | `research_spec.md` | Target, dates, frequency, comparison, unit, info cutoff stated |
| 0 | `classify-task` | — | section in `research_spec.md` | One of: 描述 / 预测 / 归因 / 因果推断; compound questions split |
| 1 | `select-model` | — | `identification.md` | Target quantity, mechanism, main spec, alternatives, what the model cannot answer |
| 1 | `check-identification` | — | section in `identification.md` | Counterfactual, surprise, confounds, assumptions, data viability |
| 1 | `find-data` | — | `data_request.csv` | Required vs optional variables, window, unit, availability; industry optional |
| 2 | `fetch-openbb` | `fetch` (or `run-all`) | `data_manifest.csv`, `snapshots/` | Coverage verified; provider + fallback reason recorded |
| 2 | `integrate-data` | `integrate` | `analysis_sample.parquet`, `exclusions.csv`, `events_aligned.csv` | Same snapshot → same sample; no zero-fill; no look-ahead |
| 2 | `validate-data` | `validate` | `data_checks.md`, `data_status.json` | status `pass` / `partial` → continue; `pause` → stop or go back |
| 3 | `run-econometrics` | `estimate` | `specification_ledger.csv`, `runs/` | Every run logged with run_id, snapshot_id, window, SE, n, estimates, CI, status, rationale |
| 3 | `diagnostics` | (reads `runs/`) | part of `review_report.md` | Residual distribution, CIs, leverage; no claims beyond evidence |
| 3 | `robustness` | `robustness` | `sensitivity.md` | Alternative windows/SE/benchmark; reversals disclosed, not hidden |
| 4 | `visualize-results` | `plot` | `figures/*.png` | Chart numbers match ledger row |
| 4 | `explain-results` | (reads artifacts) | draft summary | Plain-language summary consistent with the decomposition; news ≠ cause |
| 4 | `generate-report` | `report` | `report.md`, `README.md` | Every claim traceable to artifact |

`run-all --offline` reruns stages 2–4 from existing snapshots and must reproduce identical numbers.

## Stop conditions (design doc §2.2) — never negotiate these

- Data missing and cannot be filled → list what is missing, why it matters, and what can still be
  answered. Status `pause` means **no estimate and no narrative attribution**.
- Identification assumptions cannot be defended → report only supported description/association.
- If you changed the user's question, say so explicitly.
- Never keep tweaking specs until something turns significant. Every tried spec stays in the ledger.

## Review loop

Delegate to subagents in `.claude/agents/` and treat their findings as data to verify, not orders:

- `compute-verifier` — after `run-econometrics`: recomputes every number in the draft from
  `runs/`, `specification_ledger.csv`, `analysis_sample.parquet`, `snapshots/` and flags mismatches.
- `data-auditor` — after `integrate-data`/`validate-data`: look-ahead, alignment, adjustment and
  suspension handling, event timing.
- `method-reviewer` — after `select-model`: what the chosen model can and cannot answer.

Each finding must be verified against the original artifact before acting; record the finding,
the evidence, and the resolution in `cases/<id>/review_report.md`. Fix the root cause, rerun **only
the affected stage onward**, and re-verify. If a finding cannot be reproduced, say so and drop it.

## Hard rules

- `snapshots/` is immutable. Never edit, delete or overwrite files there (a PreToolUse hook blocks
  edits under `snapshots/`). Refreshing data creates a new snapshot version.
- Do not hand-edit `analysis_sample.parquet`, `specification_ledger.csv` or `data_manifest.csv`;
  change config/request/code and rerun.
- Inherited scores like 80/90/95 in the upstream Sant'Anna repo are workflow grades, **not**
  probabilities that a causal claim is true.
- Do not use `/did-event-study`-style staged-DID recipes from the upstream repo (removed by its
  author); check the original paper and mature package docs instead.
- Cite only what `data_checks.md`, `specification_ledger.csv`, `sensitivity.md` support.
- Write to the user in the language they used; report artifacts for A-share cases default to Chinese.

## Layout

```
cases/<case_id>/     one research case: spec → identification → data_request → manifest →
                     sample → checks → ledger → sensitivity → figures → report → checkpoint
snapshots/<id>/      immutable raw batches, content-addressed
econ_agent/          deterministic engine (CLI)
tests/               acceptance tests from design doc §5 + unit tests
.claude/skills/      14 project skills (one folder each)
.claude/agents/      data-auditor, compute-verifier, method-reviewer
.claude/hooks/       snapshot guard, artifact check, checkpoint safety net
```

Every handoff updates `checkpoint.md` (completed stages, pending assumptions, key files, next command).
