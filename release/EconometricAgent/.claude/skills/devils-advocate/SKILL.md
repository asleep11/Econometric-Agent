---
name: devils-advocate
description: Generate competing economic explanations, confounds, and weakest identification assumptions before finalizing conclusions. Ported from Sant'Anna workflow.
---

# devils-advocate

## Purpose
Stress-test every interpretation by proposing concrete alternative mechanisms that produce the same statistical pattern.

## Steps
1. Read `research_spec.md`, `identification.md`, `data_checks.md`, and `sensitivity.md`.
2. Enumerate at least 3 rival explanations for the observed return/residual (industry factor, peer contagion, unrecorded announcements, after-close leak, estimation-window shift).
3. Verify whether each rival is tested in `econ_agent/models.py` (`did` parallel trends, `ols_two_factor`, `peer_return`, `events_aligned.csv`).
4. Record unresolved rivals in `identification.md` and `report.md` §6.
