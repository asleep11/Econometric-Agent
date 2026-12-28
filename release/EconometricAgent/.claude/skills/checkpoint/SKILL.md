---
name: checkpoint
description: Save and restore research state, completed stages, pending assumptions, and next executable command. Ported from Sant'Anna workflow.
---

# checkpoint

## Artifacts
- `cases/<case_id>/progress.json`
- `cases/<case_id>/checkpoint.md`

## Steps
1. Verify completed stages against actual artifacts (`data_status.json`, `specification_ledger.csv`, `auto_review.json`).
2. Record open assumptions (e.g. unquantified industry overlap, missing clock times on announcements).
3. Write the exact next CLI command so any new session can resume cleanly.
