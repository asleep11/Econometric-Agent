---
name: learn
description: Distill reusable empirical, provider, and bug-prevention lessons into docs or regression tests after completing a case. Ported from Sant'Anna workflow.
---

# learn

## Steps
1. Capture provider quirks (e.g. missing columns, date gaps, symbol formats) as unit tests in `tests/`.
2. Record fixed issues and architectural decisions in `修改日志.md` and `CONTEXT.md`.
3. Never modify immutable `snapshots/` or overwrite prior ledger runs when recording lessons.
