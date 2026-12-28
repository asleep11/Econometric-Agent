---
name: deep-audit
description: Execute full 3-agent audit (data-auditor, compute-verifier, method-reviewer) and record verified findings. Ported from Sant'Anna workflow.
---

# deep-audit

## Command
```
econ-agent review --case cases/<case_id>
```

## Steps
1. Run `data-auditor` checks: SHA-256 checksums, symbol identity, look-ahead leakage, suspension exclusion, return recomputation, announcement clock-time precision (`time_unknown`).
2. Run `compute-verifier` checks: refit every `ok` ledger row in the active batch, verify additive decomposition within `1e-9`, verify `report.md` rounded numbers.
3. Run `method-reviewer` checks: benchmark overlap disclosure, β window sensitivity, sign-flip disclosure, non-causal wording scan.
4. Review `auto_review.json` and `review_report.md`; block delivery if any `blocking` finding remains.
