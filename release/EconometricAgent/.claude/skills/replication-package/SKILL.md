---
name: replication-package
description: Build a self-contained .zip replication archive with case artifacts, immutable snapshots, environment metadata, and SHA-256 manifest. Ported from Sant'Anna workflow.
---

# replication-package

## Command
```
econ-agent package --case cases/<case_id> [--output <path.zip>]
```

## Contents
- `cases/<case_id>/` artifacts, figures, `runs/`, `extended/`, and `review_report.md`
- Referenced read-only `snapshots/<snapshot_id>/`
- `environment.json`, `REPRODUCE.md`, and `checksums.sha256`
