"""PreToolUse hook: block edits/writes to immutable snapshots and protected case artifacts."""
from __future__ import annotations

import json
import re
import sys
from pathlib import Path

PROTECTED_NAMES = ("analysis_sample.parquet", "specification_ledger.csv", "data_manifest.csv")
WRITE_TOOLS = {"Edit", "Write", "MultiEdit", "NotebookEdit"}
WRITE_VERBS = r"(rm|mv|cp|tee|truncate|touch|sed\s+-i|dd|Remove-Item|Move-Item|Copy-Item|Set-Content|Out-File)"


def _is_protected(path: str) -> bool:
    p = Path(path)
    parts = [x.lower() for x in p.parts]
    if "snapshots" in parts:
        return True
    return p.name.lower() in PROTECTED_NAMES


def main() -> int:
    raw = sys.stdin.read()
    try:
        data = json.loads(raw) if raw.strip() else {}
    except json.JSONDecodeError:
        return 0
    tool = data.get("tool_name", "")
    ti = data.get("tool_input") or {}
    if tool in WRITE_TOOLS:
        path = str(ti.get("file_path") or ti.get("notebook_path") or ti.get("path") or "")
        if path and _is_protected(path):
            print(f"Blocked: {path} is a protected artifact (snapshots/ is immutable; samples and "
                  f"ledgers are produced by econ_agent — change the request/config and rerun).",
                  file=sys.stderr)
            return 2
        return 0
    if tool == "Bash":
        cmd = str(ti.get("command") or "")
        for target in ("snapshots/", "snapshots\\", *PROTECTED_NAMES):
            if target in cmd:
                pattern = WRITE_VERBS + r"[^\n]*" + re.escape(target) + r"|" + \
                          re.escape(target) + r"[^\n]*(>>|>\s*\S)"
                if re.search(pattern, cmd):
                    print(f"Blocked: shell command appears to modify protected artifact ({target}). "
                          f"Use econ_agent to regenerate artifacts instead.", file=sys.stderr)
                    return 2
        return 0
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
