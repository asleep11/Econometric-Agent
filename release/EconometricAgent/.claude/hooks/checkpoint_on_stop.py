"""Stop hook: safety net — regenerate checkpoint.md if progress.json is newer or checkpoint missing."""
from __future__ import annotations

import json
import sys
from pathlib import Path


def _find_progress_files(base: Path) -> list[Path]:
    cases = base / "cases"
    if cases.exists():
        return list(cases.glob("*/progress.json"))
    return [p for p in base.glob("*/progress.json")]


def main() -> int:
    raw = sys.stdin.read()
    try:
        data = json.loads(raw) if raw.strip() else {}
    except json.JSONDecodeError:
        data = {}
    cwd = Path(data.get("cwd") or ".").resolve()
    candidates: list[Path] = []
    for base in {cwd, *cwd.parents}:
        candidates = _find_progress_files(base)
        if candidates:
            break
    for progress in candidates:
        case_dir = progress.parent
        checkpoint = case_dir / "checkpoint.md"
        if checkpoint.exists() and checkpoint.stat().st_mtime >= progress.stat().st_mtime:
            continue
        try:
            prog = json.loads(progress.read_text(encoding="utf-8"))
            completed = prog.get("completed", [])
            pending = prog.get("pending_assumptions", [])
            next_cmd = prog.get("next_command", "")
            cfg = json.loads((case_dir / "case_config.json").read_text(encoding="utf-8"))
            from datetime import datetime, timezone
            lines = [
                f"# Checkpoint — {cfg.get('case_id', case_dir.name)}",
                "",
                f"- 更新时间：{datetime.now(timezone.utc).strftime('%Y-%m-%dT%H:%M:%SZ')}（由 Stop hook 重建）",
                f"- 事件日 T：{cfg.get('event_date')}",
                "",
                "## 已完成步骤",
            ]
            lines += [f"- [x] {s}" for s in completed] or ["- （无）"]
            order = ["fetch", "integrate", "validate", "estimate", "robustness", "plot", "report"]
            remaining = [s for s in order if s not in completed]
            lines += ["", "## 待执行步骤"] + ([f"- [ ] {s}" for s in remaining] or ["- （全部完成）"])
            lines += ["", "## 待核实假设"] + ([f"- {p}" for p in pending] or ["- （无）"])
            lines += ["", "## 下一条执行命令", "", "```", next_cmd or "（无）", "```", ""]
            checkpoint.write_text("\n".join(lines), encoding="utf-8")
        except Exception:  # noqa: BLE001 - hook must never crash the session
            continue
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
