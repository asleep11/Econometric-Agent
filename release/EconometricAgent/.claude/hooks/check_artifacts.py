"""PostToolUse hook: after a case artifact is written, check it still matches the engine schema."""
from __future__ import annotations

import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

WATCHED = {"analysis_sample.parquet", "specification_ledger.csv", "data_manifest.csv"}


def _case_root(path: Path) -> Path | None:
    for parent in path.resolve().parents:
        if (parent / "case_config.json").exists():
            return parent
    return None


def main() -> int:
    raw = sys.stdin.read()
    try:
        data = json.loads(raw) if raw.strip() else {}
    except json.JSONDecodeError:
        return 0
    ti = data.get("tool_input") or {}
    fp = ti.get("file_path") or ti.get("notebook_path") or ti.get("path") or ""
    if not fp:
        return 0
    path = Path(fp)
    if path.name not in WATCHED or not path.exists():
        return 0
    if _case_root(path) is None:
        return 0
    try:
        from econ_agent import schemas
    except Exception:
        return 0

    problems: list[str] = []
    if path.name == "analysis_sample.parquet":
        import pandas as pd
        df = pd.read_parquet(path)
        missing = [c for c in schemas.SAMPLE_REQUIRED_COLUMNS if c not in df.columns]
        if missing:
            problems.append(f"missing columns {missing}")
        elif len(df) and not set(df["sample_role"].unique()) <= set(schemas.SAMPLE_ROLES):
            problems.append(f"unknown sample_role values {sorted(set(df['sample_role'].unique()))}")
        elif len(df) and (df["snapshot_id"].astype(str).str.len() == 0).any():
            problems.append("empty snapshot_id")
    else:
        import pandas as pd
        df = pd.read_csv(path, dtype=str, keep_default_na=False)
        required = schemas.LEDGER_COLUMNS if path.name == "specification_ledger.csv" else schemas.MANIFEST_COLUMNS
        missing = [c for c in required if c not in df.columns]
        if missing:
            problems.append(f"missing columns {missing}")
        if path.name == "specification_ledger.csv" and not missing:
            adopted = df[(df["adopted"].str.lower() == "true") & (df["status"] == "ok")]
            for col in ("beta", "intercept", "benchmark_contribution", "unexplained_return"):
                if len(adopted) and pd.to_numeric(adopted[col], errors="coerce").isna().any():
                    problems.append(f"adopted row has non-numeric {col}")
    if problems:
        print(f"Artifact check warning for {path.name}: " + "; ".join(problems) +
              ". Regenerate with econ_agent rather than editing by hand.", file=sys.stderr)
        return 2
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
