"""Announcement table of the stock repurchase/increase relending tool.

The firm-level staggered design needs `first_treat` (first announcement date of a
loan for repurchase or shareholder increase). That table is public but is not in
the bundled catalog; it must be placed at `snapshots/policy_loans.csv` with the
columns below. Until then the tool reports the gap explicitly instead of letting
a model invent a treatment date.
"""
from __future__ import annotations

from pathlib import Path

import pandas as pd

SCHEMA = ["firm_id", "announce_date", "type", "amount_cap_yi", "bank", "disburse_date"]


def _path(root) -> Path:
    return Path(root) / "snapshots" / "policy_loans.csv"


def load(root) -> pd.DataFrame | None:
    p = _path(root)
    if not p.is_file():
        return None
    df = pd.read_csv(p, dtype={"firm_id": str})
    missing = [c for c in SCHEMA if c not in df.columns]
    if missing:
        raise ValueError(f"policy_loans.csv 缺列：{missing}；需要 {SCHEMA}")
    df["announce_date"] = df["announce_date"].astype(str).str[:10]
    df["first_treat"] = df["announce_date"]
    return df.sort_values("announce_date").reset_index(drop=True)


def summary(root) -> dict:
    try:
        df = load(root)
    except ValueError as exc:
        return {"installed": False, "error": str(exc), "schema": SCHEMA}
    if df is None:
        return {
            "installed": False,
            "schema": SCHEMA,
            "note": ("公告表未安装：把获贷公告整理为 snapshots/policy_loans.csv（列：" + "、".join(SCHEMA) + "）后可用。"
                     "未安装时不能声称已完成个股交错 DiD，也不能给出 first_treat；只能做描述性比较。"),
        }
    amt = pd.to_numeric(df.get("amount_cap_yi"), errors="coerce")
    return {
        "installed": True,
        "rows": int(len(df)),
        "firms": int(df["firm_id"].nunique()),
        "by_type": {str(k): int(v) for k, v in df["type"].value_counts().items()} if "type" in df else {},
        "amount_cap_yi_sum": float(amt.sum()) if amt is not None and amt.notna().any() else None,
        "amount_rows": int(amt.notna().sum()) if amt is not None else 0,
        "first_announce_rows": int(pd.to_numeric(df.get("is_first"), errors="coerce").fillna(0).sum()) if "is_first" in df else None,
        "first_announce": str(df["announce_date"].min()),
        "last_announce": str(df["announce_date"].max()),
        "first_treat_rule": "first_treat = 首次获贷公告日（announce_date，is_first=1 的行）；放款日另列 disburse_date，可为空",
        "amount_note": "amount_cap_yi 仅在有公告原文时填入（amount_source=pdf/title），缺失为 NaN；不得用均值填补当作实际贷款额",
    }
