"""Content-addressed, immutable snapshot store.

A snapshot is one batch of raw observations saved under
`snapshots/<snapshot_id>/data.parquet` with a `meta.json` sidecar. The id is a
hash of the canonical content plus the acquisition fingerprint, so re-pulling
updated data creates a new version while identical data keeps the same id.
"""
from __future__ import annotations

import hashlib
import json
from pathlib import Path

import pandas as pd

CANONICAL_COLUMNS = ["date", "close", "dividend", "traded"]


def canonicalize(frame: pd.DataFrame) -> pd.DataFrame:
    """Return the canonical price frame: sorted, unique dates, fixed dtypes."""
    if frame is None or len(frame) == 0:
        out = pd.DataFrame(columns=CANONICAL_COLUMNS)
        out["close"] = out["close"].astype(float)
        out["dividend"] = out["dividend"].astype(float)
        out["traded"] = out["traded"].astype(bool)
        return out
    df = frame.copy()
    if "date" not in df.columns:
        raise ValueError("snapshot frame requires a 'date' column")
    if "close" not in df.columns:
        raise ValueError("snapshot frame requires a 'close' column")
    df["date"] = pd.to_datetime(df["date"]).dt.strftime("%Y-%m-%d")
    df["close"] = pd.to_numeric(df["close"], errors="coerce").astype(float)
    if "dividend" in df.columns:
        df["dividend"] = pd.to_numeric(df["dividend"], errors="coerce").fillna(0.0).astype(float)
    else:
        df["dividend"] = 0.0
    if "traded" in df.columns:
        df["traded"] = df["traded"].fillna(False).astype(bool) & df["close"].notna()
    else:
        df["traded"] = df["close"].notna()
    df = df[CANONICAL_COLUMNS].sort_values("date").reset_index(drop=True)
    dup = df[df["date"].duplicated(keep=False)]
    if not dup.empty:
        raise ValueError(f"duplicate dates in snapshot frame: {sorted(dup['date'].unique())[:5]}")
    return df


def _fingerprint(meta: dict) -> str:
    keys = ("provider", "raw_symbol", "endpoint", "params")
    return json.dumps({k: meta.get(k) for k in keys}, sort_keys=True, ensure_ascii=False, default=str)


def content_hash(frame: pd.DataFrame, meta: dict) -> str:
    canon = canonicalize(frame)
    payload = canon.to_csv(index=False, float_format="%.10g") + "\n" + _fingerprint(meta)
    return hashlib.sha256(payload.encode("utf-8")).hexdigest()


def make_snapshot_id(frame: pd.DataFrame, meta: dict) -> str:
    return "snap_" + content_hash(frame, meta)[:12]


def save_snapshot(snapshots_dir: Path, frame: pd.DataFrame, meta: dict) -> dict:
    snapshots_dir = Path(snapshots_dir)
    canon = canonicalize(frame)
    chash = content_hash(canon, meta)
    sid = "snap_" + chash[:12]
    folder = snapshots_dir / sid
    folder.mkdir(parents=True, exist_ok=True)
    data_path = folder / "data.parquet"
    canon.to_parquet(data_path, index=False)
    checksum = hashlib.sha256(data_path.read_bytes()).hexdigest()
    out_meta = dict(meta)
    out_meta.update({
        "snapshot_id": sid,
        "content_hash": chash,
        "file_checksum": checksum,
        "row_count": int(len(canon)),
        "min_date": canon["date"].min() if len(canon) else None,
        "max_date": canon["date"].max() if len(canon) else None,
    })
    (folder / "meta.json").write_text(json.dumps(out_meta, ensure_ascii=False, indent=2, default=str),
                                      encoding="utf-8")
    return {
        "snapshot_id": sid,
        "content_hash": chash,
        "file_checksum": checksum,
        "row_count": int(len(canon)),
        "min_date": out_meta["min_date"],
        "max_date": out_meta["max_date"],
        "snapshot_path": f"snapshots/{sid}/data.parquet",
    }


def load_snapshot(snapshots_dir: Path, snapshot_id: str) -> tuple[pd.DataFrame, dict]:
    folder = Path(snapshots_dir) / snapshot_id
    data_path = folder / "data.parquet"
    meta_path = folder / "meta.json"
    if not data_path.exists():
        raise FileNotFoundError(f"snapshot not found: {data_path}")
    frame = pd.read_parquet(data_path)
    frame = canonicalize(frame)
    meta = json.loads(meta_path.read_text(encoding="utf-8")) if meta_path.exists() else {}
    return frame, meta


def composite_id(snapshot_ids) -> str:
    payload = "|".join(sorted(set(snapshot_ids)))
    return "snap_" + hashlib.sha256(payload.encode("utf-8")).hexdigest()[:12]
