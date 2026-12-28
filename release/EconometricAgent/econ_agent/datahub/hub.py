"""Fetch a catalogue variable with source fallback, coverage checks, and
immutable content-addressed snapshots under snapshots/hub_<hash>/.
"""
from __future__ import annotations

import datetime as dt
import hashlib
import json
from dataclasses import dataclass, field
from pathlib import Path

import pandas as pd

from . import fetchers, ifind
from .catalog import BY_KEY, Variable

_MIN_ROWS = {"daily": 0.5, "monthly": 0.6, "quarterly": 0.6, "annual": 0.5, "event": 0.0}
_PER_YEAR = {"daily": 245, "monthly": 12, "quarterly": 4, "annual": 1, "event": 0}
_MAX_STALE_DAYS = {"daily": 10, "monthly": 75, "quarterly": 200, "annual": 600, "event": 100000}


@dataclass
class SeriesResult:
    key: str
    name: str
    unit: str
    frequency: str
    region: str | None
    frame: pd.DataFrame | None
    source: str = ""
    snapshot_id: str = ""
    attempts: list[dict] = field(default_factory=list)
    warnings: list[str] = field(default_factory=list)

    @property
    def ok(self) -> bool:
        return self.frame is not None and len(self.frame) > 0

    def manifest_row(self) -> dict:
        f = self.frame if self.ok else None
        return {
            "variable": self.key, "name": self.name, "region": self.region or "",
            "unit": self.unit, "frequency": self.frequency, "source": self.source,
            "snapshot_id": self.snapshot_id, "rows": 0 if f is None else int(len(f)),
            "min_date": "" if f is None else str(f["date"].min()),
            "max_date": "" if f is None else str(f["date"].max()),
            "fallback": "; ".join(f"{a['source']}: {a['reason']}" for a in self.attempts if not a["ok"]),
            "warnings": "; ".join(self.warnings),
        }


def coverage_problem(frame: pd.DataFrame, var: Variable, start: str, end: str) -> str | None:
    if frame is None or len(frame) == 0:
        return "empty response"
    if not {"date", "value"}.issubset(frame.columns):
        return "malformed response"
    f = frame[(frame["date"] >= start) & (frame["date"] <= end)]
    if var.frequency == "event":
        return None if len(frame) else "no events"
    years = max((pd.Timestamp(end) - pd.Timestamp(start)).days / 365.25, 1 / 12)
    need = int(_MIN_ROWS[var.frequency] * _PER_YEAR[var.frequency] * years)
    if len(f) < max(1, need):
        return f"coverage_insufficient: {len(f)} rows in {start}..{end}, need >= {max(1, need)}"
    stale = (min(pd.Timestamp(end), pd.Timestamp(dt.date.today())) - pd.Timestamp(f["date"].max())).days
    if stale > _MAX_STALE_DAYS[var.frequency]:
        return f"stale: last observation {f['date'].max()}"
    return None


def _snapshot(root: Path, frame: pd.DataFrame, meta: dict) -> str:
    payload = frame.to_csv(index=False, float_format="%.10g") + json.dumps(
        {k: meta[k] for k in ("variable", "source", "fetcher", "params", "region")}, sort_keys=True, ensure_ascii=False)
    sid = "hub_" + hashlib.sha256(payload.encode("utf-8")).hexdigest()[:12]
    folder = Path(root) / "snapshots" / sid
    if not (folder / "data.parquet").exists():  # immutable: never overwrite an existing snapshot
        folder.mkdir(parents=True, exist_ok=True)
        frame.to_parquet(folder / "data.parquet", index=False)
        (folder / "meta.json").write_text(json.dumps(dict(meta, snapshot_id=sid, rows=len(frame)),
                                                     ensure_ascii=False, indent=2, default=str), encoding="utf-8")
    return sid


def _last_business_day() -> str:
    d = pd.Timestamp(dt.date.today())
    while d.weekday() >= 5:
        d -= pd.Timedelta(days=1)
    return (d - pd.Timedelta(days=1)).strftime("%Y-%m-%d")


def fetch_variable(key: str, start: str, end: str, *, region: str | None = None,
                   project_root: Path | None = None, offline: bool = False,
                   fresh_hours: float = 0) -> SeriesResult:
    var = BY_KEY[key]
    res = SeriesResult(key, var.name, var.unit, var.frequency, region if var.regional else None, None)
    if var.regional and not region:
        res.attempts.append({"source": "-", "ok": False, "reason": "region required"})
        return res
    if var.max_days:
        floor = (pd.Timestamp(end) - pd.Timedelta(days=var.max_days)).strftime("%Y-%m-%d")
        if start < floor:
            start = floor
            res.warnings.append(f"该来源逐日查询，仅取 {floor} 至 {end}")
    if offline:
        hit, reason = load_matching(project_root, key, region, start, end) if project_root else (None, "no project root")
        if hit is not None:
            res.frame, meta = hit
            res.source, res.snapshot_id = meta["source"], meta["snapshot_id"]
            res.warnings.append("离线：使用本地快照 " + meta.get("retrieved_at", ""))
            res.attempts.append({"source": "offline:" + meta["snapshot_id"], "ok": True, "reason": ""})
        else:
            res.attempts.append({"source": "offline", "ok": False, "reason": reason})
        return res
    # Reuse a snapshot taken in the last 12 hours that already covers the window (avoids minutes-long refetches).
    licensed = ifind.current() is not None and any(s.fetcher.startswith("ifind_") for s in var.sources)
    if project_root is not None and fresh_hours > 0 and not licensed:
        hit, _ = load_matching(project_root, key, region, start, end)
        if hit is not None:
            frame, meta = hit
            try:
                age = dt.datetime.now(dt.timezone.utc) - dt.datetime.fromisoformat(meta.get("retrieved_at", ""))
            except ValueError:
                age = dt.timedelta(days=999)
            if age <= dt.timedelta(hours=fresh_hours) and frame["date"].max() >= min(end, _last_business_day()):
                res.frame, res.source, res.snapshot_id = frame, meta["source"], meta["snapshot_id"]
                res.attempts.append({"source": "cache:" + meta["snapshot_id"], "ok": True, "reason": ""})
                res.warnings.append("复用 12 小时内的本地快照 " + meta.get("retrieved_at", ""))
                return res
    sources = list(var.sources)
    # The ChinaBond curve is fetched one year per call; for long windows the one-call source goes first.
    if len(sources) > 1 and sources[0].fetcher == "cgb_curve" and \
            (pd.Timestamp(end) - pd.Timestamp(start)).days > 2 * 365:
        sources = sources[1:] + sources[:1]
    if ifind.current() is None:
        sources = [s for s in sources if not s.fetcher.startswith("ifind_")]
    for src in sources:
        params = dict(src.params)
        if var.regional:
            params["region"] = region
        try:
            frame = fetchers.REGISTRY[src.fetcher](start, end, **params)
            frame = frame[frame["date"] <= end].reset_index(drop=True)
            problem = coverage_problem(frame, var, start, end)
            if problem:
                res.attempts.append({"source": src.label, "ok": False, "reason": problem})
                continue
            frame = frame[frame["date"] >= start].reset_index(drop=True) if var.frequency != "event" else frame
            res.attempts.append({"source": src.label, "ok": True, "reason": ""})
            res.frame, res.source = frame, src.label
            if src.unverified:
                res.warnings.append("该接口路径未经本版实测")
            # Licensed per-user data never enters the shared snapshot store.
            if project_root is not None and not src.fetcher.startswith("ifind_"):
                meta = {"variable": key, "name": var.name, "source": src.label, "fetcher": src.fetcher,
                        "params": params, "region": region, "unit": var.unit, "frequency": var.frequency,
                        "start": start, "end": end,
                        "retrieved_at": dt.datetime.now(dt.timezone.utc).isoformat(timespec="seconds")}
                res.snapshot_id = _snapshot(project_root, frame, meta)
            return res
        except Exception as exc:  # noqa: BLE001 - any adapter failure falls through to the next source
            res.attempts.append({"source": src.label, "ok": False,
                                 "reason": f"{type(exc).__name__}: {str(exc)[:200]}"})
    return res


def _snapshots(project_root: Path, key: str, region: str | None):
    var = BY_KEY.get(key)
    for meta_path in (Path(project_root) / "snapshots").glob("hub_*/meta.json"):
        try:
            meta = json.loads(meta_path.read_text(encoding="utf-8"))
        except (OSError, ValueError):
            continue
        if meta.get("variable") != key or (meta.get("region") or None) != (region or None):
            continue
        if var is not None and (meta.get("frequency") != var.frequency or meta.get("unit") != var.unit):
            continue  # catalogue definition changed since the snapshot was taken
        yield meta_path.parent, meta


def load_matching(project_root: Path, key: str, region: str | None, start: str, end: str):
    """Newest snapshot that covers start..end, clipped to that window. Returns (hit, reason)."""
    var = BY_KEY[key]
    ranges = []
    for folder, meta in sorted(_snapshots(project_root, key, region), key=lambda x: x[1].get("retrieved_at", ""),
                               reverse=True):
        frame = pd.read_parquet(folder / "data.parquet")
        if len(frame) == 0:
            continue
        ranges.append(f"{frame['date'].min()}..{frame['date'].max()}")
        clipped = frame[frame["date"] <= end].reset_index(drop=True)
        if var.frequency != "event":
            if coverage_problem(clipped, var, start, end):
                continue
            clipped = clipped[clipped["date"] >= start].reset_index(drop=True)
        elif clipped.empty:
            continue
        return (clipped, meta), ""
    if not ranges:
        return None, "no local snapshot"
    return None, f"本地快照不覆盖 {start}..{end}（已有 {'; '.join(ranges[:3])}）"


def load_latest(project_root: Path, key: str, region: str | None = None):
    best = None
    for meta_path in (Path(project_root) / "snapshots").glob("hub_*/meta.json"):
        try:
            meta = json.loads(meta_path.read_text(encoding="utf-8"))
        except (OSError, ValueError):
            continue
        if meta.get("variable") != key or (meta.get("region") or None) != (region or None):
            continue
        if best is None or meta.get("retrieved_at", "") > best[1].get("retrieved_at", ""):
            best = (meta_path.parent, meta)
    if best is None:
        return None
    return pd.read_parquet(best[0] / "data.parquet"), best[1]
