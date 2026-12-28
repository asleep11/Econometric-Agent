"""Integrate stage: raw snapshots -> aligned analysis sample + exclusions + event timing.

Rules implemented here (design doc §3.3):
- returns are matched on identical (start_date, end_date) intervals;
- missing prices are never zero-filled and a multi-day gap is never treated as one day;
- rows dated after the event date T never enter the sample;
- an announcement first public after T's close is moved to the next tradable session.
"""
from __future__ import annotations

import json
import re
from datetime import time
from zoneinfo import ZoneInfo

import numpy as np
import pandas as pd

from . import schemas, snapshots
from .case import Case

PRICE_VARIABLES = ("stock_return", "market_return", "industry_return", "peer_return")
_TIME_RE = re.compile(r"\d{1,2}:\d{2}")


def compute_returns(frame: pd.DataFrame, calendar: list[str], basis: str = "price_return") -> pd.DataFrame:
    """Single-day returns on adjacent calendar dates, keyed by (start_date, end_date)."""
    f = snapshots.canonicalize(frame)
    close = dict(zip(f["date"], f["close"]))
    div = dict(zip(f["date"], f["dividend"]))
    traded = dict(zip(f["date"], f["traded"]))
    rows = []
    for prev, cur in zip(calendar[:-1], calendar[1:]):
        if not (traded.get(prev, False) and traded.get(cur, False)):
            continue
        p0, p1 = close.get(prev), close.get(cur)
        if p0 is None or p1 is None or not np.isfinite(p0) or not np.isfinite(p1) or p0 <= 0 or p1 <= 0:
            continue
        if basis == "price_return":
            r = p1 / p0 - 1.0
        elif basis == "total_return":
            r = (p1 + float(div.get(cur, 0.0) or 0.0)) / p0 - 1.0
        else:
            raise ValueError(f"unknown price_basis: {basis!r}")
        rows.append((prev, cur, float(r)))
    return pd.DataFrame(rows, columns=["start_date", "end_date", "ret"])


def align_events(events: pd.DataFrame, trading_days, event_date: str, *,
                 tz_name: str = "Asia/Shanghai", close_time: str = "15:00") -> pd.DataFrame:
    """Attach `available_session` and `relation` to each announcement.

    First public at or before the close of a trading day d -> session d.
    Otherwise (after close, weekend, holiday) -> the next trading day after d.
    """
    tz = ZoneInfo(tz_name)
    tdays = sorted({str(d) for d in trading_days})
    tset = set(tdays)
    close_t = time.fromisoformat(close_time)

    def next_session_after(d: str) -> str:
        for td in tdays:
            if td > d:
                return td
        return (pd.Timestamp(d) + pd.offsets.BDay(1)).strftime("%Y-%m-%d")

    out = []
    for _, ev in events.iterrows():
        raw = str(ev.get("first_public_at", "") or "").strip()
        if not raw:
            continue
        has_clock = bool(_TIME_RE.search(raw))
        if not has_clock:
            out.append({
                "event_id": str(ev.get("event_id", "") or ""),
                "title": str(ev.get("title", "") or ""),
                "first_public_at": raw,
                "timezone": str(ev.get("timezone") or tz_name).strip() or tz_name,
                "source": str(ev.get("source", "") or ""),
                "source_url": str(ev.get("source_url", "") or ""),
                "available_session": "unknown",
                "relation": "time_unknown",
            })
            continue
        ts = pd.Timestamp(raw)
        row_tz_name = str(ev.get("timezone") or tz_name).strip() or tz_name
        try:
            row_tz = ZoneInfo(row_tz_name)
        except Exception:  # noqa: BLE001 - bad tz string falls back to case tz
            row_tz = tz
        if ts.tzinfo is None:
            ts = ts.tz_localize(row_tz)
        local = ts.tz_convert(tz)
        day = local.date().isoformat()
        session = day if (day in tset and local.time() <= close_t) else next_session_after(day)
        if session == event_date:
            relation = "same_session"
        elif session > event_date:
            relation = "after_event"
        else:
            relation = "prior"
        out.append({
            "event_id": str(ev.get("event_id", "") or ""),
            "title": str(ev.get("title", "") or ""),
            "first_public_at": raw,
            "timezone": row_tz_name,
            "source": str(ev.get("source", "") or ""),
            "source_url": str(ev.get("source_url", "") or ""),
            "available_session": session,
            "relation": relation,
        })
    return pd.DataFrame(out, columns=schemas.EVENT_COLUMNS)


def _empty_sample(columns: list[str]) -> pd.DataFrame:
    df = pd.DataFrame(columns=columns)
    for c in ("stock_return", "market_return", "industry_return", "peer_return"):
        if c in df.columns:
            df[c] = df[c].astype(float)
    return df


def run_integrate(case: Case) -> dict:
    cfg = case.load_config()
    T = str(cfg["event_date"])
    basis = cfg["price_basis"]
    manifest = schemas.read_manifest(case.manifest_path)
    req_df = schemas.read_request(case.request_path) if case.request_path.exists() else pd.DataFrame()

    req_map: dict[str, pd.Series] = {}
    if not req_df.empty:
        for _, r in req_df.iterrows():
            req_map[str(r["variable"])] = r

    frames: dict[str, pd.DataFrame] = {}
    members: dict[str, str] = {}
    future_excluded: dict[str, int] = {}
    mismatched_variables: dict[str, str] = {}
    for var in PRICE_VARIABLES:
        req_row = req_map.get(var)
        req_inst = str(req_row["instrument"]).strip() if req_row is not None else None
        req_asset_class = str(req_row.get("asset_class", "")).strip() if req_row is not None else ""
        row = schemas.latest_ok_manifest_row(manifest, var, instrument=req_inst)
        if row is None:
            other = schemas.latest_ok_manifest_row(manifest, var)
            if other is not None and req_inst:
                mismatched_variables[var] = (
                    f"instrument_mismatch: 请求 {req_inst}，但清单中仅有 {other['instrument']}"
                )
            continue
        frame, meta = snapshots.load_snapshot(case.snapshots_dir, row["snapshot_id"])
        meta_inst = str(meta.get("instrument") or "").strip().upper()
        if req_inst and meta_inst and meta_inst != req_inst.upper():
            mismatched_variables[var] = (
                f"instrument_mismatch: 请求 {req_inst}，但快照元数据标的为 {meta.get('instrument')}"
            )
            continue
        is_equity = req_asset_class == "equity" or (not req_asset_class and var == "stock_return")
        if basis == "total_return" and is_equity and str(row.get("provider", "")).strip().lower() == "akshare":
            mismatched_variables[var] = "incompatible_price_basis: akshare 个股日线不含分红序列，不支持 total_return"
            continue
        if meta.get("price_basis") and str(meta["price_basis"]).strip() != str(basis).strip():
            mismatched_variables[var] = (
                f"incompatible_price_basis: 请求 {basis}，但快照口径为 {meta.get('price_basis')}"
            )
            continue
        frames[var] = frame
        members[var] = row["snapshot_id"]
        future_excluded[var] = int((frame["date"] > T).sum())

    composite = snapshots.composite_id(members.values()) if members else ""
    case.write_json(case.snapshot_set_path, {"composite_snapshot_id": composite, "members": members})

    # Full calendar (including dates after T) is needed only for event scheduling.
    calendar_full = sorted(set().union(*[set(f["date"]) for f in frames.values()])) if frames else []
    calendar = [d for d in calendar_full if d <= T]

    exclusions: list[dict] = []
    stock_non_trading: list[str] = []
    industry_present = "industry_return" in frames
    peer_present = "peer_return" in frames

    if "stock_return" in frames and "market_return" in frames and len(calendar) >= 2:
        stock = compute_returns(frames["stock_return"], calendar, basis).rename(columns={"ret": "stock_return"})
        market = compute_returns(frames["market_return"], calendar, basis).rename(columns={"ret": "market_return"})
        stock_keys = set(zip(stock["start_date"], stock["end_date"]))
        market_keys = set(zip(market["start_date"], market["end_date"]))
        for prev, cur in zip(calendar[:-1], calendar[1:]):
            key = (prev, cur)
            in_s, in_m = key in stock_keys, key in market_keys
            if in_s and in_m:
                continue
            if not in_s and in_m:
                exclusions.append({"start_date": prev, "end_date": cur, "variable": "stock_return",
                                   "reason": "suspension_or_missing_price"})
            elif in_s and not in_m:
                exclusions.append({"start_date": prev, "end_date": cur, "variable": "market_return",
                                   "reason": "missing_price"})
            else:
                exclusions.append({"start_date": prev, "end_date": cur, "variable": "stock_return+market_return",
                                   "reason": "missing_both"})

        stock_status = dict(zip(frames["stock_return"]["date"], frames["stock_return"]["traded"]))
        stock_non_trading = [d for d in calendar if not bool(stock_status.get(d, False))]

        sample = stock.merge(market, on=["start_date", "end_date"], how="inner")
        if industry_present:
            industry = compute_returns(frames["industry_return"], calendar, basis).rename(columns={"ret": "industry_return"})
            sample = sample.merge(industry, on=["start_date", "end_date"], how="left")
        if peer_present:
            peer_frame = frames["peer_return"]
            if "ret" in peer_frame.columns:
                peer_ret = peer_frame[["start_date", "end_date", "ret"]].rename(columns={"ret": "peer_return"})
            else:
                peer_ret = compute_returns(peer_frame, calendar, basis).rename(columns={"ret": "peer_return"})
            sample = sample.merge(peer_ret, on=["start_date", "end_date"], how="left")
        sample = sample[sample["end_date"] <= T].sort_values(["end_date", "start_date"]).reset_index(drop=True)
        sample["sample_role"] = np.where(sample["end_date"] == T, "event", "fit")
        sample["snapshot_id"] = composite
        cols = ["start_date", "end_date", "stock_return", "market_return"]
        if industry_present:
            cols.append("industry_return")
        if peer_present:
            cols.append("peer_return")
        cols += ["sample_role", "snapshot_id"]
        sample = sample[cols]
    else:
        cols = ["start_date", "end_date", "stock_return", "market_return"]
        if industry_present:
            cols.append("industry_return")
        if peer_present:
            cols.append("peer_return")
        cols += ["sample_role", "snapshot_id"]
        sample = _empty_sample(cols)

    sample.to_parquet(case.sample_path, index=False)
    excl_df = pd.DataFrame(exclusions, columns=schemas.EXCLUSION_COLUMNS)
    schemas.write_exclusions(case.exclusions_path, excl_df)

    # ---- events -------------------------------------------------------------
    events_aligned = pd.DataFrame(columns=schemas.EVENT_COLUMNS)
    if case.events_input_path.exists():
        ev = pd.read_csv(case.events_input_path, dtype=str, keep_default_na=False)
        if len(ev) > 0:
            events_aligned = align_events(ev, calendar_full, T, tz_name=cfg["timezone"],
                                          close_time=cfg["close_time"])
    schemas.write_events_aligned(case.events_aligned_path, events_aligned)

    n_fit = int((sample["sample_role"] == "fit").sum()) if len(sample) else 0
    n_event = int((sample["sample_role"] == "event").sum()) if len(sample) else 0
    summary = {
        "event_date": T,
        "price_basis": basis,
        "composite_snapshot_id": composite,
        "members": members,
        "calendar_days": len(calendar),
        "n_sample": int(len(sample)),
        "n_fit": n_fit,
        "n_event": n_event,
        "event_row_present": n_event > 0,
        "industry_present": bool(industry_present),
        "peer_present": bool(peer_present),
        "future_rows_excluded": future_excluded,
        "excluded_intervals": int(len(excl_df)),
        "exclusion_counts": excl_df["reason"].value_counts().to_dict() if len(excl_df) else {},
        "stock_non_trading_days": stock_non_trading,
        "event_relations": events_aligned["relation"].value_counts().to_dict() if len(events_aligned) else {},
        "missing_variables": [v for v in ("stock_return", "market_return") if v not in frames],
        "mismatched_variables": mismatched_variables,
    }
    case.write_json(case.integration_summary_path, summary)
    case.mark_stage("integrate", next_command=f'econ-agent validate --case "{case.root}"')
    return summary
