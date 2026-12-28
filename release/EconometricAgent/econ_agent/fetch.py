"""Fetch stage: run data_request.csv through providers and record snapshots."""
from __future__ import annotations

import json
from contextvars import ContextVar
from datetime import datetime, timezone
from pathlib import Path

import pandas as pd

from . import schemas, snapshots
from .case import Case
from .providers import (RequestRow, build_providers, coverage_problem, fallback_note, fetch_with_fallback)

progress = ContextVar("fetch_progress", default=None)
PRICE_ASSET_CLASSES = ("equity", "index")
PEER_ASSET_CLASS = "peer_portfolio"


def build_peer_index_frame(constituent_frames: dict[str, pd.DataFrame], *,
                           exclude_symbol: str | None = None) -> tuple[pd.DataFrame, list[str]]:
    """Build an equal-weight peer price index (base=100) from constituent price frames.

    Excludes `exclude_symbol` if accidentally included, preventing mechanical overlap.
    """
    ex = str(exclude_symbol or "").strip().upper()
    kept = {k: snapshots.canonicalize(v) for k, v in constituent_frames.items()
            if k.strip().upper() != ex and v is not None and len(v) >= 2}
    if not kept:
        return pd.DataFrame(columns=["date", "close", "dividend", "traded"]), []
    all_dates = sorted(set().union(*[set(f["date"]) for f in kept.values()]))
    if len(all_dates) < 2:
        return pd.DataFrame(columns=["date", "close", "dividend", "traded"]), []
    ret_cols = {}
    for sym, df in kept.items():
        cmap = dict(zip(df["date"], df["close"]))
        tmap = dict(zip(df["date"], df["traded"]))
        rets = {}
        for prev, cur in zip(all_dates[:-1], all_dates[1:]):
            if not (tmap.get(prev, False) and tmap.get(cur, False)):
                continue
            p0, p1 = cmap.get(prev), cmap.get(cur)
            if p0 is not None and p1 is not None and p0 > 0 and p1 > 0:
                rets[cur] = float(p1 / p0 - 1.0)
        ret_cols[sym] = rets
    level = 100.0
    rows = [{"date": all_dates[0], "close": level, "dividend": 0.0, "traded": True}]
    for cur in all_dates[1:]:
        vals = [rm[cur] for rm in ret_cols.values() if cur in rm]
        if vals:
            avg_r = float(sum(vals) / len(vals))
            level = level * (1.0 + avg_r)
            rows.append({"date": cur, "close": level, "dividend": 0.0, "traded": True})
    return pd.DataFrame(rows), sorted(kept.keys())


def _utc_now() -> str:
    return datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")


def _empty_row() -> dict:
    return {c: "" for c in schemas.MANIFEST_COLUMNS}


def record_snapshot(case: Case, variable: str, instrument: str, frame: pd.DataFrame, *,
                    provider: str = "fixture", raw_symbol: str | None = None,
                    endpoint: str = "fixture.local", params: dict | None = None,
                    extension_version: str = "0", available_at_basis: str = "trading_day_close",
                    license_scope: str = "test", notes: str = "", status: str = "ok",
                    fetched_at: str | None = None) -> dict:
    """Persist one raw batch as a snapshot and append its manifest row."""
    row = _empty_row()
    row.update({
        "variable": variable, "instrument": instrument, "provider": provider,
        "raw_symbol": raw_symbol or instrument, "endpoint": endpoint,
        "params": json.dumps(params or {}, ensure_ascii=False, sort_keys=True),
        "extension_version": extension_version, "fetched_at": fetched_at or _utc_now(),
        "available_at_basis": available_at_basis, "license_scope": license_scope,
        "status": status, "notes": notes,
    })
    if status == "ok" and frame is not None and len(frame) > 0:
        meta = {"variable": variable, "instrument": instrument, "provider": provider,
                "raw_symbol": row["raw_symbol"], "endpoint": endpoint, "params": params or {}}
        rec = snapshots.save_snapshot(case.snapshots_dir, frame, meta)
        row.update({
            "snapshot_id": rec["snapshot_id"], "file_checksum": rec["file_checksum"],
            "row_count": str(rec["row_count"]), "start_date": rec["min_date"] or "",
            "end_date": rec["max_date"] or "", "snapshot_path": rec["snapshot_path"],
        })
    else:
        row["row_count"] = "0"
        if status == "ok":
            row["status"] = "failed"
            row["notes"] = (notes + " | " if notes else "") + "empty response"

    manifest = schemas.read_manifest(case.manifest_path)
    manifest = pd.concat([manifest, pd.DataFrame([row])], ignore_index=True)
    schemas.write_manifest(case.manifest_path, manifest)
    return row


def _is_basis_compatible(req: RequestRow, provider: str, meta: dict | None = None) -> bool:
    if req.price_basis == "total_return" and req.asset_class == "equity":
        if str(provider).strip().lower() == "akshare":
            return False
    if meta and meta.get("price_basis") and str(meta["price_basis"]).strip() != str(req.price_basis).strip():
        return False
    return True


def _reusable(manifest: pd.DataFrame, case: Case, req: RequestRow, min_ratio: float = 0.5) -> pd.Series | None:
    row = schemas.latest_ok_manifest_row(manifest, req.variable, instrument=req.instrument)
    if row is None:
        return None
    if not (row["start_date"] and row["end_date"]):
        return None
    if row["start_date"] > req.start_date or row["end_date"] < req.end_date:
        return None
    snap_file = case.snapshots_dir / row["snapshot_id"] / "data.parquet"
    if not snap_file.exists():
        return None
    if row.get("file_checksum") and schemas.sha256_file(snap_file) != row["file_checksum"]:
        return None
    try:
        frame, meta = snapshots.load_snapshot(case.snapshots_dir, row["snapshot_id"])
    except Exception:  # noqa: BLE001
        return None
    meta_inst = str(meta.get("instrument") or "").strip().upper()
    if meta_inst and meta_inst != req.instrument.strip().upper():
        return None
    if not _is_basis_compatible(req, str(row.get("provider", "")), meta):
        return None
    sub = frame[(frame["date"] >= req.start_date) & (frame["date"] <= req.end_date)]
    if coverage_problem(sub, req.start_date, req.end_date, min_ratio) is not None:
        return None
    return row


def run_fetch(case: Case, *, refresh: bool = False, provider_names: list[str] | None = None) -> dict:
    """Fetch every price variable in data_request.csv; reuse existing snapshots."""
    cfg = case.load_config()
    req_df = schemas.read_request(case.request_path)
    min_ratio = float(cfg.get("min_coverage_ratio", 0.5))
    manifest = schemas.read_manifest(case.manifest_path)
    summary: list[dict] = []
    stock_rows = req_df[req_df["variable"] == "stock_return"]
    target_stock = str(stock_rows["instrument"].iloc[0]).strip().upper() if not stock_rows.empty else ""

    for _, raw in req_df.iterrows():
        req = RequestRow.from_series(raw)
        if progress.get():
            progress.get()(f"检查行情 {len(summary)+1}/{len(req_df)} · {req.instrument}")
        if req.asset_class == PEER_ASSET_CLASS:
            if not refresh:
                existing = _reusable(manifest, case, req, min_ratio=min_ratio)
                if existing is not None:
                    summary.append({"variable": req.variable, "status": "reused",
                                    "snapshot_id": existing["snapshot_id"], "provider": existing["provider"]})
                    continue
            symbols = [s.strip().upper() for s in req.instrument.replace(",", ";").split(";") if s.strip()]
            symbols = [s for s in symbols if s != target_stock]
            providers = build_providers(provider_names or req.provider_order())
            const_frames: dict[str, pd.DataFrame] = {}
            used_providers: set[str] = set()
            peer_errors: list[str] = []
            for sym in symbols:
                sub_req = RequestRow(
                    variable=f"{req.variable}:{sym}", instrument=sym, asset_class="equity",
                    start_date=req.start_date, end_date=req.end_date,
                    price_basis="price_return", frequency=req.frequency,
                    timezone=req.timezone, required=False,
                    provider_preference=req.provider_preference,
                )
                sub_res, sub_attempts = fetch_with_fallback(sub_req, providers, min_ratio)
                if sub_res is not None:
                    const_frames[sym] = sub_res.frame
                    used_providers.add(sub_res.provider)
                else:
                    peer_errors.append(f"{sym}: {sub_attempts}")
            peer_frame, kept_syms = build_peer_index_frame(const_frames, exclude_symbol=target_stock)
            if peer_frame.empty:
                record_snapshot(case, req.variable, req.instrument,
                                pd.DataFrame(columns=["date", "close"]),
                                provider="peer_portfolio", status="failed",
                                notes=f"no peer constituents fetched: {'; '.join(peer_errors)}")
                manifest = schemas.read_manifest(case.manifest_path)
                summary.append({"variable": req.variable, "status": "failed", "detail": "no peer constituents"})
            else:
                note = f"equal_weight peers={','.join(kept_syms)}; excluded_self={target_stock}"
                row = record_snapshot(
                    case, req.variable, req.instrument, peer_frame,
                    provider="+".join(sorted(used_providers)) or "peer_portfolio",
                    raw_symbol=";".join(kept_syms), endpoint="peer_equal_weight",
                    params={"constituents": kept_syms, "excluded_self": target_stock,
                            "start_date": req.start_date, "end_date": req.end_date},
                    notes=note, status="ok",
                )
                manifest = schemas.read_manifest(case.manifest_path)
                summary.append({"variable": req.variable, "status": "fetched",
                                "provider": row["provider"], "snapshot_id": row["snapshot_id"],
                                "rows": int(len(peer_frame)), "notes": note})
            continue
        if req.asset_class not in PRICE_ASSET_CLASSES:
            summary.append({"variable": req.variable, "status": "skipped_local", "detail": req.asset_class})
            continue
        if not refresh:
            existing = _reusable(manifest, case, req, min_ratio=min_ratio)
            if existing is not None:
                summary.append({"variable": req.variable, "status": "reused",
                                "snapshot_id": existing["snapshot_id"], "provider": existing["provider"]})
                continue

        providers = build_providers(provider_names or req.provider_order())
        if not providers:
            record_snapshot(case, req.variable, req.instrument,
                            pd.DataFrame(columns=["date", "close"]), provider="none",
                            status="failed", notes="no provider installed (openbb/akshare missing)")
            manifest = schemas.read_manifest(case.manifest_path)
            summary.append({"variable": req.variable, "status": "failed", "detail": "no provider installed"})
            continue

        res, attempts = fetch_with_fallback(req, providers, min_ratio)
        if res is None:
            record_snapshot(case, req.variable, req.instrument, pd.DataFrame(columns=["date", "close"]),
                            provider=",".join(p.name for p in providers), status="failed",
                            notes=json.dumps(attempts, ensure_ascii=False))
            manifest = schemas.read_manifest(case.manifest_path)
            summary.append({"variable": req.variable, "status": "failed", "attempts": attempts})
            continue

        note = fallback_note(attempts, res.provider)
        if res.notes:
            note = (note + " | " if note else "") + res.notes
        row = record_snapshot(
            case, req.variable, req.instrument, res.frame, provider=res.provider,
            raw_symbol=res.raw_symbol, endpoint=res.endpoint, params=res.params,
            extension_version=res.extension_version, available_at_basis=res.available_at_basis,
            license_scope=res.license_scope, notes=note, status="ok",
        )
        manifest = schemas.read_manifest(case.manifest_path)
        summary.append({"variable": req.variable, "status": "fetched", "provider": res.provider, "endpoint":res.endpoint, "attempts":attempts,
                        "snapshot_id": row["snapshot_id"], "rows": res.frame.shape[0], "notes": note})

    case.write_json(case.root / "fetch_summary.json", {"attempts": summary})
    case.mark_stage("fetch", next_command=f'econ-agent integrate --case "{case.root}"')
    return {"attempts": summary}


def extend_request_history(case: Case, days: int) -> int:
    """Pull every price variable's start_date back by `days` calendar days."""
    df = schemas.read_request(case.request_path)
    price = df["asset_class"].isin(PRICE_ASSET_CLASSES + (PEER_ASSET_CLASS,))
    if not price.any():
        return 0
    shifted = (pd.to_datetime(df.loc[price, "start_date"]) - pd.Timedelta(days=days)).dt.strftime("%Y-%m-%d")
    df.loc[price, "start_date"] = shifted
    schemas.write_request(case.request_path, df.to_dict("records"))
    return days
