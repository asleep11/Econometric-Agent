"""Timestamped news & exchange announcement fetcher + manual event helpers.

Honors design doc §3.1:
- Keeps exact publication clock time (`YYYY-MM-DD HH:MM:SS`) whenever provided.
- Never fabricates clock times for date-only announcements (aligned as `time_unknown`).
- Deduplicates merged events into `inputs/events.csv` and logs provenance in `news_manifest.json`.
"""
from __future__ import annotations

import hashlib
import json
import re
from datetime import datetime, timezone
from pathlib import Path

import pandas as pd

from . import schemas
from .case import Case

EVENT_INPUT_COLUMNS = ["event_id", "title", "first_public_at", "timezone", "source", "source_url"]
_CLOCK_RE = re.compile(r"\d{1,2}:\d{2}")


def _utc_now() -> str:
    return datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")


def _make_event_id(title: str, first_public_at: str) -> str:
    raw = f"{title.strip()}|{first_public_at.strip()}"
    return "ev_" + hashlib.sha256(raw.encode("utf-8")).hexdigest()[:8]


def read_input_events(case: Case) -> pd.DataFrame:
    if not case.events_input_path.exists():
        return pd.DataFrame(columns=EVENT_INPUT_COLUMNS)
    df = pd.read_csv(case.events_input_path, dtype=str, keep_default_na=False)
    for col in EVENT_INPUT_COLUMNS:
        if col not in df.columns:
            df[col] = ""
    return df[EVENT_INPUT_COLUMNS]


def write_input_events(case: Case, df: pd.DataFrame) -> None:
    case.events_input_path.parent.mkdir(parents=True, exist_ok=True)
    out = df.copy()
    for col in EVENT_INPUT_COLUMNS:
        if col not in out.columns:
            out[col] = ""
    out[EVENT_INPUT_COLUMNS].to_csv(case.events_input_path, index=False, encoding="utf-8")


def _dedupe_events(df: pd.DataFrame) -> pd.DataFrame:
    if df.empty:
        return pd.DataFrame(columns=EVENT_INPUT_COLUMNS)
    df = df.copy()
    df["_key"] = df["title"].str.strip().str.lower() + "|" + df["first_public_at"].str.strip().str[:10]
    df = df.drop_duplicates(subset=["_key"], keep="last").drop(columns=["_key"])
    return df.sort_values(["first_public_at", "event_id"]).reset_index(drop=True)


def add_manual_event(case: Case, *, title: str, first_public_at: str,
                     timezone_name: str = "Asia/Shanghai", source: str = "manual",
                     source_url: str = "", event_id: str | None = None) -> dict:
    """Append or replace a user-supplied announcement in `inputs/events.csv`."""
    title_s = str(title or "").strip()
    ts_s = str(first_public_at or "").strip()
    if not title_s or not ts_s:
        raise ValueError("title and first_public_at are required")
    eid = str(event_id or "").strip() or _make_event_id(title_s, ts_s)
    new_row = {
        "event_id": eid,
        "title": title_s,
        "first_public_at": ts_s,
        "timezone": str(timezone_name or "Asia/Shanghai").strip(),
        "source": str(source or "manual").strip(),
        "source_url": str(source_url or "").strip(),
    }
    existing = read_input_events(case)
    merged = _dedupe_events(pd.concat([existing, pd.DataFrame([new_row])], ignore_index=True))
    write_input_events(case, merged)
    return {
        "event": new_row,
        "has_clock_time": bool(_CLOCK_RE.search(ts_s)),
        "total_events": int(len(merged)),
    }


def _extract_stock_code(case: Case) -> str:
    if case.request_path.exists():
        req = schemas.read_request(case.request_path)
        srow = req[req["variable"] == "stock_return"]
        if not srow.empty:
            inst = str(srow["instrument"].iloc[0]).strip().upper()
            return inst.split(".")[0]
    return ""


def _fetch_akshare_news(code: str, start_date: str, end_date: str, max_items: int) -> tuple[list[dict], str | None]:
    try:
        import akshare as ak  # type: ignore
    except Exception as exc:  # noqa: BLE001
        return [], f"akshare unavailable: {type(exc).__name__}"
    items: list[dict] = []
    errors: list[str] = []
    try:
        df = ak.stock_news_em(symbol=code)
        if df is not None and len(df) > 0:
            for _, r in df.iterrows():
                pub = str(r.get("发布时间", "") or "").strip()
                title = str(r.get("新闻标题", "") or "").strip()
                if not pub or not title:
                    continue
                d = pub[:10]
                if start_date <= d <= end_date:
                    items.append({
                        "event_id": _make_event_id(title, pub),
                        "title": title,
                        "first_public_at": pub,
                        "timezone": "Asia/Shanghai",
                        "source": str(r.get("文章来源", "") or "东方财富资讯"),
                        "source_url": str(r.get("新闻链接", "") or ""),
                    })
                    if len(items) >= max_items:
                        break
    except Exception as exc:  # noqa: BLE001
        errors.append(f"stock_news_em: {type(exc).__name__}: {str(exc)[:160]}")
    return items, ("; ".join(errors) if errors else None)


def _fetch_eastmoney_notices(code: str, start_date: str, end_date: str, max_items: int) -> tuple[list[dict], str | None]:
    """Fetch official company announcements from Eastmoney public JSON endpoint."""
    try:
        import httpx
    except Exception as exc:  # noqa: BLE001
        return [], f"httpx unavailable: {type(exc).__name__}"

    url = "https://np-anotice-stock.eastmoney.com/api/security/ann"
    params = {
        "sr": "-1",
        "page_size": "50",
        "page_index": "1",
        "ann_type": "A",
        "client_source": "web",
        "stock_list": code,
        "f_node": "0",
        "s_node": "0",
    }
    try:
        with httpx.Client(timeout=6.0, follow_redirects=True) as client:
            resp = client.get(url, params=params, headers={"User-Agent": "Mozilla/5.0 econ-agent/1.0"})
            resp.raise_for_status()
            payload = resp.json()
    except Exception as exc:  # noqa: BLE001
        return [], f"eastmoney_ann: {type(exc).__name__}: {str(exc)[:160]}"

    rows = (payload.get("data") or {}).get("list") or []
    items: list[dict] = []
    for r in rows:
        title = str(r.get("title") or "").strip()
        notice_date = str(r.get("notice_date") or "").strip()
        display_time = str(r.get("display_time") or "").strip()
        pub = display_time if display_time else notice_date
        if not title or not pub:
            continue
        # Keep exact clock time if present; otherwise keep date-only so align_events flags time_unknown
        if len(pub) >= 19 and ":" in pub:
            pub_norm = pub[:19]
        elif len(pub) >= 16 and ":" in pub:
            pub_norm = pub[:16]
        else:
            pub_norm = pub[:10]
        d = pub_norm[:10]
        if start_date <= d <= end_date:
            art_code = str(r.get("art_code") or "").strip()
            src_url = f"https://data.eastmoney.com/notices/detail/{code}/{art_code}.html" if art_code else ""
            items.append({
                "event_id": _make_event_id(title, pub_norm),
                "title": title,
                "first_public_at": pub_norm,
                "timezone": "Asia/Shanghai",
                "source": "东方财富公告",
                "source_url": src_url,
            })
            if len(items) >= max_items:
                break
    return items, None


def fetch_case_events(case: Case, *, lookback_days: int = 3, lookahead_days: int = 3,
                      offline: bool = False, max_items: int = 40) -> dict:
    """Retrieve timestamped announcements/news around T and merge into `inputs/events.csv`."""
    cfg = case.load_config()
    T = pd.Timestamp(cfg["event_date"])
    start_date = (T - pd.Timedelta(days=int(lookback_days))).strftime("%Y-%m-%d")
    end_date = (T + pd.Timedelta(days=int(lookahead_days))).strftime("%Y-%m-%d")
    code = _extract_stock_code(case)

    existing = read_input_events(case)
    attempts: list[dict] = []
    fetched: list[dict] = []

    if offline:
        attempts.append({"provider": "local_csv", "ok": True, "count": int(len(existing)), "note": "offline mode"})
    elif not code:
        attempts.append({"provider": "none", "ok": False, "count": 0, "note": "no stock_return instrument found"})
    else:
        ak_items, ak_err = _fetch_akshare_news(code, start_date, end_date, max_items)
        attempts.append({
            "provider": "akshare.stock_news_em",
            "ok": ak_err is None,
            "count": len(ak_items),
            "note": ak_err or "",
        })
        fetched.extend(ak_items)

        em_items, em_err = _fetch_eastmoney_notices(code, start_date, end_date, max_items)
        attempts.append({
            "provider": "eastmoney.ann",
            "ok": em_err is None,
            "count": len(em_items),
            "note": em_err or "",
        })
        fetched.extend(em_items)

    merged = existing
    if fetched:
        merged = _dedupe_events(pd.concat([existing, pd.DataFrame(fetched)], ignore_index=True))
        write_input_events(case, merged)

    unknown_time_count = int(sum(1 for ts in merged["first_public_at"] if ts and not _CLOCK_RE.search(str(ts))))
    errors = [f"{a['provider']}: {a['note']}" for a in attempts if not a["ok"]]
    if offline:
        fetch_status = "offline_local"
    elif not code:
        fetch_status = "no_instrument"
    elif attempts and all(not a["ok"] for a in attempts):
        fetch_status = "all_failed"
    elif errors:
        fetch_status = "partial_failed"
    elif len(fetched) > 0:
        fetch_status = "ok"
    else:
        fetch_status = "ok_empty"

    manifest = {
        "case_id": cfg.get("case_id"),
        "stock_code": code,
        "event_date": str(cfg.get("event_date")),
        "window_start": start_date,
        "window_end": end_date,
        "offline": bool(offline),
        "status": fetch_status,
        "errors": errors,
        "fetched_at": _utc_now(),
        "fetched_count": len(fetched),
        "total_events": int(len(merged)),
        "time_unknown_count": unknown_time_count,
        "attempts": attempts,
    }
    case.write_json(case.root / "news_manifest.json", manifest)
    return manifest
