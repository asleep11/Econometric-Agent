"""Verify policy events against official or data-vendor records before analysis.

A question like "12月美联储降息" states a premise. We check it: find the actual
decision in that month, its direction and size, and the Beijing-time trading
day on which Chinese markets could first react. If the decision did not
happen, or happened in the other direction, the answer says so and any
analysis is labelled as being about the decision that actually happened. If
the date is in the future, the event is a scenario and no data is fabricated.
"""
from __future__ import annotations

import datetime as dt
import re
from zoneinfo import ZoneInfo

import pandas as pd

from . import documents, http

ET = ZoneInfo("America/New_York")
BJ = ZoneInfo("Asia/Shanghai")


def _direction(delta: float) -> str:
    if delta > 1e-9:
        return "hike"
    if delta < -1e-9:
        return "cut"
    return "hold"


DIRECTION_CN = {"hike": "加息", "cut": "降息", "hold": "维持不变"}


def fomc_decisions(project_root=None, offline: bool = False) -> tuple[pd.DataFrame, list[dict]]:
    """All FOMC target-range decisions as (date_et, upper, prev_upper, change_bp, direction)."""
    from .hub import fetch_variable

    res = fetch_variable("fed_funds_upper", "2000-01-01", dt.date.today().isoformat(),
                         project_root=project_root, offline=offline)
    if not res.ok:
        return pd.DataFrame(), res.attempts
    f = res.frame.sort_values("date").reset_index(drop=True)
    f["prev"] = f["value"].shift(1)
    f = f.dropna(subset=["prev"])
    # Vendor dates are Beijing calendar days; FOMC statements are released at 14:00 ET,
    # which is the next Beijing calendar day. Recover the US meeting date.
    f["announce_bj"] = f["date"]
    f["meeting_et"] = (pd.to_datetime(f["date"]) - pd.Timedelta(days=1)).dt.strftime("%Y-%m-%d")
    f["change_bp"] = ((f["value"] - f["prev"]) * 100).round(2)
    f["direction"] = f["change_bp"].map(_direction)
    out = f[["meeting_et", "announce_bj", "prev", "value", "change_bp", "direction"]].rename(columns={"value": "upper", "prev": "prev_upper"})
    return out.reset_index(drop=True), res.attempts + [{"source": res.source, "ok": True, "reason": ""}]


def _statement_check(meeting_et: str) -> dict:
    """Read the Fed's own statement for the meeting date, if reachable."""
    ymd = meeting_et.replace("-", "")
    url = f"https://www.federalreserve.gov/newsevents/pressreleases/monetary{ymd}a.htm"
    try:
        resp = http.get(url, timeout=30, retries=0)
    except Exception as exc:  # noqa: BLE001
        return {"url": url, "ok": False, "reason": f"{type(exc).__name__}"}
    if resp.status_code != 200:
        return {"url": url, "ok": False, "reason": f"HTTP {resp.status_code}"}
    text = http.html_to_text(resp.text)
    m = re.search(r"The Committee decided to (raise|lower|maintain)[^.]*target range[^.]*\.", text)
    sentence = m.group(0) if m else ""
    direction = {"raise": "hike", "lower": "cut", "maintain": "hold"}.get(m.group(1)) if m else None
    vote = re.search(r"by a (\d+-\d+) vote", text)
    t = re.search(r"For release at ([0-9:]+ ?[ap]\.m\.) (EST|EDT)", text)
    return {"url": url, "ok": bool(m), "sentence": sentence, "direction": direction,
            "vote": vote.group(1) if vote else "", "release_time": (t.group(1) + " " + t.group(2)) if t else "",
            "reason": "" if m else "decision sentence not found"}


def first_cn_session(meeting_et: str, release_hhmm: str = "14:00") -> dict:
    hh, mm = (int(x) for x in release_hhmm.split(":"))
    et = dt.datetime.fromisoformat(meeting_et).replace(hour=hh, minute=mm, tzinfo=ET)
    bj = et.astimezone(BJ)
    # Chinese bond market closes ~17:00 BJ; a 03:00 BJ release is first priced on that BJ day.
    first = bj.date() if bj.hour < 17 else bj.date() + dt.timedelta(days=1)
    return {"release_et": et.isoformat(), "release_bj": bj.isoformat(), "first_cn_session": first.isoformat()}


def verify_fed(year: int | None, month: int | None, claimed: str | None, *,
               project_root=None, offline: bool = False, check_statement: bool = True) -> dict:
    """Check a claimed Fed action in a given month. claimed in {hike, cut, hold, None}."""
    today = dt.date.today()
    out = {"subject": "美联储", "year": year, "month": month, "claimed": claimed, "status": "unknown",
           "decisions": [], "attempts": [], "statement": None, "message": ""}
    if year and month and dt.date(year, month, 1) > today:
        out["status"] = "future"
        out["message"] = f"{year}年{month}月尚未到来，只能做假设情景，需给定假设幅度。"
        return out
    table, attempts = fomc_decisions(project_root, offline)
    out["attempts"] = attempts
    if table.empty:
        out["status"] = "unverified"
        out["message"] = "未能取得美联储决议记录，无法核实该事件。"
        return out
    if year and month:
        prefix = f"{year}-{month:02d}"
        hits = table[table["meeting_et"].str.startswith(prefix) | table["announce_bj"].str.startswith(prefix)]
    else:
        hits = table.tail(1)
    if hits.empty:
        out["status"] = "no_meeting"
        out["message"] = f"{year}年{month}月没有美联储利率决议记录。"
        return out
    d = hits.iloc[-1].to_dict()
    d.update(first_cn_session(d["meeting_et"]))
    if check_statement and not offline:
        st = _statement_check(d["meeting_et"])
        if not st.get("ok") and str(st.get("reason", "")).startswith("HTTP 404"):
            # Vendor date may already be the US date; try it before giving up.
            alt = _statement_check(d["announce_bj"])
            if alt.get("ok"):
                st = alt
                d["meeting_et"] = d["announce_bj"]
                d.update(first_cn_session(d["meeting_et"]))
        out["statement"] = st
        if st.get("ok") and st.get("direction") and st["direction"] != d["direction"]:
            out["status"] = "source_conflict"
            out["message"] = "数据商记录与美联储声明方向不一致，暂停分析。"
            out["decisions"] = [d]
            return out
    out["decisions"] = [d]
    actual = d["direction"]
    if claimed and claimed != actual:
        out["status"] = "premise_wrong"
        out["message"] = (f"问题前提与记录不符：{d['meeting_et']}（美东）美联储实际{DIRECTION_CN[actual]}"
                          + (f" {abs(d['change_bp']):g} 个基点" if actual != "hold" else "")
                          + f"，目标区间上限 {d['prev_upper']:g}% → {d['upper']:g}%，不是{DIRECTION_CN[claimed]}。")
    else:
        out["status"] = "confirmed"
        out["message"] = (f"已核实：{d['meeting_et']}（美东）美联储{DIRECTION_CN[actual]}"
                          + (f" {abs(d['change_bp']):g} 个基点" if actual != "hold" else "")
                          + f"，目标区间上限 {d['prev_upper']:g}% → {d['upper']:g}%。")
    return out


def verify_cn_policy(kind: str, year: int | None, month: int | None, *, project_root=None, offline: bool = False) -> dict:
    """Check LPR / RRR changes in a month (China side)."""
    from .hub import fetch_variable

    key = {"lpr": "lpr_1y", "rrr": "rrr_large"}[kind]
    res = fetch_variable(key, "2015-01-01", dt.date.today().isoformat(), project_root=project_root, offline=offline)
    out = {"subject": {"lpr": "LPR", "rrr": "存款准备金率"}[kind], "status": "unverified", "decisions": [],
           "attempts": res.attempts, "message": ""}
    if not res.ok:
        out["message"] = "未能取得记录。"
        return out
    f = res.frame.sort_values("date").copy()
    f["prev"] = f["value"].shift(1)
    f["change_bp"] = ((f["value"] - f["prev"]) * 100).round(2)
    if year and month:
        f = f[f["date"].str.startswith(f"{year}-{month:02d}")]
    if f.empty:
        out["status"] = "no_meeting"
        out["message"] = f"{year}年{month}月无调整记录。"
        return out
    r = f.iloc[-1]
    out["status"] = "confirmed"
    out["decisions"] = [{"date": r["date"], "value": r["value"], "prev": r["prev"], "change_bp": r["change_bp"],
                         "direction": _direction(r["change_bp"] if pd.notna(r["change_bp"]) else 0)}]
    out["message"] = f"{r['date']} {out['subject']} {r['prev']:g}% → {r['value']:g}%。"
    return out


def related_documents(subject: str, year: int | None, month: int | None, offline: bool) -> list[dict]:
    if offline or not (year and month):
        return []
    start = f"{year}-{month:02d}-01"
    end = (pd.Timestamp(start) + pd.offsets.MonthEnd(0)).strftime("%Y-%m-%d")
    try:
        if subject == "美联储":
            return documents.fed_press(start=start, end=end, limit=5)
    except Exception:  # noqa: BLE001
        return []
    return []
