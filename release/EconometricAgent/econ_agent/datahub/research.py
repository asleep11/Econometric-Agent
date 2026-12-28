"""Execute a data plan end to end and write a reproducible run folder.

hub_runs/<run_id>/
  plan.json            parsed question, variables, window, event
  data_manifest.csv    one row per variable: source, snapshot, coverage, fallback reasons
  series.csv           long format: variable, region, date, period, value
  event_check.json     policy-event verification (if any)
  documents.csv        government documents found (metadata + URL)
  results.json         every number used in the answer
  figures/series.png   chart of fetched series
  answer.md            the answer shown to the user
"""
from __future__ import annotations

import datetime as dt
import hashlib
import json
from pathlib import Path

import pandas as pd

from . import analysis, documents, events
from .catalog import BY_KEY
from .hub import SeriesResult, fetch_variable
from .planner import Plan, make_plan

DIR_CN = events.DIRECTION_CN
EDB_PREFIX = "ifind_edb:"


def _fmt(x, nd=2):
    return "—" if x is None or (isinstance(x, float) and pd.isna(x)) else f"{x:.{nd}f}"


def _series_name(key: str) -> str:
    var = BY_KEY.get(key)
    return var.name if var is not None else key


def _is_rate(key: str) -> bool:
    """Only catalogue variables carry a known unit, so only they can be read as rates."""
    var = BY_KEY.get(key)
    return var is not None and var.category in analysis.RATE_CATEGORIES


def _infer_frequency(frame: pd.DataFrame) -> str:
    gap = pd.to_datetime(frame["date"]).diff().dt.days.median()
    if pd.isna(gap) or gap <= 10:
        return "daily"
    return "monthly" if gap < 45 else "quarterly" if gap < 135 else "annual"


def fetch_edb(indicator: str, start: str, end: str, *, offline: bool) -> SeriesResult:
    """One iFinD EDB indicator for the current request. Licensed data is never snapshotted."""
    from . import fetchers, ifind

    res = SeriesResult(EDB_PREFIX + indicator, f"iFinD EDB {indicator}", "原始单位", "unknown", None, None)
    if offline:
        res.attempts.append({"source": "iFinD EDB", "ok": False, "reason": "离线模式不能从 iFinD 取数"})
        return res
    if ifind.current() is None:
        res.attempts.append({"source": "iFinD EDB", "ok": False, "reason": "需要先在网页上连接 iFinD 账户"})
        return res
    try:
        frame = fetchers.REGISTRY["ifind_edb"](start, end, indicator=indicator)
        frame = frame[(frame["date"] >= start) & (frame["date"] <= end)].reset_index(drop=True)
    except Exception as exc:  # noqa: BLE001 - reported as data, never as a crash
        res.attempts.append({"source": "iFinD EDB", "ok": False, "reason": f"{type(exc).__name__}: {str(exc)[:200]}"})
        return res
    if frame.empty:
        res.attempts.append({"source": "iFinD EDB", "ok": False, "reason": "该区间没有返回数据"})
        return res
    res.frame, res.frequency = frame, _infer_frequency(frame)
    res.source = "同花顺 iFinD EDB"
    res.attempts.append({"source": "iFinD EDB", "ok": True, "reason": ""})
    return res


def _run_id(plan: Plan) -> str:
    stamp = dt.datetime.now().strftime("%Y%m%d_%H%M%S")
    h = hashlib.sha1(json.dumps(plan.to_dict(), ensure_ascii=False, sort_keys=True).encode()).hexdigest()[:6]
    return f"hub_{stamp}_{h}"


def run(question: str, project_root: Path, *, offline: bool = False, plan: Plan | None = None,
        progress=None, max_docs: int = 8) -> dict:
    say = progress or (lambda *_: None)
    plan = plan or make_plan(question)
    run_id = _run_id(plan)
    out_dir = Path(project_root) / "hub_runs" / run_id
    (out_dir / "figures").mkdir(parents=True, exist_ok=True)
    (out_dir / "plan.json").write_text(json.dumps(plan.to_dict(), ensure_ascii=False, indent=2), encoding="utf-8")
    results: dict = {"run_id": run_id, "plan": plan.to_dict(), "series": {}, "event": None, "event_window": {},
                     "documents": [], "doc_attempts": [], "regional_rank": None}

    # 1. Event verification first: it decides whether the premise holds and which day to study.
    event_day = None
    ev = None
    if plan.event:
        say("event", "running", "核实政策事件")
        e = plan.event
        if e["subject"] == "fed":
            ev = events.verify_fed(e.get("year"), e.get("month"), e.get("claimed"), project_root=project_root, offline=offline)
            if ev["decisions"]:
                event_day = ev["decisions"][0]["first_cn_session"]
        else:
            ev = events.verify_cn_policy(e["subject"], e.get("year"), e.get("month"), project_root=project_root, offline=offline)
            if ev["decisions"]:
                event_day = ev["decisions"][0]["date"]
        results["event"] = ev
        (out_dir / "event_check.json").write_text(json.dumps(ev, ensure_ascii=False, indent=2, default=str), encoding="utf-8")
        say("event", "done" if ev["status"] in ("confirmed", "premise_wrong") else "warning", ev["message"])

    # A verified absence of a meeting eliminates the post-event window.
    # Do not require quotes beyond the user's study period in that case.
    if ev and ev["status"]=="no_meeting" and plan.study_end and plan.start<=plan.study_end<plan.end:
        from dataclasses import replace
        plan=replace(plan,end=plan.study_end)
        results["plan"]=plan.to_dict()
        (out_dir / "plan.json").write_text(json.dumps(plan.to_dict(),ensure_ascii=False,indent=2),encoding="utf-8")

    # 2. Data
    series = []
    for key in plan.variables:
        var = BY_KEY[key]
        say("fetch", "running", f"获取 {var.name}")
        r = fetch_variable(key, plan.start, plan.end, region=plan.region, project_root=project_root, offline=offline)
        series.append(r)
        detail = (f"{var.name}：{r.source}，{len(r.frame)} 行" if r.ok else
                  f"{var.name}：所有来源失败（" + "；".join(a["reason"][:60] for a in r.attempts) + "）")
        say("fetch", "done" if r.ok else "warning", detail)
    for indicator in plan.edb:
        say("fetch", "running", f"获取 iFinD EDB {indicator}")
        r = fetch_edb(indicator, plan.start, plan.end, offline=offline)
        series.append(r)
        detail = (f"iFinD EDB {indicator}：{r.source}，{len(r.frame)} 行" if r.ok else
                  f"iFinD EDB {indicator}：未取得（" + "；".join(a["reason"][:80] for a in r.attempts) + "）")
        say("fetch", "done" if r.ok else "warning", detail)
    manifest = pd.DataFrame([r.manifest_row() for r in series])
    manifest.to_csv(out_dir / "data_manifest.csv", index=False, encoding="utf-8-sig")
    long = [r.frame.assign(variable=r.key, region=r.region or "") for r in series if r.ok]
    if long:
        cols = ["variable", "region", "date", "period", "value"]
        df = pd.concat(long, ignore_index=True)
        df = df.reindex(columns=[c for c in cols if c in df.columns] + [c for c in df.columns if c not in cols])
        df.to_csv(out_dir / "series.csv", index=False, encoding="utf-8-sig")

    # 3. Analysis
    for r in series:
        if not r.ok:
            continue
        s = analysis.summarize(r.frame, r.frequency)
        results["series"][r.key] = dict(s, name=r.name, unit=r.unit, source=r.source, snapshot_id=r.snapshot_id,
                                        region=r.region, frequency=r.frequency)
        if event_day and r.frequency == "daily":
            # An EDB indicator has no known unit, so its window change is never reported in basis points.
            ew = analysis.event_window(r.frame, event_day, is_rate=_is_rate(r.key))
            results["event_window"][r.key] = ew
    if plan.region:
        for key in plan.variables:
            var = BY_KEY[key]
            if var.regional and var.frequency in ("annual", "quarterly"):
                try:
                    from .fetchers import nbs_cross_section
                    src = var.sources[0].params
                    if offline:
                        break
                    raw = __import__("akshare").macro_china_nbs_region(
                        kind=src["kind"], path=src["path"], indicator=None, region=plan.region, period="LAST1")
                    ind = next((i for i in raw.index if src.get("row_contains", "") in str(i)), None)
                    if ind:
                        cross = nbs_cross_section(src["kind"], src["path"], str(ind).strip(), "LAST2")
                        results["regional_rank"] = dict(analysis.regional_rank(cross, plan.region) or {}, variable=key) or None
                        cross.to_csv(out_dir / f"cross_section_{key}.csv", index=False, encoding="utf-8-sig")
                except Exception as exc:  # noqa: BLE001
                    results["regional_rank_error"] = f"{type(exc).__name__}: {str(exc)[:160]}"
                break

    # 4. Documents
    if plan.documents and not offline:
        say("documents", "running", "检索中央与地方政府文件")
        yr = (plan.event or {}).get("year")
        rows, attempts = documents.search(plan.doc_query or plan.question[:20], region=plan.locality,
                                          start=f"{yr}-01-01" if yr else None, limit=max_docs,
                                          include_fed=bool(plan.event and plan.event["subject"] == "fed"))
        results["documents"], results["doc_attempts"] = rows, attempts
        if rows:
            pd.DataFrame(rows).to_csv(out_dir / "documents.csv", index=False, encoding="utf-8-sig")
        say("documents", "done" if rows else "warning", f"找到 {len(rows)} 份文件")
    elif plan.documents:
        results["doc_attempts"] = [{"source": "政府文件", "ok": False, "n": 0, "reason": "离线模式未检索"}]

    fig = analysis.plot_series(series, out_dir / "figures" / "series.png", event_day=event_day)
    results["figure"] = "figures/series.png" if fig else None
    results["evidence"] = assess(plan, results, series, ev)
    results["tool_calls"] = [{"tool": "fetch_variable", "key": r.key, "start": plan.start, "end": plan.end,
                              "region": r.region, "offline": offline, "source": r.source, "ok": r.ok} for r in series]
    if plan.event:
        results["tool_calls"].insert(0, {"tool": "verify_" + plan.event["subject"], **{k: plan.event.get(k) for k in ("year", "month", "claimed")},
                                         "status": (ev or {}).get("status")})
    (out_dir / "results.json").write_text(json.dumps(results, ensure_ascii=False, indent=2, default=str), encoding="utf-8")
    answer = render_answer(plan, results, series, run_id)
    (out_dir / "answer.md").write_text(answer, encoding="utf-8")
    status = results["evidence"]["status"]
    return {"run_id": run_id, "dir": str(out_dir), "answer": answer, "results": results,
            "status": status, "ok": status in ("complete", "partial"), "plan": plan}


def assess(plan: Plan, res: dict, series, ev) -> dict:
    """Decide whether the evidence answers the plan's task. Status: complete / partial / unavailable."""
    by = {r.key: r for r in series}
    required = plan.required_variables or [k for k in plan.variables if k not in plan.optional_variables]
    required = list(dict.fromkeys(required + [EDB_PREFIX + i for i in plan.edb]))
    got = [k for k in required if by.get(k) and by[k].ok]
    lacking = [k for k in required if k not in got]
    gaps: list[str] = [f"{_series_name(k)}：未取得数据" for k in lacking]
    event_ok = True
    if plan.event:
        st = (ev or {}).get("status")
        if st in ("unverified", "source_conflict", "unknown", None):
            event_ok = False
            gaps.append("政策事件未能核实：" + ((ev or {}).get("message") or "未取得决议记录"))
        elif st in ("no_meeting", "future"):
            event_ok = False
    window_ok = True
    if plan.task == "event_analysis" and event_ok:
        for k in got:
            if by[k].frequency != "daily":
                continue
            ew = res["event_window"].get(k)
            if not ew or not ew.get("ok"):
                window_ok = False
                gaps.append(f"{_series_name(k)}：事件日前后没有观测，无法计算事件窗口")
                continue
            short = [h["h"] for h in ew["horizons"] if not h.get("available")]
            if short:
                window_ok = False
                gaps.append(f"{_series_name(k)}：事件后第 {'、'.join(map(str, short))} 个交易日的数据尚未出现，相应窗口未计算")
    if plan.task == "documents":
        status = "complete" if res["documents"] else "unavailable"
        if not res["documents"]:
            gaps.append("没有检索到匹配的政府文件")
    elif plan.task in ("event_check",):
        status = "complete" if event_ok or (ev or {}).get("status") in ("no_meeting", "future") else "unavailable"
    elif plan.task == "event_analysis":
        if not event_ok and (ev or {}).get("status") in ("no_meeting", "future"):
            status = "partial" if got else "unavailable"
        elif not got:
            status = "unavailable"
        elif lacking or not event_ok or not window_ok:
            status = "partial"
        else:
            status = "complete"
    else:  # lookup / relation
        status = "unavailable" if not got else ("partial" if lacking else "complete")
    if plan.documents and plan.task != "documents" and not res["documents"]:
        gaps.append("政府文件未检索到或未检索")
    return {"status": status, "required": required, "got": got, "lacking": lacking, "event_ok": event_ok,
            "window_ok": window_ok, "gaps": gaps}


def _bp_words(change: float) -> str:
    if abs(change) < 0.05:
        return "基本不变（变动不足 0.1 个基点）"
    return f"{'上升' if change > 0 else '下降'} {abs(change):.1f} 个基点"


def headline(plan: Plan, res: dict) -> str:
    """One or two sentences that answer the question first, from computed values only."""
    ev = res.get("event")
    evid = res.get("evidence") or {}
    parts: list[str] = []
    if ev:
        if ev["status"] in ("confirmed", "premise_wrong"):
            parts.append(ev["message"])
        elif ev["status"] == "no_meeting":
            parts.append(ev["message"] + " 因此不存在该月的决议可供分析。")
        elif ev["status"] == "future":
            parts.append(ev["message"])
        else:
            parts.append("政策事件未能核实（" + ev.get("message", "") + "），不能判断当月是否发生。")
    for key, ew in (res.get("event_window") or {}).items():
        if not ew.get("ok"):
            continue
        name = _series_name(key)
        hs = {h["h"]: h for h in ew["horizons"] if h.get("available")}
        if ew["unit"] == "bp":
            seg = [f"第 1 个交易日（{hs[1]['date']}）{_bp_words(hs[1]['change'])}"] if 1 in hs else []
            if 5 in hs:
                seg.append(f"5 个交易日累计{_bp_words(hs[5]['change'])}")
            unit = BY_KEY[key].unit
        else:
            seg = [f"第 1 个交易日（{hs[1]['date']}）{hs[1]['change']:+.2f}%"] if 1 in hs else []
            if 5 in hs:
                seg.append(f"5 个交易日累计 {hs[5]['change']:+.2f}%")
            unit = ""
        if seg:
            parts.append(f"{name}以 {ew['base_date']} 收盘 {ew['base']:.4f}{unit} 为基准，" + "，".join(seg) + "。")
    if plan.task in ("lookup", "relation") and res.get("series"):
        for key in list(plan.required_variables) + [EDB_PREFIX + i for i in plan.edb]:
            s = res["series"].get(key)
            if s:
                when = s.get("last_period") or s["last_date"]
                parts.append(f"{s['name']}{('（' + s['region'] + '）') if s.get('region') else ''}最新为 {_fmt(s['last'])}{s['unit']}（{when}）。")
    st = evid.get("status")
    if st == "partial":
        parts.append("结果不完整，缺口见下文。")
    elif st == "unavailable":
        parts.append("核心数据没有取到，不能回答原问题。")
    return " ".join(parts)


def render_answer(plan: Plan, res: dict, series, run_id: str) -> str:
    L: list[str] = []
    ev = res.get("event")
    head = headline(plan, res)
    if head:
        L.append("**结论** " + head)
    gaps = (res.get("evidence") or {}).get("gaps") or []
    if gaps:
        L.append("**缺口** " + "；".join(gaps) + "。")
    if ev:
        L.append("### 事件核实")
        L.append(ev["message"])
        st = ev.get("statement") or {}
        if st.get("ok"):
            L.append(f"美联储声明原文：“{st['sentence']}”（投票 {st.get('vote') or '—'}，发布时间 {st.get('release_time') or '—'}） [来源]({st['url']})")
        if ev.get("decisions") and ev["subject"] == "美联储":
            d = ev["decisions"][0]
            L.append(f"美东 {d['meeting_et']} 14:00 发布，对应北京时间 {d['release_bj'][:16].replace('T', ' ')}。"
                     f"中国债市首个可反应交易日：**{d['first_cn_session']}**。")
        if ev["status"] == "premise_wrong":
            L.append("> 下文按实际发生的决议分析，不按问题中的假设。")
        if ev["status"] == "future":
            L.append("> 事件尚未发生，以下只列出当前可得数据，不构成事后分析。")

    if res["event_window"]:
        L.append("### 事件窗口变化")
        L.append("| 变量 | 基准日 | 基准值 | +1 交易日 | +5 交易日 | 同期限历史变动中的位置 |")
        L.append("|---|---|---:|---:|---:|---|")
        for key, ew in res["event_window"].items():
            if not ew.get("ok"):
                L.append(f"| {_series_name(key)} | — | — | — | — | {ew.get('reason')} |")
                continue
            hs = {h["h"]: h for h in ew["horizons"]}
            cell = lambda h: (f"{hs[h]['change']:+.1f} {ew['unit']}（{hs[h]['date']}）" if hs.get(h, {}).get("available") else "尚无数据")
            pos = hs.get(1, {})
            pct = (f"+1日变动绝对值大于过去 {pos['ref_n']} 个同期限变动的 {pos['abs_percentile']:.0f}%"
                   if pos.get("available") and not pd.isna(pos.get("abs_percentile")) else "—")
            L.append(f"| {_series_name(key)} | {ew['base_date']} | {_fmt(ew['base'], 4)} | {cell(1)} | {cell(5)} | {pct} |")
        L.append("事件窗口变化是描述，不等于因果效应：同一窗口内的国内数据发布、政策操作和全球风险偏好都会影响收益率。"
                 "要估计美联储决议的影响，需要多次决议的样本，并用利率期货等测得的意外部分作为冲击。")

    if res["series"]:
        L.append("### 数据概览")
        L.append("| 变量 | 最新 | 日期/期 | 上期变化 | 一年变化 | 来源 |")
        L.append("|---|---:|---|---:|---:|---|")
        for key, s in res["series"].items():
            when = s.get("last_period") or s["last_date"]
            L.append(f"| {s['name']}{'（' + s['region'] + '）' if s.get('region') else ''} | {_fmt(s['last'])} {s['unit']} | {when} | "
                     f"{_fmt(s.get('change_last'))} | {_fmt(s.get('change_1y'))} | {s['source']} |")
    rr = res.get("regional_rank")
    if rr and rr.get("rank"):
        L.append(f"{plan.region} {rr['period']} {_series_name(rr['variable'])} 在 {rr['of']} 个省级地区中排第 {rr['rank']}，"
                 f"全国中位数 {_fmt(rr['median'], 1)}。")

    if any(r.key.startswith(EDB_PREFIX) for r in series):
        L.append("iFinD EDB 指标的单位、频率和口径由 iFinD 决定，本程序没有核实过，"
                 "请对照 iFinD 终端确认后再引用；其变化按原始数值报告，不换算成基点。"
                 "iFinD 数据不写入共享快照，只保存在本次运行目录。")

    failed = [r for r in series if not r.ok]
    if failed:
        L.append("### 未取得的数据")
        for r in failed:
            L.append(f"- {r.name}：" + "；".join(f"{a['source']} → {a['reason'][:90]}" for a in r.attempts))

    if res["documents"]:
        L.append("### 政府文件")
        L.append("| 日期 | 层级 | 发文机关 | 文号 | 标题 |")
        L.append("|---|---|---|---|---|")
        for d in res["documents"]:
            title = d["title"].replace("|", "｜")
            L.append(f"| {d['date']} | {d['level']} | {d['issuer'][:24]} | {d['doc_number'] or '—'} | [{title[:60]}]({d['url']}) |")
        L.append("文件列表来自官方检索接口，按发布日期排序。是否与研究问题相关需要阅读原文判断。")
    bad_docs = [a for a in res.get("doc_attempts", []) if not a["ok"]]
    if bad_docs:
        L.append("文件检索未完成：" + "；".join(f"{a['source']}（{a['reason'][:80]}）" for a in bad_docs))

    if res.get("figure"):
        L.append(f"![数据走势](/api/hub/{run_id}/figure)")
    for n in plan.notes:
        L.append(f"> {n}")
    L.append(f"复算材料：`hub_runs/{run_id}/`（数据清单、原始序列、快照编号、results.json）。")
    if plan.study_start and plan.start and (plan.study_start, plan.study_end) != (plan.start, plan.end) and res["series"]:
        L.append(f"研究区间 {plan.study_start} 至 {plan.study_end}；为计算历史对比，取数区间为 {plan.start} 至 {plan.end}。"
                 "数据概览和图表使用取数区间。")
    if not (res["series"] or res["documents"] or (ev and ev.get("decisions"))):
        L.insert(0, "本次没有取得任何可用数据，未做分析。")
    out, buf = [], []
    for line in L:  # keep table rows contiguous; separate other blocks with blank lines
        if line.startswith("|"):
            buf.append(line)
            continue
        if buf:
            out.append("\n".join(buf))
            buf = []
        out.append(line)
    if buf:
        out.append("\n".join(buf))
    return "\n\n".join(out)
