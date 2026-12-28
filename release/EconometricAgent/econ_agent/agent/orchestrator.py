"""Conversational Econometric Agent orchestrator.

Enforces CLAUDE.md and acceptance invariants:
1. Numbers come exclusively from the deterministic Python engine (`econ_agent`).
2. Complete 6-tuple parameter inheritance (stock, event_date, market, industry, window, price_basis).
3. Strict offline lock: `offline=True` never triggers market or news network requests.
4. Unified validity gate: paused/stale/blocked cases never leak old summaries or figures in follow-ups.
5. Engine-first + buffered verification: external LLM text is audited by `verifier.py` before display.
"""
from __future__ import annotations

import asyncio
import datetime as dt
import json
import re
import shutil
from collections.abc import AsyncIterator
from pathlib import Path

import numpy as np
import pandas as pd

from .. import estimate, fetch, integrate, models, news, plots, report, review, robustness, schemas, symbols, validate
from ..case import Case
from ..validity import inspect_case_validity
from . import research_design as rd, papers, designer, execution
from .. import panel
from ..datahub import chat as hub_chat
from . import agent_chat
from .research_agent import ResearchAgent
from .llm_client import ModelConfig, chat_stream
from .workflow import ResearchState, build_graph, skill_tool, emit, execute_graph
from .verifier import verify_llm_narration

_DATE_TOKEN_RE = re.compile(r"(?<!\d)(20\d{2})[-/年](\d{1,2})[-/月](\d{1,2})日?(?!\d)")
_WIN_RE = re.compile(r"(?<!\d)(\d{2,3})\s*(?:日|天|d|day)")
_GROUNDING_SYSTEM_PROMPT = (
    "你是 Econometric Agent 金融计量研究助手（严格遵循 CLAUDE.md 规则）。\n"
    "核心铁律：\n"
    "1. 你回复中的每一个小数、百分比、β、截距、贡献百分点、残差、p 值、置信区间、样本量、波动率预测与日期"
    "必须逐字来自下面提供的【引擎核验产物】，严禁自行心算、改写或编造任何未给出的数字。\n"
    "2. 严格区分【描述 / 预测 / 归因 / 因果推断】：市场模型残差≠新闻因果效应；"
    "收盘后（15:00 Asia/Shanghai 后）或缺少精确时分（time_unknown）的公告不能用于解释 T 日涨跌。\n"
    "3. 若存在方向反转、窗口 β 区间不重叠、机械重叠或识别阻塞项，必须诚实披露。\n"
    "4. 用清晰、克制、普通人能读懂的中文做补充解读，勿重复粘贴整张表或虚构新图表链接。"
)


def _is_local_endpoint(base_url: str) -> bool:
    low = str(base_url or "").lower()
    return any(h in low for h in ("127.0.0.1", "localhost", "::1"))


def _read_case_request_info(case: Case) -> dict:
    info: dict = {
        "stock": None,
        "market": None,
        "industry": None,
        "event_date": None,
        "window": 120,
        "price_basis": "price_return",
    }
    if not case.config_path.exists():
        return info
    cfg = case.load_config()
    info["event_date"] = str(cfg.get("event_date") or "") or None
    info["window"] = int(cfg.get("main_window") or 120)
    info["price_basis"] = str(cfg.get("price_basis") or "price_return")
    if case.request_path.exists():
        req = schemas.read_request(case.request_path)
        sr = req[req["variable"] == "stock_return"]
        if not sr.empty:
            inst = str(sr["instrument"].iloc[0]).strip().upper()
            lk = symbols.lookup_equity(inst)
            info["stock"] = lk or {
                "instrument": inst, "name": cfg.get("stock_name", inst),
                "asset_class": "equity", "industry": None, "industry_name": None,
                "peers": symbols.get_peers(inst), "known": True,
            }
            if cfg.get("stock_name"):
                info["stock"] = {**info["stock"], "name": cfg["stock_name"]}
        mr = req[req["variable"] == "market_return"]
        if not mr.empty:
            minst = str(mr["instrument"].iloc[0]).strip().upper()
            info["market"] = {"instrument": minst, "name": cfg.get("market_name") or symbols.INDICES.get(minst, {}).get("name", minst)}
        ir = req[req["variable"] == "industry_return"]
        if not ir.empty:
            iinst = str(ir["instrument"].iloc[0]).strip().upper()
            info["industry"] = {"instrument": iinst, "name": cfg.get("industry_name") or symbols.INDUSTRY_INDICES.get(iinst, {}).get("name", iinst)}
    return info


def parse_user_request(message: str, *, active_case_id: str | None = None,
                       project_root: Path | None = None, offline: bool = True) -> dict:
    """Deterministic intent & parameter parser with calendar validation and strict offline lock."""
    msg = str(message or "").strip()
    low = msg.lower()

    resolved = symbols.resolve_from_text(msg)
    stock = resolved["stock"]
    market = resolved["market"]
    industry = resolved["industry"]

    event_date = None
    input_error = None
    date_m = _DATE_TOKEN_RE.search(msg)
    if date_m:
        y, mo, d = int(date_m.group(1)), int(date_m.group(2)), int(date_m.group(3))
        try:
            event_date = dt.date(y, mo, d).isoformat()
        except ValueError:
            input_error = f"无效日期：{date_m.group(0)} 不是合法的日历日期，请检查年月日后重试。"

    win_m = _WIN_RE.search(low)
    window = int(win_m.group(1)) if win_m else None
    if window is not None and window < 20:
        window = None

    price_basis = None
    if any(k in msg for k in ("含息", "含分红", "全收益", "total_return", "总收益")):
        price_basis = "total_return"
    elif any(k in msg for k in ("价格收益", "不含息", "price_return")):
        price_basis = "price_return"

    # Strip "格兰杰因果 / granger causality" before testing DID "因果" keywords
    msg_no_granger = re.sub(r"格兰杰\s*因果|granger\s*causality|granger", " ", msg, flags=re.IGNORECASE)

    # Task decomposition (compound questions supported accurately)
    tasks: list[str] = []
    if any(k in msg for k in ("跌了多少", "涨了多少", "大盘", "归因", "分解", "解释", "基准", "β", "beta", "残差", "双因子", "同行")):
        tasks.append("attribution")

    asks_vol = any(k in msg for k in ("波动率", "波动", "振幅", "方差", "garch", "ewma", "har-rv", "har-r2", "har-r²", "风险区间"))
    asks_forecast_verb = any(k in msg for k in ("预测", "明天", "下一交易日", "下周", "样本外", "会有多大"))
    asks_price_pred = (
        asks_forecast_verb
        and (not asks_vol)
        and any(k in msg for k in ("股价", "价格", "目标价", "涨还是跌", "涨跌", "能涨", "能跌", "收盘价", "点位", "多少钱"))
    )
    unsupported_task = "price_prediction" if asks_price_pred else None

    if asks_vol and asks_forecast_verb:
        tasks.append("forecast")
    elif any(k in msg for k in ("波动变大", "描述", "回撤", "偏度", "峰度", "风险特征")):
        tasks.append("describe")

    if any(k in msg_no_granger.lower() for k in ("分期实施","交错实施","staggered adoption","新闻", "公告", "导致", "因果", "did", "双重差分", "事件研究", "平行趋势", "是不是因为")):
        tasks.append("did")
    if any(k in low for k in ("var", "svar", "脉冲响应", "格兰杰", "granger", "动态冲击", "传导")):
        tasks.append("var")
    if any(k in msg for k in ("三审", "规则复核", "复核", "审计", "核查", "核对", "review", "audit", "verify")):
        tasks.append("review")

    neg_online = any(k in msg for k in ("不要联网", "不联网", "别联网", "勿联网", "离线"))
    want_refresh_news = (not neg_online) and any(k in msg for k in ("检索新闻", "抓新闻", "查公告", "拉取公告", "自动检索"))
    want_online_hint = (not neg_online) and any(k in msg for k in ("联网", "实盘", "最新行情"))
    want_two_factor = any(k in msg for k in ("双因子", "多因子", "同时控制"))

    # Strict offline lock: prompt text can NEVER override explicit offline=True!
    effective_offline = bool(offline)
    online_blocked_note = None
    if effective_offline and (want_online_hint or want_refresh_news):
        online_blocked_note = "当前处于「离线快照复算」模式，已严格禁止任何行情或新闻联网请求；如需联网取数请手动切换顶部模式按钮。"

    if unsupported_task and not tasks:
        tasks = ["unsupported"]
    elif not tasks:
        if any(k in msg for k in ("什么意思", "怎么理解", "解释一下", "为什么", "区别", "如何复算", "复现", "总结")):
            tasks = ["followup"]
        elif stock or event_date or window or price_basis or market or industry:
            tasks = ["attribution"]
        else:
            tasks = ["attribution"]

    default_case_id = active_case_id
    active_info = {
        "stock": None, "market": None, "industry": None,
        "event_date": None, "window": 120, "price_basis": "price_return",
    }
    if default_case_id and project_root and (project_root / "cases" / default_case_id / "case_config.json").exists():
        active_info = _read_case_request_info(Case(project_root / "cases" / default_case_id))

    clarification_needed = None
    if stock and stock.get("known") is False and effective_offline:
        cand_code = stock["instrument"].split(".")[0]
        has_existing = False
        if project_root and (project_root / "cases").exists():
            has_existing = any(p.name.startswith(cand_code + "_") for p in (project_root / "cases").iterdir() if p.is_dir())
        if not has_existing:
            clarification_needed = f"未在本地标的字典中找到代码 `{stock['instrument']}`，请先确认证券代码与名称，或切换为「🌐 联网日线取数」模式查询。"

    current = active_info.get("stock")
    if stock and (not current or current["instrument"] != stock["instrument"]):
        # Never transfer another company's event, benchmark or estimation settings.
        default_case_id = None
        active_info = {}
        current = None

    if not stock:
        # Reuse a case only for a narrow set of unambiguous continuations.
        tail = _DATE_TOKEN_RE.sub("", msg)
        tail = _WIN_RE.sub("", tail.lower())
        tail = re.sub(r"请|不要联网|不联网|离线|当前案例|这个案例|上一个案例|该股|这只股票|上次结果|"
                      r"怎么理解|解释一下|什么意思|为什么|复核|复算|复现|总结|重新做|重新|重做|再做|切换为|换到|换成|"
                      r"含息|价格收益|口径|基准|沪深300|创业板指|归因|估计窗口|窗口|分析|波动率|预测|"
                      r"残差|贡献|β|beta|[，。？！、,.!?：:\s]", "", tail)
        if not current or tail or not msg.strip(" ，。？！,.!?"):
            clarification_needed = "没有确认研究对象。请在同一条消息中提供股票代码和研究日期（YYYY-MM-DD），或先从左侧选择案例。研究政策效应可使用面板数据入口。"
    if not clarification_needed and not event_date and (not current or re.search("今天|昨日|昨天|今日|最新", msg)):
        clarification_needed = "请把股票代码和具体研究日期（YYYY-MM-DD）一起发来，以免误用历史行情。"

    return {
        "tasks": tasks,
        "stock": stock,
        "market": market,
        "industry": industry,
        "event_date": event_date,
        "window": window,
        "price_basis": price_basis,
        "input_error": input_error,
        "unsupported_task": unsupported_task,
        "clarification_needed": clarification_needed,
        "want_refresh_news": want_refresh_news,
        "want_two_factor": want_two_factor,
        "offline": effective_offline,
        "online_blocked_note": online_blocked_note,
        "default_case_id": default_case_id,
        "active_info": active_info,
    }


def _write_case_specs(case: Case, question: str, tasks: list[str], cfg: dict, stock_info: dict | None,
                      market_info: dict | None = None, industry_info: dict | None = None) -> None:
    if case.research_spec_path.exists() and case.root.name == "300308_2026-12-18":
        return
    task_map = {
        "describe": ("描述", "波动率、偏度、峰度、最大回撤"),
        "attribution": ("归因", "市场联动贡献、截距、未解释残差、稳健性检验"),
        "forecast": ("预测", "样本外波动率预测与 95% 区间（EWMA / GARCH / HAR-r² 代理）"),
        "did": ("因果推断", "事件窗 AR/CAR、动态 DID、事前联合检验与识别阻塞项披露"),
        "var": ("动态冲击", "ADF 平稳性、Granger 检验、Cholesky SVAR 脉冲响应"),
    }
    rows = [
        f"| {task_map[t][0]} | `{t}` | {task_map[t][1]} |"
        for t in tasks if t in task_map
    ] or ["| 归因 | `attribution` | 市场模型分解与异常程度 |"]
    mkt_txt = f"{(market_info or {}).get('name', cfg.get('market_name', '沪深300'))}（{(market_info or {}).get('instrument', '')}）"
    ind_txt = f"{(industry_info or {}).get('name', cfg.get('industry_name', '—'))}（{(industry_info or {}).get('instrument', '—')}）" if industry_info else "—"
    spec = "\n".join([
        f"# 研究规格 — {cfg.get('stock_name', '个股')}（{cfg.get('case_id')}）",
        "",
        "- 状态：confirmed（由 Econometric Agent 编排器根据用户提问自动生成）",
        f"- 原始问题：{question}",
        f"- 标的：{cfg.get('stock_name', '个股')}（{(stock_info or {}).get('instrument', '')}）",
        f"- 事件日 T：{cfg.get('event_date')}",
        f"- 主窗口：{cfg.get('main_window')} 个有效区间；敏感性窗口：{cfg.get('sensitivity_windows')}",
        f"- 比较对象：{mkt_txt}（主基准）；行业基准：{ind_txt}",
        f"- 价格口径：`{cfg.get('price_basis')}`；信息截止时间：`{cfg.get('close_time', '15:00')} ({cfg.get('timezone', 'Asia/Shanghai')})`",
        "",
        "## 任务拆解",
        "",
        "| 类型 | 模块 | 可交付结果 |",
        "| --- | --- | --- |",
        *rows,
        "",
    ])
    case.research_spec_path.write_text(spec, encoding="utf-8")

    if not case.identification_path.exists():
        ident = "\n".join([
            f"# 识别说明 — {cfg.get('stock_name', '个股')}（{cfg.get('case_id')}）",
            "",
            "## 目标量与方法",
            f"- 单指数市场模型：`stock_return = alpha + beta * market_return + eps`（HAC 标准误，主窗口 {cfg.get('main_window')} 日）",
            "- 扩展检验：60/250 日窗口、classical/HC3 标准误、零截距、行业基准、同行等权基准及市场+行业双因子 OLS。",
            "",
            "## 模型不能回答什么",
            "- 市场模型残差混杂了行业波动、公司特有信息与随机噪音，不能直接认定为新闻因果效应。",
            "- 若缺少精确时分（`time_unknown`）或为收盘后公告（`after_event`），不得用于解释当日涨跌。",
            "",
        ])
        case.identification_path.write_text(ident, encoding="utf-8")


def _build_case_id(stock_inst: str, event_date: str, market_inst: str,
                   industry_inst: str | None, default_ind_inst: str | None,
                   window: int, price_basis: str) -> str:
    parts = [stock_inst.split(".")[0], event_date]
    if market_inst != "000300.SH":
        parts.append(f"mkt{market_inst.split('.')[0]}")
    if industry_inst and industry_inst != (default_ind_inst or ""):
        parts.append(f"ind{industry_inst.split('.')[0]}")
    if int(window) != 120:
        parts.append(f"w{int(window)}")
    if price_basis == "total_return":
        parts.append("total")
    return "_".join(parts)


def _select_or_create_case(project_root: Path, parsed: dict) -> tuple[Case, bool, str, dict, dict, dict | None]:
    """Resolve full 6-tuple of parameters inheriting from active case without silent drift."""
    cases_dir = project_root / "cases"
    cases_dir.mkdir(parents=True, exist_ok=True)
    default_id = parsed["default_case_id"]
    default_case = Case(cases_dir / default_id) if default_id else None
    active = parsed.get("active_info") or {}

    target_stock = parsed["stock"] or active.get("stock")
    if parsed.get("clarification_needed") or not target_stock:
        raise ValueError("请确认研究标的和日期")
    stock_changed = (active.get("stock") is None) or (target_stock["instrument"].upper() != active["stock"]["instrument"].upper())
    target_date = parsed["event_date"] or active.get("event_date")
    target_market = parsed["market"] or active.get("market") or {"instrument": "000300.SH", "name": "沪深300"}
    if parsed["industry"] is not None:
        target_industry = parsed["industry"]
    elif not stock_changed and active.get("industry") is not None:
        target_industry = active["industry"]
    elif target_stock.get("industry"):
        target_industry = {"instrument": target_stock["industry"], "name": target_stock.get("industry_name") or target_stock["industry"]}
    else:
        target_industry = None
    target_window = int(parsed["window"] if parsed["window"] is not None else (active.get("window") or 120))
    target_basis = str(parsed["price_basis"] or active.get("price_basis") or "price_return")

    # Reuse active/default case ONLY if ALL 6 parameters match!
    if default_case and default_case.config_path.exists() and active.get("stock") is not None:
        active_ind_inst = (active["industry"] or {}).get("instrument", "")
        target_ind_inst = (target_industry or {}).get("instrument", "")
        all_match = (
            target_stock["instrument"].upper() == active["stock"]["instrument"].upper()
            and target_date == str(active.get("event_date") or "")
            and target_market["instrument"].upper() == (active.get("market") or {}).get("instrument", "").upper()
            and target_ind_inst.upper() == active_ind_inst.upper()
            and target_window == int(active.get("window") or 120)
            and target_basis == str(active.get("price_basis") or "price_return")
        )
        if all_match:
            return default_case, False, f"沿用案例 `{default_id}`", target_stock, target_market, target_industry

    new_id = _build_case_id(
        target_stock["instrument"].upper(),
        target_date,
        target_market["instrument"].upper(),
        (target_industry or {}).get("instrument"),
        target_stock.get("industry"),
        target_window,
        target_basis,
    )
    new_dir = cases_dir / new_id
    nc = Case(new_dir)
    is_new = not nc.config_path.exists()

    T_ts = pd.Timestamp(target_date)
    start = (T_ts - pd.Timedelta(days=420)).strftime("%Y-%m-%d")
    cfg = nc.load_config() if nc.config_path.exists() else {}
    cfg.update({
        "case_id": new_id,
        "event_date": target_date,
        "main_window": target_window,
        "sensitivity_windows": cfg.get("sensitivity_windows") or [60, 250],
        "se_type": cfg.get("se_type") or "hac",
        "price_basis": target_basis,
        "product": "daily_price",
        "stock_name": target_stock["name"],
        "market_name": target_market["name"],
        "industry_name": (target_industry or {}).get("name") or "行业指数",
    })
    common = dict(
        frequency="1d", unit="decimal", timezone="Asia/Shanghai",
        price_basis=target_basis, available_by="trading_day_close",
        provider_preference="openbb,akshare,yfinance",
    )
    rows = [
        dict(variable="stock_return", instrument=target_stock["instrument"], asset_class="equity", market="CN",
             start_date=start, end_date=target_date, required=True,
             purpose="被解释变量：个股日收益率", missing_handling="暂停归因，核验代码、停牌及价格口径", **common),
        dict(variable="market_return", instrument=target_market["instrument"], asset_class="index", market="CN",
             start_date=start, end_date=target_date, required=True,
             purpose="市场基准：宽基指数日收益率", missing_handling="缺失时只报告个股涨跌，不能估计市场贡献", **common),
    ]
    if target_industry:
        rows.append(dict(variable="industry_return", instrument=target_industry["instrument"], asset_class="index", market="CN",
                         start_date=start, end_date=target_date, required=False,
                         purpose="行业基准：检查行业共同波动", missing_handling="保留主分析，注明未完成行业检验", **common))
    peers = [p["instrument"] for p in target_stock.get("peers", []) if p["instrument"] != target_stock["instrument"]]
    if peers:
        rows.append(dict(variable="peer_return", instrument=";".join(peers), asset_class="peer_portfolio", market="CN",
                         start_date=start, end_date=target_date, required=False,
                         purpose="同行等权基准（剔除个股自身）", missing_handling="保留主分析，注明未完成同行检验", **common))

    new_dir.mkdir(parents=True, exist_ok=True)
    nc.save_config(cfg)
    schemas.write_request(nc.request_path, rows)
    (new_dir / "inputs").mkdir(exist_ok=True)
    if not nc.events_input_path.exists():
        if default_case and default_case.events_input_path.exists() and not stock_changed and target_date == str(active.get("event_date") or ""):
            shutil.copy2(default_case.events_input_path, nc.events_input_path)
        else:
            pd.DataFrame(columns=news.EVENT_INPUT_COLUMNS).to_csv(nc.events_input_path, index=False, encoding="utf-8")

    # Copy ONLY manifest rows whose (variable, instrument) and price_basis match the new request!
    if default_case and default_case.manifest_path.exists() and not nc.manifest_path.exists():
        old_m = schemas.read_manifest(default_case.manifest_path)
        req_pairs = {(r["variable"], r["instrument"].upper()): r for r in rows}
        kept_rows = []
        for _, mr in old_m[old_m["status"] == "ok"].iterrows():
            key = (str(mr["variable"]), str(mr["instrument"]).strip().upper())
            if key not in req_pairs:
                continue
            r_spec = req_pairs[key]
            if target_basis == "total_return" and r_spec["asset_class"] == "equity" and str(mr.get("provider", "")).lower() == "akshare":
                continue
            kept_rows.append(mr.to_dict())
        if kept_rows:
            schemas.write_manifest(nc.manifest_path, pd.DataFrame(kept_rows, columns=schemas.MANIFEST_COLUMNS))

    note = f"{'新建' if is_new else '切换至'}案例 `{new_id}`（{target_stock['name']} · {target_date} · 基准 {target_market['name']} · 口径 {target_basis} · 窗口 {target_window}）"
    return nc, is_new, note, target_stock, target_market, target_industry


def build_artifact_context(case: Case, ext_results: dict[str, dict], review_out: dict | None) -> str:
    parts: list[str] = []
    if case.data_status_path.exists():
        st = case.read_json(case.data_status_path)
        parts.append(f"【data_status.json】\n{json.dumps(st, ensure_ascii=False, indent=2)}")
    if case.report_path.exists():
        parts.append(f"【report.md】\n{case.report_path.read_text(encoding='utf-8')[:6500]}")
    for tname, res in ext_results.items():
        rpath = (res.get("artifacts") or {}).get("report")
        if rpath and Path(rpath).exists():
            parts.append(f"【extended/{tname}_report.md】\n{Path(rpath).read_text(encoding='utf-8')[:2500]}")
    if review_out:
        summary = {
            "review_mode": review_out.get("review_mode", "deterministic_rule_engine"),
            "overall_pass": review_out["overall_pass"],
            "data_auditor": review_out["data_auditor"]["verdict"],
            "compute_verifier": review_out["compute_verifier"]["verdict"],
            "method_reviewer": review_out["method_reviewer"]["verdict"],
            "blocking": review_out["total_blocking"],
        }
        parts.append(f"【auto_review.json 摘要】\n{json.dumps(summary, ensure_ascii=False, indent=2)}")
    return "\n\n".join(parts)


def _builtin_reply(case: Case, parsed: dict, case_note: str, ext_results: dict[str, dict],
                   review_out: dict | None, paused_reason: str | None = None,
                   news_manifest: dict | None = None) -> str:
    cfg = case.load_config() if case.config_path.exists() else {"case_id": case.root.name}
    if paused_reason:
        return "\n".join([
            f"### ⛔ 数据质量门控已暂停（`{cfg.get('case_id')}`）",
            "",
            f"- 请求事件日：`{cfg.get('event_date')}`；价格口径：`{cfg.get('price_basis')}`",
            f"- 原因：`{paused_reason}`",
            "- 按设计稿 §2.2 停机条件：**不输出归因数字、不将缺失市场贡献填零、不沿用旧报告或旧图表。**",
            "- 建议：切换顶部为 **「🌐 联网日线取数」** 后重试，或在右侧「数据检查」标签查看缺失细节。",
        ])

    lines = [f"### 研究结论 — {cfg.get('stock_name', '个股')}（{cfg.get('event_date')}）", "", f"> {case_note}", ""]
    if parsed.get("online_blocked_note"):
        lines += [f"> ⚠️ {parsed['online_blocked_note']}", ""]

    if news_manifest:
        nms = news_manifest.get("status")
        if nms == "all_failed":
            lines += [f"> ⚠️ **新闻/公告自动检索失败**（{'; '.join(news_manifest.get('errors') or [])}），**不能据此认定当日无公告**。", ""]
        elif nms == "partial_failed":
            lines += [f"> ⚠️ 部分新闻源检索失败（{'; '.join(news_manifest.get('errors') or [])}）。", ""]

    if "attribution" in parsed["tasks"] and case.ledger_path.exists():
        v = inspect_case_validity(case)
        m = v.get("adopted_row")
        if m is not None:
            ledger = schemas.read_ledger(case.ledger_path)
            bid = str(m.get("batch_id") or "").strip()
            batch = ledger[(ledger["batch_id"].astype(str) == bid) & (ledger["status"] == "ok")] if bid else ledger[ledger["status"] == "ok"]
            lag_txt = str(int(float(m["se_lag"]))) if (m.get("se_lag") is not None and pd.notna(m["se_lag"])) else "—"
            lines += [
                f"**{cfg.get('event_date')} {cfg.get('stock_name')}收益率：{float(m['actual_return'])*100:+.2f}%**（复合快照 `{m['snapshot_id']}`，主模型 `{m['run_id']}`，n={int(m['n'])}，{str(m['se_type']).upper()} 滞后 {lag_txt}，口径 `{cfg.get('price_basis')}`）",
                "",
                "| 分解项 | 数值 | 说明 |",
                "| --- | ---: | --- |",
                f"| {cfg.get('market_name', '沪深300')}联动贡献 | {float(m['benchmark_contribution'])*100:+.2f} 个百分点 | β={float(m['beta']):.3f}（95% CI {float(m['beta_ci_low']):.3f}–{float(m['beta_ci_high']):.3f}）|",
                f"| 截距项 | {float(m['intercept_contribution'])*100:+.2f} 个百分点 | 估计期平均漂移 |",
                f"| 未解释部分（残差） | {float(m['unexplained_return'])*100:+.2f} 个百分点 | 双侧 p={float(m['p_value']):.3f}，第 {float(m['residual_percentile'])*100:.0f} 百分位 |",
                f"| 合计（实际收益） | {float(m['actual_return'])*100:+.2f}% | 三项恒等相加 |",
                "",
            ]
            if parsed.get("mode") in ("deep","expert") and bid and not batch.empty:
                vals = pd.to_numeric(batch["unexplained_return"], errors="coerce").dropna()*100
                if not vals.empty:
                    sign = "有正有负，方向依赖模型设定" if vals.min()<0<vals.max() else "未观察到正负反转"
                    lines += [f"**稳健性对照** 本批次 {len(vals)} 个有效设定的残差范围为 {vals.min():+.2f} 至 {vals.max():+.2f} 个百分点，{sign}。", ""]
                if parsed["mode"]=="expert":
                    lines += ["| 基准 | 窗口 | 样本量 | β | 残差 p 值 |","|---|---:|---:|---:|---:|"]
                    for _, row in batch.iterrows():
                        lines.append(f"| {row['benchmark']} | {row['window']} | {row['n']} | {float(row['beta']):.3f} | {float(row['p_value']):.4f} |")
                    lines.append("")
            ind = batch[batch["benchmark"] == "industry"]
            if not ind.empty:
                z = ind.iloc[-1]
                flip = "（**方向与主设定相反！结论依赖比较对象**）" if np.sign(float(z["unexplained_return"])) != np.sign(float(m["unexplained_return"])) else ""
                lines.append(
                    f"- **行业基准对比（{cfg.get('industry_name', '行业指数')}）**：基准贡献 {float(z['benchmark_contribution'])*100:+.2f} 个百分点，"
                    f"未解释部分 {float(z['unexplained_return'])*100:+.2f} 个百分点（p={float(z['p_value']):.3f}）{flip}。"
                )
            lines += ["", "![当日收益分解](figures/decomposition.png)", "![历史残差分布](figures/residual_distribution.png)", ""]

    for task, res in ext_results.items():
        if task == "describe":
            v20 = res.get("annualized_vol_20d")
            lines += [
                "#### 📊 描述性波动率统计",
                f"- 20日年化波动率：{f'{v20*100:.2f}%' if v20 is not None else '—'}；最大回撤：{res['max_drawdown']*100:.2f}%；当日收益 z={res['event_zscore']:.2f}",
                "![滚动波动率](figures/volatility_regime.png)",
                "",
            ]
        elif task == "forecast":
            rf = res["recommended_forecast"]
            lines += [
                "#### 🔮 样本外波动率预测（严格无前视）",
                f"- 按 OOS QLIKE 优选模型：**`{rf['model']}`**，预测下一交易日日波动率 **{rf['next_daily_vol']*100:.2f}%**（年化 {rf['next_annualized_vol']*100:.1f}%）",
                f"- 95% 单日收益区间：**[{rf['ret_95_low']*100:+.2f}%, {rf['ret_95_high']*100:+.2f}%]**",
                "- 注：HAR-r² 采用日收益率平方作为已实现方差代理。",
                "![波动率预测对比](figures/volatility_forecast.png)",
                "",
            ]
        elif task == "did":
            lines += [
                "#### ⚖️ 新闻归因与 DID 因果识别检验",
                f"- 识别判定：**{res['identification_verdict_cn']}**（`{res['identification_verdict']}`）",
                f"- 事件信息核验：当日可得 {res['same_session_events']} 条，盘后顺延 {res['after_event_events']} 条，时分不明 {res['time_unknown_events']} 条",
            ]
            if res.get("identification_blockers"):
                lines += [f"- 阻塞项：`{b}`" for b in res["identification_blockers"][:5]]
            lines += ["![事件研究与DID](figures/did_event_study.png)", ""]
        elif task == "var":
            lines += [
                "#### 📈 动态 VAR / Cholesky SVAR 冲击响应",
                f"- 变量：`{' -> '.join(res['variables'])}`；AIC 最优滞后阶数：{res['selected_lag_aic']}；稳定性：{'稳定' if res['stable'] else '不稳定'}",
                "![VAR脉冲响应](figures/var_irf.png)",
                "",
            ]

    if review_out:
        lines += [
            "#### ✅ 三类规则复核结果（确定性 Python 规则引擎，非外部大模型审稿）",
            f"- `data-auditor`：{review_out['data_auditor']['verdict']}",
            f"- `compute-verifier`：{review_out['compute_verifier']['verdict']}",
            f"- `method-reviewer`：{review_out['method_reviewer']['verdict']}",
        ]
    lines += ["", "_提示：可在右侧「产物面板」查看完整报告、敏感性、模型台账与复核范围说明。_"]
    return "\n".join(lines)


def _sync_existing_extended(case: Case, *, is_paused: bool, already_ran: set[str]) -> None:
    if not case.extended_dir.exists():
        return
    if is_paused:
        for p in case.extended_dir.glob("*"):
            if p.is_file():
                p.unlink()
        return
    for name, fn in (
        ("describe", models.run_descriptive_analysis),
        ("forecast", models.run_volatility_forecast),
        ("did", models.run_causal_event_study),
        ("var", models.run_var_for_case),
    ):
        if name in already_ran:
            continue
        jp = case.extended_dir / f"{name}.json"
        if jp.exists():
            try:
                fn(case)
            except Exception:  # noqa: BLE001
                jp.unlink(missing_ok=True)
                (case.extended_dir / f"{name}_report.md").unlink(missing_ok=True)






async def run_chat_stream(
    *,
    project_root: Path,
    message: str,
    history: list[dict] | None = None,
    model_config: ModelConfig | None = None,
    active_case_id: str | None = None,
    offline: bool = True,
    case_payload_builder=None,
    ima_options=None,
    mode="daily",
    conversation_id: str | None = None,
    client_context: dict | None = None,
) -> AsyncIterator[dict]:

    """Stream one checkpointed research graph. Credentials stay outside state."""
    cfg_model = model_config or ModelConfig()

    # Per-invocation closures keep private excerpts and credentials out of SQLite.
    evidence_rows = []
    research={"docs":[],"rounds":[],"status":"off"}
    local_pdfs=bool(ima_options and ima_options.get("pdfs"))
    study_only=bool(ima_options and ima_options.get("study_only"))
    no_network=bool(re.search(r"不(?:要)?联网|别联网|勿联网|离线|禁止联网|offline",message,re.I))
    def card(decisions):
        return {"rows":evidence_rows,"decisions":decisions,"research":research}
    def stage(name,status,text):
        emit({"type":"stage","stage":name,"status":status,"detail":text})

    panel_input=(ima_options or {}).get("panel")
    panel_spec={}
    checks = {}

    from . import intake

    async def classify(state: ResearchState):
        stage("intake","running",intake.MODES[mode]+" · 理解研究目标")
        if panel_input:
            stage("intake","done",intake.MODES[mode]+" · 校验上传数据后再估计")
            return {"route":"panel_check","parsed":{"tasks":["did"],"offline":True}}
        writer=mode=="deep" and agent_chat.supports_agent(cfg_model)
        local_pilot=False
        if mode=="deep" and not no_network and not writer and not offline and not ima_options:
            from ..datahub import pilot
            try:
                pilot.select(message,pilot.plan(message)[2])
                local_pilot=True
            except (ValueError,pilot.Stop):
                local_pilot=bool(re.search("初步回归|预回归|探索性回归",message))
        if mode=="deep" and not no_network and (writer or local_pilot):
            from ..datahub.pilot import EXCLUDE
            from .proposal import run as draft_proposal
            stage("intake","done","深度研究 · Research Proposal")
            coverage,archive="",""
            pilot_result=None if re.search(EXCLUDE,message) else {}
            if not offline and (not ima_options or ima_options.get("share")):
                from ..datahub.collect import collect
                try:
                    coverage,archive=await collect(message,project_root,stage,pilot_result=pilot_result)
                except Exception:
                    coverage="本轮数据接口异常，数据可得性未核实。"
                    stage("data","warning",coverage)
            pilot_text=(pilot_result or {}).get("report","")
            if writer:
                answer,status=await draft_proposal(message,cfg_model,ima_options,stage,history,coverage=coverage,pilot_text=pilot_text)
            else:
                answer,status="# 初步实证研究报告","complete" if pilot_text else "partial"
            if pilot_text:
                answer+="\n\n## 初步回归\n\n"+pilot_text
                if not pilot_result["estimated"]:
                    status="partial"
            if coverage:
                answer+="\n\n## 数据获取与样本覆盖\n\n"+coverage
                if not archive or any(" 行，" not in line for line in coverage.splitlines() if line.startswith("- ")):
                    status="partial"
            emit({"type":"planning","domain":"proposal","archive":archive,"mode":"deep","action":None,"status":status})
            emit({"type":"token","text":answer})
            return {"route":status,"parsed":{"tasks":["proposal"],"offline":offline}}
        if mode=="deep" and not panel_input:
            stage("proposal","warning","未启用可用模型或已指定禁止联网，仅执行原有本地流程")
            emit({"type":"token","text":"本轮未启用计划书写作。请选择支持生成的模型并允许模型调用。以下仅为已有分析。\n\n"})
        parsed = parse_user_request(message,active_case_id=active_case_id,project_root=project_root,offline=offline or no_network)
        # v0.8: with a tool-capable model, the research agent plans, calls tools and writes the answer.
        if not ima_options and not agent_chat.supports_agent(cfg_model) and re.search(r"策略|回测|择时|自主编程|自主研究",message):
            stage("intake","warning","自主研究需要可调用工具的模型")
            emit({"type":"planning","domain":"other","mode":mode,"action":None,"status":"needs_input"})
            emit({"type":"token","text":"本轮没有执行研究。请在模型设置中选择支持工具调用的模型或本地模型，内置计算引擎不能自行设计研究或编写代码。"})
            return {"route":"stop","parsed":{"tasks":["agent"],"offline":offline}}
        if (agent_chat.use_agent(cfg_model, message=message, parsed=parsed, kind=intake.domain(message,parsed,None),
                                ima_options=ima_options, panel_input=panel_input,
                                active_case_id=active_case_id) and not no_network):
            if parsed.get("input_error"):
                stage("intake","done",f"{intake.MODES[mode]} · 输入需要修正")
                emit({"type":"planning","domain":"other","mode":mode,"action":None,"status":"invalid"})
                emit({"type":"token","text":"### ⚠️ 输入参数错误\n\n"+parsed["input_error"]})
                return {"route":"stop","parsed":{"tasks":["invalid"],"offline":True}}
            stage("intake","done",f"{intake.MODES[mode]} · 研究代理 · {cfg_model.name}")
            agent = ResearchAgent(cfg_model, project_root, offline=offline, mode=mode, emit=stage)
            try:
                out = await agent.run(message, history=[h for h in (history or []) if isinstance(h, dict)],
                                      memory=agent_chat.MEMORY.get(conversation_id))
            except Exception as exc:  # noqa: BLE001
                stage("agent","warning",f"研究代理失败：{type(exc).__name__}: {str(exc)[:160]}")
                if mode == "daily":
                    from .. import daily as daily_engine
                    d_intent = daily_engine.classify_daily_intent(message, parsed=parsed, active_case_id=active_case_id)
                    if d_intent:
                        stage("daily_fallback", "running", "外部模型不可用，已切换本地确定性日常引擎完成数据建模与出图")
                        d_out = await asyncio.to_thread(
                            daily_engine.run_daily_auto, message, project_root,
                            intent=d_intent, parsed=parsed, offline=offline or no_network, emit=stage,
                        )
                        st_d = d_out.get("status", "complete" if d_out.get("ok") else "unavailable")
                        d_domain = "stock" if d_intent in ("market", "stock") else ("bond" if "国债" in message or "美债" in message else "macro")
                        emit({"type": "planning", "domain": d_domain, "mode": mode, "action": None, "status": st_d})
                        emit({"type": "token", "text": f"> ℹ️ 外部模型接口暂不可用（{type(exc).__name__}），以下由本地确定性多模型引擎直接计算生成：\n\n" + d_out["markdown"]})
                        return {"route": "complete" if st_d == "complete" else ("partial" if st_d == "partial" else "stop"),
                                "parsed": {"tasks": ["daily_" + d_intent], "offline": offline or no_network}}
                emit({"type":"planning","domain":"other","mode":mode,"action":None,"status":"error"})
                emit({"type":"token","text":f"> ⚠️ 模型调用失败（{type(exc).__name__}: {str(exc)[:200]}）。"
                      "请检查模型配置后重试，或切换到其他模型。"})
                return {"route":"stop","parsed":{"tasks":["agent"],"offline":offline}}
            agent_chat.MEMORY.add(conversation_id, out["memory"])
            emit({"type":"planning","domain":"other","mode":mode,"action":None,
                  "status":"complete" if out["status"]=="complete" else "partial","agent_run":out["run_id"]})
            stage("scope","done" if out["status"]=="complete" else "warning",
                  "研究代理 · 已完成检查" if out["status"]=="complete" else "研究代理 · 部分结果，详见说明")
            emit({"type":"token","text":out["answer"]})
            return {"route":"complete" if out["status"]=="complete" else "partial","parsed":{"tasks":["agent"],"offline":offline}}
        # Daily Mode deterministic visual & multi-model fast path (when builtin engine is selected)
        if mode == "daily" and not study_only and not panel_input and not ima_options:
            from .. import daily as daily_engine
            d_intent = daily_engine.classify_daily_intent(message, parsed=parsed, active_case_id=active_case_id)
            if d_intent and not parsed.get("input_error"):
                stage("intake", "done", f"日常使用 · 直观图表与多模型分析 ({d_intent})")
                d_out = await asyncio.to_thread(
                    daily_engine.run_daily_auto, message, project_root,
                    intent=d_intent, parsed=parsed, offline=offline or no_network, emit=stage,
                )
                st_d = d_out.get("status", "complete" if d_out.get("ok") else "unavailable")
                d_domain = "stock" if d_intent in ("market", "stock") else ("bond" if "国债" in message or "美债" in message else "macro")
                emit({"type": "planning", "domain": d_domain, "mode": mode, "action": None, "status": st_d})
                stage("scope", "done" if d_out.get("ok") else "warning",
                      "数据回归、图表与简明结论已生成" if d_out.get("ok") else "数据未就绪，已说明原因")
                emit({"type": "token", "text": d_out["markdown"]})
                return {"route": "complete" if st_d == "complete" else ("partial" if st_d == "partial" else "stop"),
                        "parsed": {"tasks": ["daily_" + d_intent], "offline": offline or no_network}}

        prev_ctx = hub_chat.STORE.get(conversation_id) if conversation_id else None
        proposal, origin = await intake.understand(message,mode,cfg_model,not no_network and not ima_options,
                                                   context=prev_ctx)
        kind = intake.domain(message,parsed,proposal)
        if origin == "本地识别" and cfg_model.protocol == "builtin" and not parsed["stock"]:
            origin = "本地规则（内置引擎理解能力有限，配置模型后可自主分析）"
        equity_words = re.search(r"股票|个股|大盘|股价|跌幅|涨幅|归因|跌了|涨了|波动率", message)
        stock_turn = kind == "stock" and (parsed["stock"] or equity_words or (active_case_id and len(message) <= 12))
        if re.search(r"隐含波动率|隐波|(?:规模|市值|价值|动量|大小盘)因子", message) and not parsed["stock"]:
            kind, stock_turn = "macro", False
        # One plan per turn. The same object is executed below; nothing re-plans from raw text.
        hub_plan = None
        if not study_only and not panel_input and not stock_turn and kind not in ("paper", "file"):
            hub_plan = hub_chat.plan_turn(message, conversation_id,
                                          proposal=proposal.slots() if proposal is not None else None,
                                          client_context=client_context)
            if hub_plan.input_error:
                emit({"type":"planning","domain":kind,"mode":mode,"action":None,"status":"invalid"})
                stage("intake","done",f"{intake.MODES[mode]} · 输入需要修正")
                stage("classify","paused",hub_plan.input_error)
                emit({"type":"token","text":"### ⚠️ 输入参数错误\n\n"+hub_plan.input_error+
                      ("\n\n已确认的研究条件保留不变，修正后直接回复即可。" if prev_ctx else "")})
                return {"route":"stop","parsed":{"tasks":["invalid"],"offline":True}}
            topical = bool(hub_plan.variables or hub_plan.event or hub_plan.documents or hub_plan.scenario
                           or hub_plan.edb
                           or hub_plan.slots.get("asset") or hub_plan.slots.get("subject") or hub_plan.slots.get("gaps"))
            relevant = topical and (hub_plan.task in ("explain","scenario") or hub_chat.applicable(hub_plan) or hub_plan.missing)
            if hub_plan.task == "explain" and not topical:
                relevant = False
            if kind in ("stock","other","concept","macro","bond","commodity","finance","policy") and relevant and not (kind=="concept" and hub_plan.task!="explain" and not hub_chat.applicable(hub_plan)):
                if hub_plan.task in ("explain",):
                    kind = "concept" if kind in ("stock","other") else kind
                elif hub_plan.region:
                    kind = "regional"
                elif hub_plan.task == "documents":
                    kind = "documents"
                elif hub_plan.slots.get("asset") == "bond":
                    kind = "bond"
                elif kind in ("stock","other"):
                    kind = "macro"
            else:
                hub_plan = None
        stage("intake","done",f"{intake.MODES[mode]} · {intake.DOMAINS[kind]} · {origin}")
        if hub_plan is not None and kind not in ("paper","file") and not (kind=="policy" and ima_options):
            from .answer import explain as explain_text, scenario as scenario_text
            text, action = intake.guide(message,kind,mode,proposal)
            stage("plan","done",hub_chat.describe(hub_plan))
            if hub_plan.task == "explain":
                emit({"type":"planning","domain":kind,"mode":mode,"action":None,"status":"complete","plan":hub_plan.slots})
                stage("scope","done","原理解释 · 未查询行情")
                emit({"type":"token","text":explain_text(message,mode)})
                return {"route":"complete","parsed":{"tasks":["explain"],"offline":True}}
            if hub_plan.task == "scenario":
                emit({"type":"planning","domain":kind,"mode":mode,"action":None,"status":"complete","plan":hub_plan.slots})
                stage("scope","done","假设情景 · 未核实实际决议")
                emit({"type":"token","text":scenario_text(hub_plan,mode)})
                return {"route":"complete","parsed":{"tasks":["scenario"],"offline":True}}
            if hub_plan.missing:
                emit({"type":"planning","domain":kind,"mode":mode,"action":"bond" if kind=="bond" else action,
                      "status":"needs_input","plan":hub_plan.slots})
                stage("scope","paused","待补充条件 · " + "；".join(hub_plan.missing)[:120])
                msg = hub_chat.clarify(hub_plan)
                if mode != "daily":
                    msg += "\n\n" + text
                if mode == "expert":
                    # A missing date or tenor does not block a design: gate 1 can be filled in there.
                    # `action` is kept: the upload / bond button must not disappear.
                    msg += ("\n\n**进入门1** 也可以点下方「进入专家流程」，在设计页里直接填齐条件并锁定设计。")
                    emit({"type":"planning","domain":kind,"mode":mode,
                          "action":"bond" if kind=="bond" else action,
                          "gate1":True,"status":"needs_input","plan":hub_plan.slots,"question":message[:2000]})
                emit({"type":"token","text":msg})
                return {"route":"stop","parsed":{"tasks":[kind],"offline":True}}
            hub_out = await hub_chat.answer(hub_plan, project_root, offline=offline or no_network, emit_stage=stage)
            status = hub_out["status"]
            emit({"type":"planning","domain":kind,"mode":mode,"action":None if hub_out["run_id"] else action,
                  "status":status,"plan":hub_plan.slots})
            if hub_out["run_id"]:
                label = {"complete":"联网取数与描述分析 · 未做因果估计","partial":"部分完成 · 见缺口说明",
                         "unavailable":"核心数据不可用"}[status]
                stage("scope","done" if status=="complete" else "warning",label)
                text_out = hub_out["md"]
                # Descriptive results answer what happened, not what caused it. In academic expert
                # mode the causal question needs a design, so offer gate 1 next to the description.
                # `action` stays as it was: it drives the upload button, which must not disappear.
                if mode == "expert":
                    text_out += ("\n\n**进入门1** 以上是描述性结果，不能识别因果。"
                                 "要回答「影响多大」，点下方「进入专家流程」锁定研究设计；"
                                 "设计确认、数据检查通过后才估计。")
                    emit({"type":"planning","domain":kind,"mode":mode,"action":None,
                          "gate1":True,"status":status,"plan":hub_plan.slots,"question":message[:2000]})
                emit({"type":"token","text":text_out})
                return {"route":"complete" if status=="complete" else ("partial" if status=="partial" else "stop"),
                        "parsed":{"tasks":[kind],"offline":offline or no_network}}
            stage("scope","paused","研究规划 · 尚未执行估计")
            text_out = hub_out["md"]
            if mode == "expert" and kind not in ("concept", "paper"):
                text_out += ("\n\n**进入门1** 这个问题需要识别策略才能回答。"
                             "点下方「进入专家流程」会打开设计页并带上你的问题；"
                             "设计锁定、数据检查通过后才估计。")
                emit({"type":"planning","domain":kind,"mode":mode,"action":action,
                      "gate1":True,"status":"needs_input","plan":hub_plan.slots,"question":message[:2000]})
            emit({"type":"token","text":text_out})
            return {"route":"stop","parsed":{"tasks":[kind],"offline":True}}
        if kind != "stock" and not study_only and not (kind=="policy" and ima_options):
            text, action = intake.guide(message,kind,mode,proposal)
            # The rule planner had nothing to plan with. Say what the catalogue can and
            # cannot measure instead of the "please supply an object, a goal and dates" template.
            understood = None
            if not ima_options and not panel_input:
                from . import vague
                understood = vague.understand(message, kind=kind, plan=hub_plan, mode=mode)
            if understood:
                text = understood
                from ..datahub import concepts as _concepts
                if _concepts.policy_terms(message):
                    action = "panel"  # the answer offers an upload; make the button available
                gate1 = mode == "expert"
                if gate1:
                    # The answer names the data gap; gate 1 is where the user decides how to close it.
                    # The upload button stays too: the user may prefer to attach data right here.
                    text += ("\n\n**进入门1** 点下方「进入专家流程」会打开设计页并带上你的问题，"
                             "可以在那里选定口径、上传面板数据并锁定设计。")
                emit({"type":"planning","domain":kind,"mode":mode,"action":action,"gate1":gate1,
                      "status":"needs_input","question":message[:2000]})
                stage("scope","paused","已理解问题 · 目录缺口与口径需确认")
            else:
                # Academic expert mode is where a question becomes a confirmed design, so point at
                # gate 1 with the question pre-filled instead of ending on a plan with no way forward.
                if mode == "expert" and kind not in ("concept", "paper"):
                    text += ("\n\n**进入门1** 这个问题需要识别策略才能回答。"
                             "点下方「进入专家流程」会打开设计页并带上你的问题；"
                             "设计锁定、数据检查通过后才估计。")
                    emit({"type":"planning","domain":kind,"mode":mode,"action":action,"gate1":True,
                          "status":"needs_input","question":message[:2000]})
                    stage("scope","paused","待确认研究设计 · 可进入专家流程门1")
                else:
                    emit({"type":"planning","domain":kind,"mode":mode,"action":action})
                    stage("scope","done" if kind=="concept" else "paused",
                          "概念说明" if kind=="concept" else "研究规划 · 尚未执行估计")
            emit({"type":"token","text":text})
            return {"route":"complete" if kind=="concept" else "stop",
                    "parsed":{"tasks":[kind],"offline":True}}
        emit({"type":"planning","domain":kind,"mode":mode,"action":None})
        if kind=="stock" and parsed["stock"] and parsed["event_date"] and parsed["tasks"]==["followup"] and not active_case_id:
            parsed["tasks"]=["attribution"]
        # 1. Input validation (e.g. 2026-02-30) -> immediate clean pause, never HTTP 500
        if parsed.get("input_error"):
            emit({"type": "stage", "stage": "classify", "status": "paused", "detail": parsed["input_error"]})
            emit({"type": "token", "text": f"### ⚠️ 输入参数错误\n\n{parsed['input_error']}"})

            return {"route":"stop"}

        if not study_only and parsed.get("unsupported_task") == "price_prediction":
            emit({"type": "stage", "stage": "classify", "status": "warning", "detail": "任务不支持：点位/涨跌方向股价预测"})
            msg = (
                "### ⚠️ 任务范围说明：不支持直接预测明日股价点位或涨跌方向\n\n"
                "- 本系统严格区分 **波动率/风险区间预测** 与 **股价方向/点位预测**；"
                "目前未提供用于预测单日涨跌方向的 alpha 模型，不会拿波动率模型冒充股价预测。\n"
                "- 你可改为提问：\n"
                "  1. 「预测指定股票下一交易日的**波动率**（GARCH/EWMA/HAR-r²）」\n"
                "  2. 「分析指定股票某日收益的**市场归因分解**」"
            )
            emit({"type": "token", "text": msg})

            return {"route":"stop"}

        policy = not parsed["stock"] and re.search(r"政策|城市面板|企业面板|分期实施|交错实施|多期双重差分|staggered adoption", message, re.I)
        if not study_only and parsed.get("clarification_needed") and not (policy and ima_options):
            emit({"type": "stage", "stage": "classify", "status": "paused", "detail": parsed["clarification_needed"]})
            emit({"type": "token", "text": f"### ⏸ 需要确认标的身份\n\n{parsed['clarification_needed']}"})

            return {"route":"stop"}

        emit({
            "type": "stage", "stage": "classify", "status": "done",
            "detail": f"识别任务：{', '.join(parsed['tasks'])} | 行情模式：{'离线快照' if parsed['offline'] else '联网日线'}"
                      + (f" | {parsed['online_blocked_note']}" if parsed.get("online_blocked_note") else ""),
        })

        if study_only and local_pdfs and parsed["tasks"]==["attribution"] and not re.search("股价|个股|归因|大盘|基准|市场模型|收益率",message):
            parsed["tasks"]=["research_design"]
        search = bool(ima_options and (local_pdfs or rd.strategy(parsed["tasks"],message)))
        if search and not local_pdfs and re.search(r"不(?:要)?联网|别联网|勿联网|离线|禁止联网|不查文献|不要检索|offline",message,re.I):
            search=False
            emit({"type":"stage","stage":"literature","status":"warning","detail":"按提问要求已跳过 ima 检索"})
        if (study_only or (ima_options and ima_options.get("deep"))) and not search:
            emit({"type":"token","text":"本次未发起检索。可上传本机 PDF，或在问题中说明要研究的方法，例如事件研究或双重差分。"})
            return {"route":"stop"}
        return {"parsed":parsed,"route":"literature" if search else "plan"}

    def halt_panel(reason):
        stage("panel_status","paused",reason)
        emit({"type":"token","text":"面板估计已暂停。"+reason})
        emit({"type":"literature","evidence":card([])})
        return {"route":"paused"}

    async def panel_check(state: ResearchState):
        import csv
        stage("panel_check","running","检查列名、唯一键、处理时点与面板完整性")
        try:
            y,groups,times,cohorts=await asyncio.to_thread(panel.parse,panel_input["raw"])
        except ValueError as exc:
            return halt_panel(str(exc))
        except csv.Error:
            return halt_panel("CSV 结构不正确，请检查引号、分隔符和单元格长度。")
        h=panel_input["horizon"]
        if cohorts[-1]+h>times[-1]:
            return halt_panel(f"最后一个批次仅能观察至 +{times[-1]-cohorts[-1]} 期，请缩短窗口或补充数据。")
        sizes={g:list(groups.values()).count(g) for g in cohorts+[0]}
        if min(sizes.values())<2:
            return halt_panel("每批次需至少两个独立单位。为覆盖最后一个批次，本版还需至少两个从未处理单位。")
        panel_spec.update(executors=execution.LABELS,columns=["unit","period","first_treat","outcome"],
                          units=len(y),periods=len(times),cohorts=len(cohorts),never=sizes[0],horizon=h,
                          baseline="g-1",balanced=True,weight="cohort size",covariates=False)
        stage("panel_check","done",f"{len(y)} 个单位，{len(times)} 期，{len(cohorts)} 个批次；未向模型发送数据行")
        if panel_input["method"]=="reviewed":
            if no_network or cfg_model.protocol=="builtin":
                return halt_panel("需要本轮允许使用已配置模型审稿，或改选明确的离线模板。")
            return {"route":"literature"}
        return {"route":"panel_run"}

    async def panel_run(state: ResearchState):
        stage("panel_estimate","running","核对执行方法，估计批次效应并复算四组均值")
        try:
            view=await asyncio.to_thread(execution.deliver,panel_input,research)
        except ValueError as exc:
            return halt_panel(str(exc))
        except (ArithmeticError,OSError):
            return halt_panel("数值核验或复现包生成失败，未放行结果。")
        stage("panel_estimate","done",view["title"]+" · 已核对分组对比和动态汇总")
        output=card([])
        output["panel"]=view
        emit({"type":"literature","evidence":output})
        summary="已按处理批次估计政策效应。请结合下方的对照组、估计区间和识别限制解读结果。"
        if mode in ("deep","expert"):
            summary+=" 逐批次比较处理组和对照组相对处理前一期的变化，再按处理人数加权。"
        if mode=="expert":
            summary+=" 需要无预期、无溢出和可信的平行趋势。单期事前安慰剂不显著不足以证明平行趋势。"
        emit({"type":"token","text":summary})
        return {"route":"complete"}

    async def literature(state: ResearchState):
        if local_pdfs:
            stage("literature","done","仅使用本次上传的 PDF，未查询 ima")
            return {"route":"read_papers"}
        emit({"type":"stage","stage":"literature","status":"running","detail":"正在分库检索研究方法和行业背景"})
        evidence_rows.extend(await rd.retrieve(state["parsed"]["tasks"],message,ima_options))
        count=sum(len(r["items"]) for r in evidence_rows if r["task"]!="background")
        emit({"type":"stage","stage":"literature","status":"warning" if not count or any(r["failed"] for r in evidence_rows) else "done","detail":f"获得 {count} 条方法线索，尚未核对全文" if count else "未找到可核实的方法线索，保留原有模型规则"})
        if ima_options.get("deep"):
            return {"route":"read_papers"}
        for row in evidence_rows:
            for hit in row["items"]:hit.pop("_media",None)
        return {"route":"design"}

    async def read_papers(state: ResearchState):
        stage("read_papers","running","正在本机提取论文方法段落与 PDF 页码")
        docs=await papers.load(evidence_rows,ima_options,state["parsed"]["tasks"])
        for row in evidence_rows:
            for hit in row["items"]:hit.pop("_media",None)
        research.update(docs=docs,status="local")
        n=len(designer.support(docs))
        stage("read_papers","done" if n else "warning",f"提取 {n} 段候选原文" if n else "无可用原文，未发起模型审稿。可改传可复制文字的 PDF。")
        if not n:
            research["status"]="no_text"
        elif ima_options.get("share") and cfg_model.protocol!="builtin" and not no_network:
            return {"route":"propose"}
        return {"route":"design"}

    async def propose(state: ResearchState):
        rounds=research["rounds"]
        tag=f"proposal_{len(rounds)+1}"
        stage(tag,"running","比较两套计量方案并逐条核对引文")
        try:
            plan=await designer.propose(cfg_model,message,state["parsed"]["tasks"],research["docs"],rounds[-1] if rounds else None,panel_spec or None)
        except Exception:
            research["status"]="invalid"
            stage(tag,"warning","模型请求、结构或引文校验失败，未采纳候选方案")
            return {"route":"design"}
        rounds.append({"plan":plan})
        stage(tag,"done","已核对两套方案的引文与 PDF 页码，待审查其解释")
        return {"route":"challenge"}

    async def challenge(state: ResearchState):
        rounds=research["rounds"]
        tag=f"review_{len(rounds)}"
        stage(tag,"running","用独立对话审查假设、替代解释和证据")
        try:
            verdict=await designer.challenge(cfg_model,message,state["parsed"]["tasks"],research["docs"],rounds[-1]["plan"],panel_spec or None)
        except Exception:
            research["status"]="unreviewed"
            stage(tag,"warning","审查未完成，未采纳候选方案")
            return {"route":"design"}
        rounds[-1]["review"]=verdict
        research["status"]=v=verdict["verdict"]
        retry=v=="revise" and len(rounds)<2
        stage(tag,"done" if v=="accept" else "warning","通过，可追加受支持的检验" if v=="accept" else "退回修改" if retry else "审查未通过，候选方案已停用")
        return {"route":"propose" if retry else "design"}

    async def design(state: ResearchState):
        if panel_input:return {"route":"panel_run"}
        decisions=rd.choose(state["parsed"]["tasks"],evidence_rows)
        if study_only:
            stage("design","done","仅生成研究设计，未执行行情分析")
            emit({"type":"literature","evidence":card([])})
            emit({"type":"token","text":"本次仅核对研究依据，未调用行情接口或改写原案例。请查看研究方法与依据中的原文和审查状态。"})
            return {"route":"complete"}
        designer.apply(decisions,research)
        emit({"type":"stage","stage":"design","status":"done","detail":" · ".join(d["method"] for d in decisions)})
        if re.search(r"分期实施|交错实施|多期双重差分|staggered adoption",message,re.I) or (
            not state["parsed"].get("stock") and re.search("政策|城市面板|企业面板",message)
        ):
            emit({"type":"literature","evidence":card([])})
            emit({"type":"stage","stage":"design","status":"paused","detail":"需要额外的面板数据或研究对象说明"})
            emit({"type":"token","text":"已完成文献检索。此问题超出当前单只证券分析范围。请明确处理单位、政策生效时间、对照组和结果变量。本次未运行股票模型。"})
            return {"route":"stop"}
        return {"route":"plan","design":decisions}

    async def plan(state: ResearchState):
        parsed=state["parsed"]
        if parsed.get("clarification_needed"):
            emit({"type":"token","text":parsed["clarification_needed"]})
            return {"route":"stop"}
        case, is_new, case_note, target_stock, target_market, target_industry = _select_or_create_case(project_root, parsed)
        cfg = case.load_config()
        emit({"type": "stage", "stage": "case", "status": "done", "detail": case_note, "case_id": cfg["case_id"]})
        pre_validity = inspect_case_validity(case)
        only_followup = (parsed["tasks"] == ["followup"]) and pre_validity["deliverable_valid"]
        only_review = (parsed["tasks"] == ["review"]) and pre_validity["data_valid"]

        if parsed["tasks"] == ["followup"] and not pre_validity["deliverable_valid"]:
            paused_reason = "; ".join(pre_validity["reasons"]) or "case_paused_or_stale"
            emit({"type": "stage", "stage": "validate", "status": "paused", "detail": f"追问拦截（案例暂停/过期）：{paused_reason}"})

            return {"case_id":cfg["case_id"],"case_note":case_note,"pause":paused_reason,"route":"respond"}
        if not only_followup:
            _write_case_specs(case,message,parsed["tasks"],cfg,target_stock,target_market,target_industry)
        return {"case_id":cfg["case_id"],"case_note":case_note,"followup":only_followup,
                "route":"respond" if only_followup else "audit" if only_review else "acquire"}

    def resolve(state):
        return Case(project_root/"cases"/state["case_id"])

    async def acquire(state: ResearchState):
        parsed=state["parsed"]
        case=resolve(state)
        news_manifest=None
        # News retrieval strictly honors parsed["offline"]!
        if (not parsed["offline"]) or parsed["want_refresh_news"]:
            emit({"type": "stage", "stage": "news", "status": "running", "detail": "检查/检索带时间戳新闻与公告……"})
            news_manifest = await asyncio.to_thread(news.fetch_case_events, case, offline=parsed["offline"])
            nm_status = news_manifest.get("status", "")
            if nm_status == "all_failed":
                emit({"type": "stage", "stage": "news", "status": "warning",
                       "detail": f"新闻源全部失败（无法确认是否无公告）：{'; '.join(news_manifest.get('errors') or [])}"})
            elif nm_status == "partial_failed":
                emit({"type": "stage", "stage": "news", "status": "warning",
                       "detail": f"部分新闻源失败，共得 {news_manifest['total_events']} 条（{'; '.join(news_manifest.get('errors') or [])}）"})
            else:
                emit({"type": "stage", "stage": "news", "status": "done",
                       "detail": f"新闻/公告状态 {nm_status}：共 {news_manifest['total_events']} 条（时分不明 {news_manifest['time_unknown_count']} 条）"})

        # Market fetch strictly honors parsed["offline"]!
        need_fetch = (not parsed["offline"])
        if need_fetch:
            emit({"type": "stage", "stage": "fetch", "status": "running", "detail": "按 OpenBB -> AKShare -> yfinance 获取行情……"})
            from langgraph.config import get_stream_writer
            loop = asyncio.get_running_loop()
            writer = get_stream_writer()
            def update(text):
                loop.call_soon_threadsafe(writer, {"type":"stage","stage":"fetch","status":"running","detail":text})
            token = fetch.progress.set(update)
            try:
                f_out = await skill_tool("fetch-openbb",case,fetch.run_fetch).ainvoke({})
            finally:
                fetch.progress.reset(token)
            names = {"stock_return":"个股","market_return":"市场","industry_return":"行业","peer_return":"同行"}
            statuses = []
            failed = False
            for item in f_out.get("attempts", []):
                name = names.get(item["variable"], item["variable"])
                source = item.get("provider", "")
                if item["status"] == "failed":
                    failed = True
                    result = "未安装行情组件，请运行 start_openbb.bat" if item.get("detail") == "no provider installed" else "取数失败或覆盖不足"
                elif item["status"] == "reused":
                    result = f"复用快照（{source}）"
                else:
                    result = f"{source} {item.get('rows', '')} 行"
                    if any(not a.get("ok") for a in item.get("attempts", [])):
                        result += "（备用源）"
                statuses.append(f"{name} {result}")
            summary = " · ".join(statuses)
            stage("fetch", "warning" if failed else "done", summary or "未返回行情")
            return {"news":news_manifest, "market_summary":summary}

        else:
            emit({"type":"stage","stage":"fetch","status":"done","detail":"离线模式 · 仅检查本地快照"})
        return {"news":news_manifest}

    async def check_sample(state: ResearchState):
        case=resolve(state)
        paused_reason=None
        if not case.manifest_path.exists():
            paused_reason = "missing_manifest: 离线模式下该案例尚无匹配快照，请先切换为联网模式取数"
            emit({"type": "stage", "stage": "validate", "status": "paused", "detail": paused_reason})
        else:
            emit({"type": "stage", "stage": "validate", "status": "running", "detail": "样本对齐、防前视检查与数据校验……"})
            await skill_tool("integrate-data",case,integrate.run_integrate).ainvoke({})
            st = await skill_tool("validate-data",case,validate.run_validate).ainvoke({})
            if st["status"] == schemas.STATUS_PAUSE:
                paused_reason = "; ".join(st.get("reasons", [])) or "数据检查未通过"
                emit({"type": "stage", "stage": "validate", "status": "paused", "detail": f"暂停：{paused_reason}"})
            else:
                emit({"type": "stage", "stage": "validate", "status": "done",
                       "detail": f"数据状态：{st['status_label']}（{st['status']}），拟合样本 {st['checks']['fit_rows']} 对"})
        if paused_reason:
            await asyncio.to_thread(_sync_existing_extended,case,is_paused=True,already_ran=set())
        return {"pause":paused_reason,"route":"respond" if paused_reason else "estimate",
                "snapshot":inspect_case_validity(case)["composite_snapshot_id"]}

    async def compute(state: ResearchState):
        case=resolve(state)
        parsed=state["parsed"]
        ext_results={}
        pre_validity=inspect_case_validity(case)
        need_core = ("attribution" in parsed["tasks"]) or (not pre_validity["deliverable_valid"])
        if need_core:
            emit({"type": "stage", "stage": "estimate", "status": "running", "detail": "运行主 OLS 市场模型与稳健性检验（含双因子/同行）……"})
            m_row = await skill_tool("run-econometrics",case,estimate.run_estimate).ainvoke({})
            rob = await skill_tool("robustness",case,robustness.run_robustness).ainvoke({})
            checks.update(rob)
            await skill_tool("visualize-results",case,plots.run_plots).ainvoke({})
            await skill_tool("generate-report",case,report.run_report).ainvoke({})
            emit({
                "type": "stage", "stage": "estimate", "status": "done",
                "detail": f"待复核 · 稳健性 {sum(1 for s in rob['specs'] if s['status']=='ok')} 项",
            })

        if any(d["task"]=="attribution" and "行业基准" in d["cues"] for d in state.get("design",[])):
            cfg=case.load_config()
            try:
                sample=await asyncio.to_thread(pd.read_parquet,case.sample_path)
                checks["comparison"]=rd.compare_industry(sample,cfg["event_date"],cfg.get("main_window",120))
            except (OSError,ValueError,np.linalg.LinAlgError):
                checks["comparison"]="样本或矩阵异常，取消探索性比较。"

        for task_name, fn in (
            ("describe", models.run_descriptive_analysis),
            ("forecast", models.run_volatility_forecast),
            ("did", models.run_causal_event_study),
            ("var", models.run_var_for_case),
        ):
            if task_name in parsed["tasks"]:
                emit({"type": "stage", "stage": task_name, "status": "running", "detail": f"运行扩展模型：{task_name}……"})
                try:
                    ext_results[task_name] = await asyncio.to_thread(fn, case)
                    emit({"type": "stage", "stage": task_name, "status": "done", "detail": f"{task_name} 完成"})
                except Exception as exc:  # noqa: BLE001
                    emit({"type": "stage", "stage": task_name, "status": "warning", "detail": f"{task_name} 未完成：{exc}"})

        await asyncio.to_thread(_sync_existing_extended,case,is_paused=False,already_ran=set(ext_results))
        return {"extensions":list(ext_results)}

    async def judge(state: ResearchState):
        case=resolve(state)
        results=tuple(state[key] for key in ("data_auditor","compute_verifier","method_reviewer"))
        review_out=await asyncio.to_thread(review.save_review,case,results,preserve_existing=True)
        emit({
            "type": "stage", "stage": "review", "status": "done" if review_out["overall_pass"] else "warning",
            "detail": f"规则复核：data:{review_out['data_auditor']['blocking']}阻塞 | compute:{review_out['compute_verifier']['blocking']}阻塞 | method:{review_out['method_reviewer']['blocking']}阻塞",
        })

        validity=inspect_case_validity(case)
        pause=None if validity["deliverable_valid"] and review_out["overall_pass"] else "; ".join(validity["reasons"]) or "复核未通过"
        return {"pause":pause,"batch":validity["batch_id"],"reviewed":True}

    async def respond(state: ResearchState):
        case=resolve(state)
        cfg=case.load_config()
        paused_reason=state.get("pause")
        parsed=state["parsed"]
        case_note=state["case_note"]
        only_followup=state.get("followup")
        review_out=case.read_json(case.auto_review_path) if state.get("reviewed") else None
        news_manifest=state.get("news")
        ext_results={name:case.read_json(case.extended_dir/f"{name}.json") for name in state.get("extensions",[]) if not paused_reason}
        if state.get("design"):
            decisions=rd.diagnose(state["design"],ext_results,checks,paused_reason)
            emit({"type":"literature","evidence":card(decisions)})
        # Emit updated artifacts payload BEFORE final text
        if case_payload_builder is not None and case.config_path.exists():
            emit({"type": "artifacts", "case_id": cfg["case_id"], "case_data": case_payload_builder(case)})

        # Always build deterministic engine reply FIRST (including on follow-ups and LLM errors!)
        eff_tasks = ["attribution"] if (only_followup and not paused_reason) else parsed["tasks"]
        engine_md = _builtin_reply(
            case, {**parsed, "tasks": eff_tasks, "mode":mode}, case_note, ext_results, review_out,
            paused_reason=paused_reason, news_manifest=news_manifest,
        )
        chunk_size = 96
        if not paused_reason and mode in ("deep","expert"):
            engine_md += "\n\n**研究边界** 市场模型衡量共同波动。请比较不同窗口和行业基准下的残差方向，并核对公告时间与同期消息。残差不能单独证明因果。"
        if not paused_reason and mode=="expert":
            engine_md += f"\n\n**复算说明** 事件前窗口 {cfg.get('main_window')} 日，标准误设定 {cfg.get('se_type')}。请按本批次 specification_ledger.csv 核对估计样本、系数与置信区间，检查基准内生性和提前反应。"
        if state.get("market_summary"):
            engine_md += "\n\n**本次取数** " + state["market_summary"]
        for i in range(0, len(engine_md), chunk_size):
            emit({"type": "token", "text": engine_md[i : i + chunk_size]})

        # Optional external LLM commentary: buffer -> verify -> append ONLY if verified!
        if cfg_model.protocol != "builtin" and not paused_reason and not no_network and not (ima_options and ima_options.get("deep")):
            privacy_note = "（行情/公告保持本地离线；问题与摘要文本将发往所选模型）" if (parsed["offline"] and not _is_local_endpoint(cfg_model.base_url)) else ""
            emit({"type": "stage", "stage": "llm", "status": "running",
                   "detail": f"调用 {cfg_model.name} ({cfg_model.model}) 生成补充解读并执行核验……{privacy_note}"})
            ctx = build_artifact_context(case, ext_results, review_out)
            msgs = [{"role": "system", "content": _GROUNDING_SYSTEM_PROMPT}]
            for h in (history or [])[-6:] if active_case_id == case.root.name and not parsed["stock"] else []:
                r = str(h.get("role") or "")
                c = str(h.get("content") or "")
                if r in ("user", "assistant") and c:
                    msgs.append({"role": r, "content": c[:1200]})
            msgs.append({
                "role": "user",
                "content": f"用户问题：{message}\n\n以下是本机确定性引擎产出的【唯一权威数值来源】，请仅据此作简明中文解读：\n\n{ctx}",
            })
            try:
                buf_tokens: list[str] = []
                async for tok in chat_stream(cfg_model, msgs):
                    buf_tokens.append(tok)
                raw_llm = "".join(buf_tokens).strip()
                ver = verify_llm_narration(
                    raw_llm, case=case, engine_md=engine_md,
                    ext_results=ext_results, paused_reason=paused_reason,
                )
                if ver["ok"]:
                    emit({"type": "stage", "stage": "llm", "status": "done",
                           "detail": f"{cfg_model.model} 补充解读已通过数值与因果边界校验"})
                    emit({"type": "token", "text": f"\n\n---\n#### 🤖 外部模型补充解读（{cfg_model.model} · 已通过核验）\n\n{raw_llm}"})
                else:
                    warn = f"外部模型输出未通过引擎核验（`{ver['reason']}`），已拦截不予采信；上方确定性引擎结果仍然有效。"
                    emit({"type": "stage", "stage": "llm", "status": "warning", "detail": warn})
                    emit({"type": "token", "text": f"\n\n> ⚠️ {warn}"})
            except Exception as exc:  # noqa: BLE001
                err_msg = f"外部模型 API 调用失败（{type(exc).__name__}: {str(exc)[:220]}），已保留上方确定性引擎核验结果。"
                emit({"type": "stage", "stage": "llm", "status": "warning", "detail": err_msg})
                emit({"type": "token", "text": f"\n\n> ⚠️ {err_msg}"})

        return {"route":"paused" if paused_reason else "complete"}

    builder=build_graph(classify,panel_check,panel_run,literature,read_papers,propose,challenge,design,plan,acquire,check_sample,compute,resolve,judge,respond)
    async for event in execute_graph(project_root,builder,None if panel_input else active_case_id):
        yield event
