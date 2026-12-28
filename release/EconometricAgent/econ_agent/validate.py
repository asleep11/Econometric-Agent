"""Validate stage: check the integrated sample and emit data_checks.md + data_status.json.

Status domain (§3.4): pass (通过) / partial (部分通过) / pause (暂停).
"""
from __future__ import annotations

from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import pandas as pd

from . import schemas, snapshots
from .case import Case

PRICE_VARIABLES = ("stock_return", "market_return", "industry_return", "peer_return")


def _utc_now() -> str:
    return datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")


def data_status(case: Case) -> dict | None:
    if not case.data_status_path.exists():
        return None
    return case.read_json(case.data_status_path)


def run_validate(case: Case) -> dict:
    cfg = case.load_config()
    T = str(cfg["event_date"])
    main_w = int(cfg["main_window"])
    sens_w = [int(w) for w in cfg.get("sensitivity_windows", [])]
    req = schemas.read_request(case.request_path)
    manifest = schemas.read_manifest(case.manifest_path)
    summary = case.read_json(case.integration_summary_path) if case.integration_summary_path.exists() else {}
    sample = pd.read_parquet(case.sample_path) if case.sample_path.exists() else pd.DataFrame()
    exclusions = schemas.read_exclusions(case.exclusions_path)
    events = schemas.read_events_aligned(case.events_aligned_path)

    pause_reasons: list[str] = []
    partial_reasons: list[str] = []
    pause_codes: list[str] = []
    partial_codes: list[str] = []

    def pause(code: str, text: str) -> None:
        pause_codes.append(code)
        pause_reasons.append(f"{code}: {text}")

    def partial(code: str, text: str) -> None:
        partial_codes.append(code)
        partial_reasons.append(f"{code}: {text}")

    # ---- 1. sources ---------------------------------------------------------
    sources: list[dict] = []
    spot_checks: list[dict] = []
    snapshot_dates: dict[str, set] = {}
    basis = str(cfg.get("price_basis", "price_return"))
    for var in PRICE_VARIABLES:
        req_rows = req[req["variable"] == var]
        if var == "peer_return" and req_rows.empty and schemas.latest_ok_manifest_row(manifest, var) is None:
            continue
        required = bool(req_rows["required"].iloc[0]) if len(req_rows) else (var in ("stock_return", "market_return"))
        req_inst = str(req_rows["instrument"].iloc[0]).strip() if len(req_rows) else None
        req_asset_class = str(req_rows["asset_class"].iloc[0]).strip() if len(req_rows) else ""
        row = schemas.latest_ok_manifest_row(manifest, var, instrument=req_inst)
        entry = {"variable": var, "required": required, "status": "missing"}
        if row is not None:
            snap_file = case.snapshots_dir / row["snapshot_id"] / "data.parquet"
            exists = snap_file.exists()
            checksum_ok = exists and schemas.sha256_file(snap_file) == row["file_checksum"]
            entry.update({
                "status": "ok" if checksum_ok else "checksum_mismatch",
                "snapshot_id": row["snapshot_id"], "provider": row["provider"],
                "raw_symbol": row["raw_symbol"], "endpoint": row["endpoint"],
                "rows": int(row["row_count"]), "start_date": row["start_date"],
                "end_date": row["end_date"], "fetched_at": row["fetched_at"],
                "notes": row["notes"],
            })
            if not exists:
                pause(f"missing_snapshot:{var}", f"清单指向的快照文件不存在（{row['snapshot_id']}）")
            elif not checksum_ok:
                pause(f"checksum_mismatch:{var}", f"快照 {row['snapshot_id']} 校验值与清单不一致")
            else:
                frame, meta = snapshots.load_snapshot(case.snapshots_dir, row["snapshot_id"])
                meta_inst = str(meta.get("instrument") or "").strip().upper()
                if req_inst and meta_inst and meta_inst != req_inst.upper():
                    entry["status"] = "instrument_mismatch"
                    msg = f"请求标的为 {req_inst}，但快照元数据标的为 {meta.get('instrument')}"
                    if required:
                        pause(f"instrument_mismatch:{var}", msg)
                    else:
                        partial(f"instrument_mismatch:{var}", msg)
                is_equity = req_asset_class == "equity" or (not req_asset_class and var == "stock_return")
                if basis == "total_return" and is_equity and str(row.get("provider", "")).strip().lower() == "akshare":
                    entry["status"] = "incompatible_price_basis"
                    pause(f"incompatible_price_basis:{var}", "akshare 个股日线不含分红序列，不支持 total_return 口径")
                elif meta.get("price_basis") and str(meta["price_basis"]).strip() != basis:
                    entry["status"] = "incompatible_price_basis"
                    pause(f"incompatible_price_basis:{var}", f"请求口径为 {basis}，快照口径为 {meta.get('price_basis')}")
                if required and row.get("end_date") and str(row["end_date"]) < T:
                    pause(f"range_mismatch:{var}", f"快照截止日期 {row['end_date']} 早于事件日 {T}")
                snapshot_dates[var] = set(frame["date"])
                nonpos = int((frame["close"].dropna() <= 0).sum()) if len(frame) else 0
                valid = frame.dropna(subset=["close"])
                spot_checks.append({
                    "variable": var, "rows": int(len(frame)),
                    "first_date": frame["date"].iloc[0] if len(frame) else "",
                    "first_close": float(valid["close"].iloc[0]) if len(valid) else None,
                    "last_date": frame["date"].iloc[-1] if len(frame) else "",
                    "last_close": float(valid["close"].iloc[-1]) if len(valid) else None,
                    "non_positive_closes": nonpos,
                })
                if nonpos:
                    pause(f"non_positive_price:{var}", f"发现 {nonpos} 个非正收盘价")
        elif required:
            other = schemas.latest_ok_manifest_row(manifest, var)
            if other is not None and req_inst:
                entry["status"] = "instrument_mismatch"
                pause(f"instrument_mismatch:{var}", f"请求标的为 {req_inst}，但清单中仅有 {other['instrument']} 的快照")
            else:
                pause(f"missing_required:{var}", f"必需变量 {var} 没有可用的快照（取数失败或未获取）")
        else:
            other = schemas.latest_ok_manifest_row(manifest, var)
            if other is not None and req_inst:
                entry["status"] = "instrument_mismatch"
                partial(f"instrument_mismatch:{var}", f"可选变量 {var} 请求标的为 {req_inst}，清单中仅有 {other['instrument']}")
            else:
                code = "industry_missing" if var == "industry_return" else f"{var}_missing"
                partial(code, f"缺少可选序列 {var}，未完成对应基准检验（主分析不受影响）")
        sources.append(entry)

    # ---- 2. sample ----------------------------------------------------------
    n_sample = int(len(sample))
    if n_sample == 0:
        n_fit = n_event = 0
    else:
        n_fit = int((sample["sample_role"] == "fit").sum())
        n_event = int((sample["sample_role"] == "event").sum())
    checks = {"fit_rows": n_fit, "event_rows": n_event, "sample_rows": n_sample}

    if n_event == 0 and not pause_codes:
        pause("missing_event_row", f"未找到以事件日 {T} 为结束日的共同收益区间")
    if n_fit < main_w and n_event > 0:
        pause("insufficient_fit_rows",
              f"主分析需要 {main_w} 对拟合收益，当前仅 {n_fit} 对，缺口 {main_w - n_fit}；需要向前扩展取数窗口")
    if n_sample and (sample["end_date"] > T).any():
        pause("lookahead_violation", f"样本中存在晚于事件日 {T} 的行")
    if n_sample:
        ret_cols = [c for c in ("stock_return", "market_return") if c in sample.columns]
        bad = int((~np.isfinite(sample[ret_cols].to_numpy(dtype=float))).sum())
        if bad:
            pause("non_finite_returns", f"样本中有 {bad} 个非有限收益值")
        extreme = sample[sample[ret_cols].abs().max(axis=1) > 0.5]
        if len(extreme):
            checks["extreme_returns"] = extreme[["start_date", "end_date"] + ret_cols].to_dict("records")

    # ---- 3. optional series and sensitivity windows --------------------------
    industry_present = bool(summary.get("industry_present", False))
    if industry_present and n_sample:
        ind_fit = int(sample.loc[sample["sample_role"] == "fit", "industry_return"].notna().sum()) \
            if "industry_return" in sample.columns else 0
        checks["industry_fit_rows"] = ind_fit
        if ind_fit < main_w:
            partial("industry_insufficient",
                    f"行业序列仅覆盖 {ind_fit} 对拟合收益，不足主窗口 {main_w} 对")
    elif industry_present is False and "industry_missing" not in partial_codes:
        # industry was never requested: not a shortfall
        pass

    unavailable_windows = []
    for w in sens_w:
        if n_fit < w:
            unavailable_windows.append(w)
            partial(f"window_unavailable:{w}",
                    f"拟合样本仅 {n_fit} 对，不足 {w} 对，{w} 日敏感性窗口将跳过")
    checks["unavailable_windows"] = unavailable_windows
    checks["industry_present"] = industry_present

    # optional-series coverage gap: disclose (note, not a partial reason, when the benchmark is estimable)
    notes: list[str] = []
    industry_missing_dates: list[str] = []
    industry_missing_fit = 0
    if industry_present and n_sample and "industry_return" in sample.columns:
        industry_missing_fit = int(sample.loc[sample["sample_role"] == "fit", "industry_return"].isna().sum())
        if "market_return" in snapshot_dates and "industry_return" in snapshot_dates:
            industry_missing_dates = sorted(snapshot_dates["market_return"] - snapshot_dates["industry_return"])
        checks["industry_missing_dates"] = industry_missing_dates
        checks["industry_missing_fit_intervals"] = industry_missing_fit
        if industry_missing_dates or industry_missing_fit:
            note = (f"industry_coverage_gap: 行业序列缺失 {len(industry_missing_dates)} 个交易日"
                    f"（{'、'.join(industry_missing_dates) or '无'}），{industry_missing_fit} 个拟合区间不含行业收益；"
                    f"仅在行业基准敏感性中剔除这些区间，主分析不受影响")
            notes.append(note)
            checks["industry_coverage_gap"] = note

    # ---- 4. time checks -----------------------------------------------------
    future_excluded = summary.get("future_rows_excluded", {})
    checks["future_rows_excluded"] = future_excluded
    checks["stock_non_trading_days"] = summary.get("stock_non_trading_days", [])
    checks["excluded_intervals"] = int(summary.get("excluded_intervals", 0))
    checks["exclusion_counts"] = summary.get("exclusion_counts", {})
    rel_counts = summary.get("event_relations", {})
    checks["event_relations"] = rel_counts
    if rel_counts.get("after_event", 0):
        checks["note_after_close_events"] = f"{rel_counts['after_event']} 条公告在收盘后/非交易时段首次公开，已移至下一可交易时段考察"
    if rel_counts.get("time_unknown", 0):
        checks["note_time_unknown_events"] = f"{rel_counts['time_unknown']} 条公告缺少具体时分，已标记为 time_unknown，不计入当日消息归因"

    # ---- status -------------------------------------------------------------
    if pause_reasons:
        status = schemas.STATUS_PAUSE
    elif partial_reasons:
        status = schemas.STATUS_PARTIAL
    else:
        status = schemas.STATUS_PASS

    out = {
        "status": status,
        "status_label": schemas.STATUS_LABELS[status],
        "reasons": pause_reasons + partial_reasons,
        "reason_codes": pause_codes + partial_codes,
        "notes": notes,
        "checks": checks,
        "composite_snapshot_id": summary.get("composite_snapshot_id", ""),
        "event_date": T,
        "generated_at": _utc_now(),
    }
    case.write_json(case.data_status_path, out)
    _write_markdown(case, cfg, out, sources, spot_checks, summary, exclusions, events)
    case.mark_stage("validate", next_command=f'econ-agent estimate --case "{case.root}"')
    return out


def _fmt_pct(x) -> str:
    return "—" if x is None or (isinstance(x, float) and not np.isfinite(x)) else f"{x * 100:+.2f}%"


def _cell(value) -> str:
    """Escape a value for a markdown table cell (pipes break the column count)."""
    return str(value).replace("|", "\\|").replace("\n", " ")


def _write_markdown(case: Case, cfg: dict, out: dict, sources: list[dict], spot: list[dict],
                    summary: dict, exclusions: pd.DataFrame, events: pd.DataFrame) -> None:
    T = out["event_date"]
    checks = out["checks"]
    lines = [
        "# 数据检查报告",
        "",
        f"- 案例：{cfg.get('case_id')}",
        f"- 事件日 T：{T}",
        f"- 复合快照：`{out['composite_snapshot_id']}`",
        f"- 状态：**{out['status_label']}**（`{out['status']}`）",
        "",
        "## 1. 数据来源",
        "",
        "| 变量 | 必需 | 状态 | 供应商 | 原始代码 | 接口 | 行数 | 起始 | 结束 | 快照编号 | 备注 |",
        "| --- | --- | --- | --- | --- | --- | ---: | --- | --- | --- | --- |",
    ]
    for s in sources:
        vals = {k: _cell(s.get(k) or "—") for k in
                ("variable", "status", "provider", "raw_symbol", "endpoint", "rows", "start_date", "end_date", "snapshot_id", "notes")}
        lines.append("| {variable} | {req} | {status} | {provider} | {raw_symbol} | {endpoint} | {rows} | {start_date} | {end_date} | `{snapshot_id}` | {notes} |".format(
            req="是" if s["required"] else "否", **vals))
    lines += [
        "",
        "## 2. 合并结果",
        "",
        f"- 交易日历长度（截至 T）：{summary.get('calendar_days', 0)}",
        f"- 保留的共同收益区间：{checks['sample_rows']}（拟合 `fit` {checks['fit_rows']}，事件 `event` {checks['event_rows']}）",
        f"- 行业序列：{'有' if checks.get('industry_present') else '无'}",
        (f"- 行业序列数据缺口：{checks['industry_coverage_gap'].split(': ', 1)[-1]}" if checks.get("industry_coverage_gap") else "- 行业序列数据缺口：无"),
        f"- 价格口径：{summary.get('price_basis', cfg.get('price_basis'))}",
        "",
        "## 3. 剔除记录",
        "",
        f"- 共剔除 {checks.get('excluded_intervals', 0)} 个收益区间：{checks.get('exclusion_counts', {}) or '无'}",
        f"- 晚于事件日 T 而被排除的原始行情行数：{checks.get('future_rows_excluded', {}) or '无'}",
    ]
    if len(exclusions):
        lines += ["", "| 起始 | 结束 | 变量 | 原因 |", "| --- | --- | --- | --- |"]
        for _, r in exclusions.head(50).iterrows():
            lines.append(f"| {r['start_date']} | {r['end_date']} | {r['variable']} | {r['reason']} |")
    lines += ["", "## 4. 缺失日期（个股停牌或无交易 / 行业序列缺口）", ""]
    non_trading = checks.get("stock_non_trading_days", [])
    lines.append("- 个股停牌或无交易日：" + ("、".join(non_trading) if non_trading else "无"))
    ind_missing = checks.get("industry_missing_dates", [])
    lines.append("- 行业序列缺失交易日：" + ("、".join(ind_missing) if ind_missing else "无"))
    if checks.get("industry_missing_fit_intervals"):
        lines.append(f"- 受行业缺口影响、不含行业收益的拟合区间数：{checks['industry_missing_fit_intervals']}（仅在行业基准敏感性中剔除）")
    lines += ["", "## 5. 价格抽查", ""]
    if spot:
        for s in spot:
            lines.append(f"- {s['variable']}：共 {s['rows']} 行；首行 {s['first_date']} close={s['first_close']}；末行 {s['last_date']} close={s['last_close']}；非正价格 {s['non_positive_closes']} 个")
    else:
        lines.append("- （无可抽查的序列）")
    lines += ["", "## 6. 时间检查", "",
              f"- 晚于 T 的行情是否进入样本：{'否' if checks['event_rows'] > 0 else '无法判断（样本不完整）'}",
              f"- 公告时间对齐：当日可得 {checks.get('event_relations', {}).get('same_session', 0)} 条；移至下一可交易时段 {checks.get('event_relations', {}).get('after_event', 0)} 条；更早 {checks.get('event_relations', {}).get('prior', 0)} 条"]
    if len(events):
        lines += ["", "| 编号 | 首次公开时间 | 可用交易时段 | 关系 | 标题 |", "| --- | --- | --- | --- | --- |"]
        for _, r in events.iterrows():
            lines.append(f"| {_cell(r['event_id'])} | {_cell(r['first_public_at'])}（{_cell(r['timezone'])}） | {_cell(r['available_session'])} | {_cell(r['relation'])} | {_cell(r['title'])} |")
    lines += ["", "## 7. 状态与原因", ""]
    if out["reasons"]:
        lines += [f"- {r}" for r in out["reasons"]]
    else:
        lines.append("- 全部必需检查通过")
    if out.get("notes"):
        lines += ["", "提示（已披露，不改变主分析状态）："]
        lines += [f"- {n}" for n in out["notes"]]
    lines.append("")
    case.data_checks_path.write_text("\n".join(lines), encoding="utf-8")
