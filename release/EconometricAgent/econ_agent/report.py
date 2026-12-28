"""Report stage: assemble report.md and README.md from artifacts (numbers only from the engine)."""
from __future__ import annotations

import platform

import numpy as np
import pandas as pd

from . import schemas, snapshots
from .case import Case
from .estimate import PipelinePaused
from .plots import main_run_row


def _p(x) -> str:
    return "—" if x is None or not np.isfinite(x) else f"{x * 100:+.2f}%"


def _pp(x) -> str:
    return "—" if x is None or not np.isfinite(x) else f"{x * 100:+.2f} 个百分点"


def _fmt_table(header: list[str], rows: list[list[str]]) -> list[str]:
    out = ["| " + " | ".join(header) + " |", "| " + " | ".join(["---"] * len(header)) + " |"]
    out += ["| " + " | ".join(str(c).replace("|", "\\|") for c in r) + " |" for r in rows]
    return out


def _dividend_note(case: Case, manifest: pd.DataFrame, sample: pd.DataFrame) -> str | None:
    """Disclose ex-dividend dates inside the sample window and how the return basis treats them."""
    if sample.empty:
        return None
    row = schemas.latest_ok_manifest_row(manifest, "stock_return")
    if row is None:
        return None
    try:
        frame, _ = snapshots.load_snapshot(case.snapshots_dir, row["snapshot_id"])
    except Exception:  # noqa: BLE001 - disclosure only, never block the report
        return None
    lo, hi = sample["start_date"].min(), sample["end_date"].max()
    divs = frame[(frame["dividend"] > 0) & (frame["date"] >= lo) & (frame["date"] <= hi)]
    if divs.empty:
        return None
    items = "、".join(f"{r['date']}（每股 {r['dividend']:.2f}）" for _, r in divs.iterrows())
    basis = case.load_config().get("price_basis")
    if basis == "total_return":
        return f"样本区间内的除息日：{items}；价格口径为 `total_return`，收益按 (P_t + D_t) / P_(t−1) − 1 加回现金红利。"
    return (f"样本区间内的除息日：{items}；价格口径为 `price_return`，未加回现金红利"
            f"（如需含息口径，将 `case_config.json` 的 `price_basis` 改为 `total_return` 后从 `integrate` 重跑）。")


def run_report(case: Case) -> dict:
    cfg = case.load_config()
    row = main_run_row(case)
    ledger = schemas.read_ledger(case.ledger_path)
    status = case.read_json(case.data_status_path) if case.data_status_path.exists() else {}
    manifest = schemas.read_manifest(case.manifest_path)
    events = schemas.read_events_aligned(case.events_aligned_path)
    summary = case.read_json(case.integration_summary_path) if case.integration_summary_path.exists() else {}
    sample = pd.read_parquet(case.sample_path) if case.sample_path.exists() else pd.DataFrame()

    stock_name = cfg.get("stock_name", "个股")
    market_name = cfg.get("market_name", "市场指数")
    industry_name = cfg.get("industry_name", "行业指数")
    bench_name = market_name if row["benchmark"] == "market" else industry_name
    alpha_level = float(cfg.get("alpha_level", 0.05))
    close_time = cfg.get("close_time", "15:00")
    tz_name = cfg.get("timezone", "Asia/Shanghai")

    actual = float(row["actual_return"])
    bench = float(row["benchmark_return"])
    beta = float(row["beta"])
    alpha = float(row["intercept"])
    mkt_c = float(row["benchmark_contribution"])
    icpt_c = float(row["intercept_contribution"])
    unexp = float(row["unexplained_return"])
    pred = (alpha if bool(row.get("include_intercept", True)) else 0.0) + beta * bench
    p = float(row["p_value"])
    pct = float(row["residual_percentile"])
    n = int(row["n"])
    r2 = float(row["r2"])
    sigma = float(row["sigma"])
    t_stat = float(row["t_stat"])
    lo_b, hi_b = float(row["beta_ci_low"]), float(row["beta_ci_high"])
    lo_a, hi_a = float(row["intercept_ci_low"]), float(row["intercept_ci_high"])
    icpt_ci_has_zero = bool(np.isfinite(lo_a) and np.isfinite(hi_a) and lo_a <= 0 <= hi_a)

    same = events[events["relation"] == "same_session"] if len(events) else events
    after = events[events["relation"] == "after_event"] if len(events) else events
    rel = events["relation"].value_counts().to_dict() if len(events) else {}

    lines = [
        f"# {stock_name}事件日收益归因报告（{row['event_date']}）",
        "",
        f"事件日 T：{row['event_date']}　|　复合快照：`{row['snapshot_id']}`　|　数据检查状态：{status.get('status_label', '—')}（`{status.get('status', '—')}`）",
        "",
        "## 1. 摘要（给用户的回答）",
        "",
    ]
    summary_text = (
        f"{row['event_date']} {stock_name}收益率为 {_p(actual)}。按过去 {n} 个交易日的联动关系"
        f"（β={beta:.2f}，日截距 {_p(alpha)}），{bench_name}当日 {_p(bench)} 的走势对应约 {_pp(mkt_c)}的贡献。"
        f"计入截距 {_pp(icpt_c)}后，模型预期收益为 {_p(pred)}，实际收益比模型预期"
        f"{'低' if unexp < 0 else '高'} {abs(unexp) * 100:.2f} 个百分点（未解释部分 {_p(unexp)}）。"
        f"该偏离在拟合期 {n} 个残差中位于第 {pct * 100:.0f} 百分位；以预测误差标准误构造的 t 检验"
        f"（自由度 n−2={n - 2}）双侧 p={p:.3f}。"
    )
    lines.append(summary_text)
    lines.append("")
    if len(same):
        titles = "；".join(f"「{t}」（首次公开 {ts}）" for t, ts in zip(same["title"], same["first_public_at"]))
        lines.append(f"在当日收盘前可获得的公开信息中，输入列出了：{titles}。这只是候选解释：没有可辩护的识别策略时，不能把它认定为当日跌幅的原因。")
    elif len(events) == 0:
        lines.append("本次输入不含任何在当日收盘前首次公开的公告记录（`inputs/events.csv` 为空，`events_aligned.csv` 共 0 条）；"
                     "并且即使存在候选公告，市场模型残差也不是新闻效应的识别度量（见第 6 节），本报告只能给出统计意义上的异常程度。")
    else:
        lines.append(f"本次输入不含任何在当日收盘前首次公开且带精确时分的候选公告（`events_aligned.csv` 共 {len(events)} 条记录，其中当日收盘前可得 0 条）；"
                     "并且即使存在候选公告，市场模型残差也不是新闻效应的识别度量（见第 6 节），本报告只能给出统计意义上的异常程度。")
    if len(after):
        sessions = "、".join(sorted(set(after["available_session"])))
        lines.append("")
        lines.append(f"另有 {len(after)} 条信息在收盘后或非交易时段首次公开，已移至下一可交易时段（{sessions}）考察，不计入当日解释。")
    current_batch = str(row.get("batch_id", "")).strip()
    batch_ledger = ledger
    if current_batch and "batch_id" in ledger.columns:
        matched = ledger[ledger["batch_id"].astype(str) == current_batch]
        if not matched.empty:
            batch_ledger = matched
    sens_all = batch_ledger[(~batch_ledger["adopted"]) & (batch_ledger["status"] == "ok")]
    ind_sens = sens_all[sens_all["benchmark"] == "industry"] if len(sens_all) else sens_all
    if len(ind_sens):
        z = ind_sens.iloc[-1]
        if np.sign(float(z["unexplained_return"])) != np.sign(unexp):
            lines.append("")
            lines.append(
                f"注意：结论依赖比较对象。若改用{industry_name}作基准，基准贡献为 {_pp(float(z['benchmark_contribution']))}，"
                f"未解释部分为 {_pp(float(z['unexplained_return']))}（p={float(z['p_value']):.3f}），"
                f"与主设定（{_pp(unexp)}）方向相反（见第 3 节）。")
    lines.append("")

    # ---- decomposition -----------------------------------------------------
    se_txt = str(row["se_type"])
    lag = row.get("se_lag")
    if se_txt == "hac" and lag is not None and pd.notna(lag) and np.isfinite(float(lag)):
        se_txt = f"hac（Newey-West，滞后 {int(float(lag))}）"
    lines += [
        "## 2. 事件日收益分解",
        "",
        f"模型：`{row['formula']}`；标准误口径：{se_txt}；样本量 n={n}（{row['sample_start']} 至 {row['sample_end']}）。",
        "",
    ]
    lines += _fmt_table(
        ["分解项", "计算", "对当日收益的贡献"],
        [
            [f"{bench_name}联动", f"{beta:.3f} × ({bench * 100:+.4f}%)", _pp(mkt_c)],
            ["截距", "估计期截距", _pp(icpt_c)],
            ["未解释部分", f"{_p(actual)} − ({_p(pred)})", _pp(unexp)],
            ["合计", "三项相加", _pp(mkt_c + icpt_c + unexp)],
        ],
    )
    icpt_note = "，区间包含 0（截距项估计不精确）" if icpt_ci_has_zero else ""
    lines += [
        "",
        f"估计参数：β={beta:.3f}（95% 区间 {lo_b:.3f} 至 {hi_b:.3f}），截距={_p(alpha)}"
        f"（95% 区间 {_p(lo_a)} 至 {_p(hi_a)}{icpt_note}），R²={r2:.3f}。",
        f"异常程度：预测误差标准误 {float(row['pred_se']) * 100:.2f} 个百分点（= 残差方差 σ² + 系数不确定性项；"
        f"σ={sigma * 100:.2f} 个百分点），t={t_stat:.2f}，双侧 p={p:.3f}（t 分布，自由度 n−2={n - 2}），"
        f"残差百分位 {pct * 100:.0f}（{n} 个拟合期残差中的经验分位）。",
        "说明：标准误口径（含 HAC 滞后）进入 β、截距的置信区间以及预测方差中的系数不确定性项；"
        "残差百分位是经验排名，双侧 p 值来自 t 检验，二者含义不同。",
        "",
        "![当日收益分解](figures/decomposition.png)",
        "",
        "![事件日残差在历史残差分布中的位置](figures/residual_distribution.png)",
        "",
    ]
    if (case.figures_dir / "beta_stability.png").exists():
        lines += ["![滚动 60 日市场联动 β 稳定性检验](figures/beta_stability.png)", ""]

    # ---- robustness --------------------------------------------------------
    lines += ["## 3. 稳健性与敏感性", ""]
    sens = batch_ledger[(~batch_ledger["adopted"]) & (batch_ledger["status"] == "ok")]
    if len(sens):
        rows = []
        for _, s in sens.iterrows():
            rows.append([
                s["rationale"], int(s["window"]), s["benchmark"], s["se_type"], int(s["n"]),
                f"{s['sample_start']} 至 {s['sample_end']}",
                f"{s['beta']:.3f}", _pp(s["benchmark_contribution"]), _pp(s["unexplained_return"]),
                f"{s['p_value']:.4f}",
            ])
        lines += _fmt_table(["设定", "窗口", "基准", "标准误", "n", "样本区间", "β", "基准贡献", "未解释部分", "p 值"], rows)
        lines.append("")
        for _, s in sens.iterrows():
            note = s.get("notes")
            if isinstance(note, str) and note.strip():
                lines.append(f"- 样本选择说明（{s['rationale']}）：{note}")

        incl = sens["include_intercept"].astype(bool) if "include_intercept" in sens.columns else pd.Series(True, index=sens.index)
        win = sens[(sens["benchmark"] == "market") & incl & (sens["se_type"] == row["se_type"])].sort_values("window")
        if len(win) >= 2:
            txt = "、".join(f"{int(r['window'])} 日 {r['beta']:.3f}" for _, r in win.iterrows())
            lo_row, hi_row = win.iloc[0], win.iloc[-1]
            non_overlap = (lo_row["beta_ci_high"] < hi_row["beta_ci_low"]) or (hi_row["beta_ci_high"] < lo_row["beta_ci_low"])
            msg = f"窗口敏感性：β 随估计窗口变化（{txt}）"
            if non_overlap:
                msg += (f"；{int(lo_row['window'])} 日与 {int(hi_row['window'])} 日窗口的 95% 区间不重叠，"
                        f"市场联动参数本身对窗口敏感，解读 β 应给出区间而非单点。")
            else:
                msg += "；各窗口 β 的 95% 区间相互重叠。"
            lines.append(msg)
            lines.append("")
        consistent = bool(
            ((np.sign(sens["unexplained_return"]) == np.sign(unexp)).all())
            and (((sens["p_value"] < alpha_level) == (p < alpha_level)).all())
        )
        lines.append(
            f"各设定下基准贡献介于 {_pp(float(sens['benchmark_contribution'].min()))}至{_pp(float(sens['benchmark_contribution'].max()))}，"
            f"未解释部分介于 {_pp(float(sens['unexplained_return'].min()))}至{_pp(float(sens['unexplained_return'].max()))}"
            f"（p 值 {float(sens['p_value'].min()):.3f} 至 {float(sens['p_value'].max()):.3f}）；"
            + ("未解释部分的符号与显著性在各设定下均与主设定一致。" if consistent
               else "存在未解释部分符号或显著性与主设定不一致的设定（见下方行业基准行与 `sensitivity.md`）。"))
        lines.append("")
        for _, z in sens[~incl].iterrows():
            lines.append(f"- 零截距设定（不含截距项）：β={z['beta']:.3f}，基准贡献 {_pp(z['benchmark_contribution'])}，"
                         f"未解释部分 {_pp(z['unexplained_return'])}，p={z['p_value']:.3f}。")
        for _, z in sens[sens["benchmark"] == "industry"].iterrows():
            overlap = cfg.get("industry_overlap_note") or "行业指数通常包含目标股票，存在机械重叠，需要披露权重。"
            flip = ""
            if np.sign(float(z["unexplained_return"])) != np.sign(unexp):
                flip = f"未解释部分与主设定（{_pp(unexp)}）方向相反，说明结果依赖比较对象；"
            lines.append(f"- 行业基准（{industry_name}）：{flip}基准贡献 {_pp(z['benchmark_contribution'])}，"
                         f"未解释部分 {_pp(z['unexplained_return'])}（p={z['p_value']:.3f}）。{overlap}")
        for _, z in sens[sens["benchmark"] == "peer"].iterrows():
            lines.append(f"- 同行等权基准（已剔除个股自身）：基准贡献 {_pp(z['benchmark_contribution'])}，"
                         f"未解释部分 {_pp(z['unexplained_return'])}（p={z['p_value']:.3f}）。")
        for _, z in sens[sens["model"] == "ols_two_factor"].iterrows():
            lines.append(f"- 双因子模型（{z['benchmark']}）：联合基准贡献 {_pp(z['benchmark_contribution'])}，"
                         f"未解释部分 {_pp(z['unexplained_return'])}（p={z['p_value']:.3f}）。{z.get('notes', '')}")
    skipped = batch_ledger[batch_ledger["status"] == "skipped"]
    if len(skipped):
        lines += ["", "未能估计的设定："]
        lines += [f"- {s['rationale']}：{s['notes']}" for _, s in skipped.iterrows()]
    lines += ["", "完整表格见 `sensitivity.md`。", ""]

    # ---- events ------------------------------------------------------------
    lines += ["## 4. 事件与信息时间", ""]
    lines.append(
        f"信息可得规则：以 T 日收盘 {close_time}（{tz_name}）为截止时间；此前首次公开的信息才可作为当日候选解释（same_session）；"
        f"收盘后或非交易时段首次公开的信息移至下一可交易时段考察（after_event），不计入当日解释。"
        f"本次 `events_aligned.csv` 共 {len(events)} 条：当日可得 {rel.get('same_session', 0)} 条，"
        f"移至下一可交易时段 {rel.get('after_event', 0)} 条，更早 {rel.get('prior', 0)} 条，"
        f"缺少精确时分 {rel.get('time_unknown', 0)} 条。"
    )
    lines.append("")
    if len(events):
        rows = [[e["event_id"], e["first_public_at"], e["timezone"], e["available_session"], e["relation"], e["title"]]
                for _, e in events.iterrows()]
        lines += _fmt_table(["编号", "首次公开时间", "时区", "可用交易时段", "与 T 的关系", "标题"], rows)
    else:
        nm = case.read_json(case.news_manifest_path) if case.news_manifest_path.exists() else {}
        nm_status = str(nm.get("status") or "")
        if nm_status == "all_failed":
            lines.append(f"自动新闻/公告检索失败（接口异常：{'; '.join(nm.get('errors') or [])}），**不能据此认定当日无公告**。")
        elif nm_status == "partial_failed":
            lines.append(f"部分新闻源检索失败（{'; '.join(nm.get('errors') or [])}），其余成功源未返回公告记录。")
        elif nm_status == "ok_empty":
            lines.append("已成功检索新闻与公告数据源，窗口内无公告记录（0 条）。")
        else:
            lines.append("未提供事件信息（`inputs/events.csv` 为空）。")
    if case.news_manifest_path.exists():
        nm = case.read_json(case.news_manifest_path)
        if nm.get("status") in ("all_failed", "partial_failed"):
            lines.append("")
            lines.append(f"- 新闻源状态：`{nm.get('status')}`（失败详情：{'; '.join(nm.get('errors') or [])}）")
    lines.append("")

    # ---- data sources ------------------------------------------------------
    lines += ["## 5. 数据来源与口径", ""]
    rows = []
    for var in ("stock_return", "market_return", "industry_return"):
        m = schemas.latest_ok_manifest_row(manifest, var)
        if m is None:
            if var == "industry_return":
                rows.append([var, "缺失", "—", "—", "—", "—", "—"])
            continue
        rows.append([var, m["provider"], m["raw_symbol"], m["endpoint"], m["row_count"],
                     f"{m['start_date']} 至 {m['end_date']}", f"`{m['snapshot_id']}`"])
    lines += _fmt_table(["变量", "供应商", "原始代码", "接口", "行数", "区间", "快照编号"], rows)
    lines += [
        "",
        f"- 价格口径：`{cfg.get('price_basis')}`；收益以小数进入模型，报告转为百分比。",
        f"- 收益区间按相同起止交易日匹配；缺价不填零，跨停牌区间已剔除（见 `data_checks.md`，共剔除 {summary.get('excluded_intervals', 0)} 个区间）。",
        f"- 晚于 T 的行情行未进入样本：{summary.get('future_rows_excluded', {}) or '无'}。",
    ]
    if cfg.get("benchmark_overlap_note"):
        lines.append(f"- {cfg['benchmark_overlap_note']}")
    st_checks = status.get("checks", {}) if isinstance(status, dict) else {}
    ind_gap = st_checks.get("industry_missing_dates") or []
    if ind_gap:
        lines.append(
            f"- 行业序列（{industry_name}）缺失 {len(ind_gap)} 个交易日（{'、'.join(ind_gap)}），"
            f"对应 {int(st_checks.get('industry_missing_fit_intervals', 0))} 个拟合区间不含行业收益；"
            f"这些区间仅在行业基准敏感性中剔除，主分析不受影响（见 `data_checks.md` 与第 3 节）。")
    div_note = _dividend_note(case, manifest, sample)
    if div_note:
        lines.append(f"- {div_note}")
    lines += [
        "- 原始数据保存在只读快照目录 `snapshots/`，清单与校验值见 `data_manifest.csv`。",
        "",
    ]

    # ---- limitations -------------------------------------------------------
    lines += ["## 6. 局限与未回答的问题", ""]
    reasons = status.get("reasons", [])
    if reasons:
        lines += [f"- {r}" for r in reasons]
    lines += [
        "- 本报告给出的是市场联动分解与统计意义上的异常程度，不是因果效应；把剩余部分归因于某条新闻需要额外证据（反事实、意外成分、同期干扰、识别假设）。",
        "- 回归只控制了一个基准指数；行业共同波动、风格因子和其他同期事件未纳入主模型。",
        "",
    ]

    # ---- reproducibility ---------------------------------------------------
    lines += [
        "## 7. 复现",
        "",
        "- 一键离线复算：`econ-agent run-all --offline --case <本目录>`",
        f"- 使用的复合快照：`{row['snapshot_id']}`（成员见 `snapshot_set.json`）",
        "- 模型运行记录：`specification_ledger.csv`（每次运行含运行编号、数据版本、样本区间、公式、标准误口径与滞后、样本量、估计值、区间、状态与采用理由）；完整输出见 `runs/`。",
        f"- 运行环境：Python {platform.python_version()}；econ-agent 引擎版本见 `econ_agent.__version__`。",
        "- 图表：`figures/decomposition.png`、`figures/residual_distribution.png`。",
        "",
    ]
    case.report_path.write_text("\n".join(lines), encoding="utf-8")
    _write_readme(case, cfg)
    case.mark_stage("report", next_command="（交付完成；如需修改问题请更新 research_spec.md 后回到对应阶段）")
    return {"report": str(case.report_path), "readme": str(case.readme_path)}


def _write_readme(case: Case, cfg: dict) -> None:
    lines = [
        f"# {cfg.get('case_id')} — 复现说明",
        "",
        "## 流程",
        "",
        "```",
        "fetch -> integrate -> validate -> estimate -> robustness -> plot -> report",
        "```",
        "",
        "## 文件",
        "",
        "| 文件 | 内容 |",
        "| --- | --- |",
        "| `research_spec.md` | 研究对象、日期、频率、比较对象、单位与信息截止时间 |",
        "| `identification.md` | 目标量、候选方法、主设定与替代解释 |",
        "| `data_request.csv` | 每个变量一行：标的、区间、口径、是否必需、缺失处理 |",
        "| `data_manifest.csv` | 每批数据的快照编号、供应商、接口、抓取时间、校验值 |",
        "| `analysis_sample.parquet` | 通过检查的分析样本（共同收益区间） |",
        "| `exclusions.csv` | 被剔除的收益区间及原因 |",
        "| `data_checks.md` / `data_status.json` | 数据检查报告与状态（通过/部分通过/暂停） |",
        "| `events_aligned.csv` | 公告时间对齐结果（可用交易时段） |",
        "| `specification_ledger.csv` | 全部模型运行记录（含未采用与跳过的设定） |",
        "| `runs/<run_id>.json` | 单次运行的完整输出（含拟合期残差） |",
        "| `sensitivity.md` | 窗口、标准误口径、零截距、基准变化的敏感性 |",
        "| `figures/` | 收益分解图、残差分布图 |",
        "| `report.md` | 用户摘要与技术附录 |",
        "| `review_report.md` | 复核意见、证据与处理记录 |",
        "| `checkpoint.md` | 当前进度、待核实假设、下一条命令 |",
        "",
        "## 命令",
        "",
        "```",
        "econ-agent init-case --case cases/<id> --event-date YYYY-MM-DD --stock <ticker> --market 000300.SH [--industry 801770.SW]",
        "econ-agent run-all --case cases/<id>",
        "econ-agent run-all --offline --case cases/<id>   # 仅用既有快照离线复算",
        "```",
        "",
        "原始数据位于 `snapshots/<snapshot_id>/`，为只读快照；同一快照和处理配置的离线重跑应复现相同的样本行、收益值和模型输出（数值容差 "
        f"{cfg.get('numeric_tolerance')}）。",
        "",
    ]
    case.readme_path.write_text("\n".join(lines), encoding="utf-8")
