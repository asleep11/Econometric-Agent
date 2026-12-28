"""Plot stage: decomposition waterfall and event residual vs fit-period residuals."""
from __future__ import annotations

import threading

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

from . import schemas  # noqa: E402
from .case import Case  # noqa: E402
from .estimate import PipelinePaused, ensure_estimable, fit_ols  # noqa: E402

_PLOT_LOCK = threading.Lock()
_CJK_FONTS = ["Microsoft YaHei", "SimHei", "Noto Sans CJK SC", "Source Han Sans SC", "DejaVu Sans"]


def _style() -> None:
    plt.rcParams["font.sans-serif"] = _CJK_FONTS
    plt.rcParams["axes.unicode_minus"] = False
    plt.rcParams["figure.dpi"] = 120


def main_run_row(case: Case) -> pd.Series:
    st = ensure_estimable(case)
    cfg = case.load_config()
    if not case.integration_summary_path.exists():
        raise PipelinePaused("missing integration_summary.json: rerun integrate and validate first")
    summary = case.read_json(case.integration_summary_path)
    cfg_T = str(cfg.get("event_date", ""))
    cfg_basis = str(cfg.get("price_basis", "price_return"))
    summary_snap = str(summary.get("composite_snapshot_id", ""))
    if str(summary.get("event_date", "")) != cfg_T:
        raise PipelinePaused(f"stale integration_summary event_date ({summary.get('event_date')} != {cfg_T})")
    if str(st.get("event_date", "")) != cfg_T:
        raise PipelinePaused(f"stale data_status event_date ({st.get('event_date')} != {cfg_T})")
    if str(st.get("composite_snapshot_id", "")) != summary_snap:
        raise PipelinePaused("stale data_status composite_snapshot_id mismatch")
    if str(summary.get("price_basis", cfg_basis)) != cfg_basis:
        raise PipelinePaused(f"stale price_basis ({summary.get('price_basis')} != {cfg_basis})")

    ledger = schemas.read_ledger(case.ledger_path)
    if ledger.empty:
        raise PipelinePaused("no adopted estimate in specification_ledger.csv")
    mask = (
        ledger["adopted"]
        & (ledger["status"] == "ok")
        & (ledger["case_id"] == str(cfg.get("case_id", "")))
        & (ledger["event_date"] == cfg_T)
        & (ledger["snapshot_id"] == summary_snap)
    )
    if "price_basis" in ledger.columns:
        pb = ledger["price_basis"].astype(str)
        mask = mask & ((pb == cfg_basis) | (pb == ""))
    main = ledger[mask]
    if main.empty:
        raise PipelinePaused(
            f"no adopted estimate matching current case_id={cfg.get('case_id')}, "
            f"event_date={cfg_T}, price_basis={cfg_basis}, snapshot_id={summary_snap}"
        )
    return main.iloc[-1]


def run_plots(case: Case) -> list[str]:
    with _PLOT_LOCK:
        return _run_plots_unlocked(case)


def _run_plots_unlocked(case: Case) -> list[str]:
    _style()
    row = main_run_row(case)
    detail = case.read_json(case.runs_dir / f"{row['run_id']}.json")
    residuals = np.asarray(detail["residuals"], dtype=float)
    case.figures_dir.mkdir(parents=True, exist_ok=True)
    out: list[str] = []

    market_contrib = float(row["benchmark_contribution"]) * 100.0
    intercept = float(row["intercept_contribution"]) * 100.0
    unexplained = float(row["unexplained_return"]) * 100.0
    actual = float(row["actual_return"]) * 100.0
    bench_name = str(case.load_config().get("market_name") if row["benchmark"] == "market"
                     else case.load_config().get("industry_name"))

    # --- figure 1: waterfall ------------------------------------------------
    fig, ax = plt.subplots(figsize=(7.2, 4.2))
    labels = [f"{bench_name}联动", "截距", "未解释部分", "合计（实际收益）"]
    bottoms = [0.0, market_contrib, market_contrib + intercept, 0.0]
    heights = [market_contrib, intercept, unexplained, actual]
    colors = ["#3b6ea5", "#8a8f98", "#c8553d" if unexplained < 0 else "#2e8b57", "#2f2f2f"]
    title = f"事件日收益分解（{row['event_date']}）"
    top = max(b + max(h, 0.0) for b, h in zip(bottoms, heights))
    bottom = min(b + min(h, 0.0) for b, h in zip(bottoms, heights))
    pad = 0.18 * max(top - bottom, 0.1)
    ax.set_ylim(bottom - pad, top + pad)
    for i, (b, h, c) in enumerate(zip(bottoms, heights, colors)):
        ax.bar(i, h, bottom=b, color=c, width=0.6, edgecolor="white")
        va = "bottom" if h >= 0 else "top"
        y_pos = b + h
        ax.text(i, y_pos + (pad * 0.12 if h >= 0 else -pad * 0.12), f"{h:+.2f}%", ha="center", va=va, fontsize=9)
    ax.axhline(0, color="black", linewidth=0.8)
    ax.set_xticks(range(len(labels)))
    ax.set_xticklabels(labels)
    ax.set_ylabel("对当日收益的贡献（%）")
    ax.set_title(title)
    fig.tight_layout()
    p1 = case.figures_dir / "decomposition.png"
    fig.savefig(p1)
    plt.close(fig)
    out.append(str(p1))

    # --- figure 2: event residual inside the fit residual distribution ------
    fig, ax = plt.subplots(figsize=(7.2, 4.2))
    res_pct = residuals * 100.0
    bins = min(30, max(8, int(np.sqrt(len(res_pct)))))
    ax.hist(res_pct, bins=bins, color="#9db4c0", edgecolor="white")
    ax.axvline(unexplained, color="#c8553d", linewidth=2.0)
    ymax = ax.get_ylim()[1]
    ax.annotate(
        f"事件日残差 {unexplained:+.2f}%\n第 {float(row['residual_percentile']) * 100:.0f} 百分位 · 双侧 p={float(row['p_value']):.3f}",
        xy=(unexplained, ymax * 0.82), xytext=(unexplained, ymax * 0.82),
        ha="left" if unexplained >= res_pct.mean() else "right",
        va="center", fontsize=9, color="#7a2e1f",
    )
    ax.set_xlabel("拟合期残差（%）")
    ax.set_ylabel("频数")
    ax.set_title(f"事件日残差在历史残差分布中的位置（拟合期 n={int(row['n'])}）")
    fig.tight_layout()
    p2 = case.figures_dir / "residual_distribution.png"
    fig.savefig(p2)
    plt.close(fig)
    out.append(str(p2))

    # --- figure 3: rolling beta stability (when history permits) ------------
    if case.sample_path.exists():
        sample = pd.read_parquet(case.sample_path)
        fit_all = sample[sample["sample_role"] == "fit"].sort_values("end_date").reset_index(drop=True)
        roll_w = 60
        if len(fit_all) >= roll_w + 5:
            dates_r, betas_r, lo_r, hi_r = [], [], [], []
            step = 1 if len(fit_all) <= 180 else 2
            for idx in range(roll_w, len(fit_all) + 1, step):
                sub = fit_all.iloc[idx - roll_w : idx]
                sub_fit = fit_ols(sub.assign(sample_role="fit"), window=roll_w,
                                  benchmark="market", se_type=str(row["se_type"]),
                                  alpha_level=float(case.load_config().get("alpha_level", 0.05)))
                dates_r.append(pd.Timestamp(sub["end_date"].iloc[-1]))
                betas_r.append(sub_fit["beta"])
                lo_r.append(sub_fit["beta_ci_low"])
                hi_r.append(sub_fit["beta_ci_high"])
            fig, ax = plt.subplots(figsize=(7.6, 4.0))
            ax.plot(dates_r, betas_r, color="#1f4e79", linewidth=1.8, label=f"滚动 {roll_w} 日 β")
            ax.fill_between(dates_r, lo_r, hi_r, color="#6ea8fe", alpha=0.22, label="95% 置信区间")
            ax.axhline(float(row["beta"]), color="#c8553d", linestyle="--", linewidth=1.2,
                       label=f"主设定 ({int(row['window'])} 日) β={float(row['beta']):.2f}")
            ax.set_ylabel("市场 β")
            ax.set_title(f"滚动 {roll_w} 日市场联动 β 稳定性检验")
            ax.legend(loc="best", fontsize=8.5)
            ax.grid(alpha=0.25, linestyle=":")
            fig.autofmt_xdate()
            fig.tight_layout()
            p3 = case.figures_dir / "beta_stability.png"
            fig.savefig(p3)
            plt.close(fig)
            out.append(str(p3))

    case.mark_stage("plot", next_command=f'econ-agent report --case "{case.root}"')
    return out
