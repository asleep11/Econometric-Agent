"""Extended econometric model suite for Econometric Agent.

Covers all non-single-index research tasks from Econometric_Agent_Workflow.md:
1. Descriptive volatility & drawdown regime analysis (`run_descriptive_analysis`)
2. Walk-forward out-of-sample volatility forecasting: Historical / EWMA / QML GARCH(1,1) / HAR-RV
   (`run_volatility_forecast`)
3. Event study & peer-control Difference-in-Differences with parallel-trends test & causal gate
   (`run_causal_event_study`)
4. Instrumental Variables / 2SLS with weak-IV F-test & Wu-Hausman test (`run_iv_2sls`)
5. Macro / dynamic VAR & Cholesky orthogonalized SVAR with ADF, Granger, IRF, FEVD
   (`run_var_analysis`, `run_var_for_case`)
"""
from __future__ import annotations

import json
import math
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
import statsmodels.api as sm  # noqa: E402
from scipy import optimize, stats  # noqa: E402
from statsmodels.tsa.api import VAR  # noqa: E402
from statsmodels.tsa.stattools import adfuller  # noqa: E402

from . import schemas  # noqa: E402
from .case import Case  # noqa: E402
from .estimate import PipelinePaused, ensure_estimable, fit_ols  # noqa: E402
from .plots import _PLOT_LOCK, _style  # noqa: E402


def _save_extended(case: Case, task: str, payload: dict, markdown: str) -> dict:
    case.extended_dir.mkdir(parents=True, exist_ok=True)
    jp = case.extended_dir / f"{task}.json"
    mp = case.extended_dir / f"{task}_report.md"
    jp.write_text(json.dumps(payload, ensure_ascii=False, indent=2, default=str), encoding="utf-8")
    mp.write_text(markdown, encoding="utf-8")
    return {"json": str(jp), "report": str(mp)}


def _load_sample_strict(case: Case) -> tuple[dict, pd.DataFrame]:
    ensure_estimable(case)
    cfg = case.load_config()
    if not case.sample_path.exists():
        raise PipelinePaused("analysis_sample.parquet missing; run integrate and validate first")
    sample = pd.read_parquet(case.sample_path)
    T = str(cfg["event_date"])
    sample = sample[sample["end_date"] <= T].sort_values("end_date").reset_index(drop=True)
    if sample.empty:
        raise PipelinePaused("empty analysis sample")
    return cfg, sample


# ---------------------------------------------------------------------------
# 1. Descriptive volatility & risk profile
# ---------------------------------------------------------------------------
def run_descriptive_analysis(case: Case) -> dict:
    cfg, sample = _load_sample_strict(case)
    r = sample["stock_return"].to_numpy(dtype=float)
    dates = pd.to_datetime(sample["end_date"])
    T = str(cfg["event_date"])
    ann = math.sqrt(252.0)

    def _roll_vol(w: int) -> float | None:
        if len(r) < w:
            return None
        return float(np.std(r[-w:], ddof=1) * ann)

    cum = np.cumprod(1.0 + r)
    peak = np.maximum.accumulate(cum)
    dd = cum / peak - 1.0
    max_dd = float(dd.min())
    q = np.quantile(r, [0.05, 0.25, 0.50, 0.75, 0.95])
    ev_ret = float(r[-1])
    vol20 = _roll_vol(20)
    vol60 = _roll_vol(60)
    vol120 = _roll_vol(120)
    vol20_prev = float(np.std(r[-40:-20], ddof=1) * ann) if len(r) >= 40 else None
    regime_ratio = (vol20 / vol20_prev) if (vol20 and vol20_prev and vol20_prev > 0) else None
    ev_z = float((ev_ret - np.mean(r[:-1])) / np.std(r[:-1], ddof=1)) if len(r) > 5 and np.std(r[:-1], ddof=1) > 0 else float("nan")

    fig_path = case.figures_dir / "volatility_regime.png"
    case.figures_dir.mkdir(parents=True, exist_ok=True)
    with _PLOT_LOCK:
        _style()
        fig, ax = plt.subplots(figsize=(7.6, 4.0))
        s = pd.Series(r, index=dates)
        if len(s) >= 20:
            ax.plot(dates, s.rolling(20).std() * ann * 100.0, color="#c8553d", linewidth=1.6, label="20日年化波动率 (%)")
        if len(s) >= 60:
            ax.plot(dates, s.rolling(60).std() * ann * 100.0, color="#1f4e79", linewidth=1.8, label="60日年化波动率 (%)")
        ax.set_ylabel("年化波动率（%）")
        ax.set_title(f"{cfg.get('stock_name', '个股')}历史滚动波动率（截至 {T}）")
        ax.legend(loc="best", fontsize=9)
        ax.grid(alpha=0.25, linestyle=":")
        fig.autofmt_xdate()
        fig.tight_layout()
        fig.savefig(fig_path)
        plt.close(fig)

    res = {
        "task": "describe",
        "case_id": cfg["case_id"],
        "event_date": T,
        "n_obs": int(len(r)),
        "mean_daily_return": float(np.mean(r)),
        "std_daily_return": float(np.std(r, ddof=1)),
        "annualized_vol_all": float(np.std(r, ddof=1) * ann),
        "annualized_vol_20d": vol20,
        "annualized_vol_60d": vol60,
        "annualized_vol_120d": vol120,
        "vol_20d_vs_prior_20d_ratio": float(regime_ratio) if regime_ratio is not None else None,
        "skewness": float(stats.skew(r, bias=False)) if len(r) > 3 else None,
        "excess_kurtosis": float(stats.kurtosis(r, bias=False)) if len(r) > 4 else None,
        "max_drawdown": max_dd,
        "quantiles": {"p05": float(q[0]), "p25": float(q[1]), "p50": float(q[2]), "p75": float(q[3]), "p95": float(q[4])},
        "event_return": ev_ret,
        "event_zscore": ev_z,
        "figures": ["figures/volatility_regime.png"],
    }
    md = "\n".join([
        f"# 描述性波动与风险分析 — {cfg.get('stock_name', '个股')}（截至 {T}）",
        "",
        f"- 有效样本：{len(r)} 个交易区间；当日收益：{ev_ret*100:+.2f}%（历史 z={ev_z:.2f}）",
        f"- 20日/60日/120日年化波动率："
        f"{f'{vol20*100:.2f}%' if vol20 is not None else '—'} / "
        f"{f'{vol60*100:.2f}%' if vol60 is not None else '—'} / "
        f"{f'{vol120*100:.2f}%' if vol120 is not None else '—'}",
        (f"- 近20日波动率 / 前20日波动率：{regime_ratio:.2f}x" if regime_ratio is not None else "- 近20日对比：样本不足"),
        f"- 最大回撤：{max_dd*100:.2f}%；偏度：{res['skewness']:.3f}；超额峰度：{res['excess_kurtosis']:.3f}",
        "",
        "![滚动波动率](figures/volatility_regime.png)",
        "",
    ])
    paths = _save_extended(case, "describe", res, md)
    res["artifacts"] = paths
    return res


# ---------------------------------------------------------------------------
# 2. Walk-forward Out-of-Sample Volatility Forecasting
# ---------------------------------------------------------------------------
def _garch11_one_step_var(returns: np.ndarray, omega: float, alpha: float, beta: float) -> float:
    """Single canonical GARCH(1,1) 1-step-ahead variance forecast using returns strictly up to t-1.

    Uses each centered observation r[0..n-1] exactly once — no double-update of r[-1].
    """
    r = np.asarray(returns, dtype=float)
    rc = r - np.mean(r)
    var0 = float(np.var(rc)) if np.var(rc) > 1e-10 else 1e-4
    h = var0
    for x in rc:
        h = max(1e-12, omega + alpha * (x ** 2) + beta * h)
    return float(h)


def _fit_garch11_qml(returns: np.ndarray) -> tuple[float, float, float, float]:
    """Fit zero-mean GARCH(1,1) via QML (returns in decimal). Returns (omega, alpha, beta, next_var)."""
    r = np.asarray(returns, dtype=float)
    r = r - np.mean(r)
    var0 = float(np.var(r)) if np.var(r) > 1e-10 else 1e-4

    def _nll(params):
        omega, alpha, beta = params
        if omega <= 1e-10 or alpha < 0 or beta < 0 or alpha + beta >= 0.999:
            return 1e12
        h = np.empty_like(r)
        h[0] = var0
        for t in range(1, len(r)):
            h[t] = omega + alpha * (r[t - 1] ** 2) + beta * h[t - 1]
            if h[t] <= 1e-12:
                return 1e12
        return 0.5 * float(np.sum(np.log(h) + (r ** 2) / h))

    x0 = np.array([0.05 * var0, 0.08, 0.85])
    bounds = [(1e-10, var0 * 2.0), (1e-6, 0.45), (0.1, 0.98)]
    opt = optimize.minimize(_nll, x0=x0, method="L-BFGS-B", bounds=bounds)
    omega, alpha, beta = opt.x if opt.success and (opt.x[1] + opt.x[2] < 0.999) else x0
    next_h = _garch11_one_step_var(r, float(omega), float(alpha), float(beta))
    return float(omega), float(alpha), float(beta), float(next_h)


def _ewma_next_var(returns: np.ndarray, lam: float = 0.94) -> float:
    r = np.asarray(returns, dtype=float)
    r = r - np.mean(r)
    h = float(np.var(r[: min(20, len(r))])) if len(r) > 2 else float(np.var(r))
    h = max(h, 1e-10)
    for x in r:
        h = lam * h + (1.0 - lam) * (x ** 2)
    return float(max(h, 1e-12))


def _har_rv_next_var(returns: np.ndarray) -> float:
    """HAR-type model on squared returns (1d, 5d, 22d averages)."""
    r2 = np.asarray(returns, dtype=float) ** 2
    if len(r2) < 40:
        return float(max(np.mean(r2[-20:]), 1e-12))
    rows_X, rows_y = [], []
    for t in range(22, len(r2)):
        rows_X.append([1.0, r2[t - 1], np.mean(r2[t - 5 : t]), np.mean(r2[t - 22 : t])])
        rows_y.append(r2[t])
    X = np.asarray(rows_X, dtype=float)
    y = np.asarray(rows_y, dtype=float)
    beta, *_ = np.linalg.lstsq(X, y, rcond=None)
    x_next = np.array([1.0, r2[-1], np.mean(r2[-5:]), np.mean(r2[-22:])])
    pred = float(x_next @ beta)
    floor = max(1e-10, 0.05 * float(np.mean(r2[-60:])))
    return float(max(pred, floor))


def _forecast_variance_path(omega: float, alpha: float, beta: float, h1: float, horizon: int) -> list[float]:
    uncond = omega / max(1.0 - alpha - beta, 1e-4)
    path = [h1]
    for _ in range(1, max(1, horizon)):
        prev = path[-1]
        path.append(float(omega + (alpha + beta) * prev if alpha + beta < 0.999 else uncond))
    return path


def run_volatility_forecast(case: Case, *, horizon: int = 1, oos_days: int = 40) -> dict:
    """Walk-forward out-of-sample 1-step-ahead volatility forecast with strict <=T cutoff."""
    cfg, sample = _load_sample_strict(case)
    r = sample["stock_return"].to_numpy(dtype=float)
    dates = sample["end_date"].tolist()
    T = str(cfg["event_date"])
    if len(r) < 60:
        raise PipelinePaused(f"insufficient observations for volatility forecasting: need >= 60, have {len(r)}")

    n_oos = int(min(max(10, oos_days), max(10, len(r) // 4)))
    start_idx = len(r) - n_oos
    # Fit GARCH params once on pre-OOS window (expanding recalibration every 10 steps for speed & honesty)
    preds: dict[str, list[float]] = {"hist20": [], "ewma": [], "garch11": [], "har_rv": []}
    actual_r2: list[float] = []
    oos_dates: list[str] = []
    g_params = _fit_garch11_qml(r[:start_idx])[:3]

    for i in range(start_idx, len(r)):
        hist = r[:i]
        actual_r2.append(float(r[i] ** 2))
        oos_dates.append(str(dates[i]))
        preds["hist20"].append(float(max(np.var(hist[-20:], ddof=1), 1e-12)))
        preds["ewma"].append(_ewma_next_var(hist, lam=0.94))
        if (i - start_idx) % 10 == 0 and i >= 60:
            g_params = _fit_garch11_qml(hist)[:3]
        om, al, be = g_params
        preds["garch11"].append(_garch11_one_step_var(hist, om, al, be))
        preds["har_rv"].append(_har_rv_next_var(hist))

    y_true = np.asarray(actual_r2, dtype=float)
    metrics: dict[str, dict] = {}
    for m_name, p_list in preds.items():
        yh = np.maximum(np.asarray(p_list, dtype=float), 1e-12)
        rmse_var = float(np.sqrt(np.mean((yh - y_true) ** 2)))
        qlike = float(np.mean(np.log(yh) + y_true / yh))
        metrics[m_name] = {
            "oos_rmse_var": rmse_var,
            "oos_qlike": qlike,
            "mean_pred_daily_vol": float(np.mean(np.sqrt(yh))),
        }

    best_model = min(metrics.keys(), key=lambda k: metrics[k]["oos_qlike"])

    # Full-sample (<= T) forecast for T+1..T+horizon
    om_f, al_f, be_f, h1_garch = _fit_garch11_qml(r)
    next_vars = {
        "hist20": float(max(np.var(r[-20:], ddof=1), 1e-12)),
        "ewma": _ewma_next_var(r, lam=0.94),
        "garch11": h1_garch,
        "har_rv": _har_rv_next_var(r),
    }
    ann = math.sqrt(252.0)
    forecasts = {}
    for m_name, h1 in next_vars.items():
        sig = math.sqrt(h1)
        forecasts[m_name] = {
            "next_daily_vol": float(sig),
            "next_annualized_vol": float(sig * ann),
            "ret_95_low": float(-1.96 * sig),
            "ret_95_high": float(1.96 * sig),
        }
    garch_path = [math.sqrt(v) for v in _forecast_variance_path(om_f, al_f, be_f, h1_garch, horizon)]

    fig_path = case.figures_dir / "volatility_forecast.png"
    case.figures_dir.mkdir(parents=True, exist_ok=True)
    with _PLOT_LOCK:
        _style()
        fig, ax = plt.subplots(figsize=(7.8, 4.1))
        dts = pd.to_datetime(oos_dates)
        ax.plot(dts, np.sqrt(y_true) * 100.0, color="#adb5bd", linewidth=1.1, label="样本外实现日波动 |r_t| (%)")
        ax.plot(dts, np.sqrt(preds["hist20"]) * 100.0, linestyle="--", color="#6c757d", linewidth=1.2, label="历史20日基准")
        ax.plot(dts, np.sqrt(preds["ewma"]) * 100.0, color="#0d6efd", linewidth=1.5, label="EWMA (λ=0.94)")
        ax.plot(dts, np.sqrt(preds["garch11"]) * 100.0, color="#c8553d", linewidth=1.7, label="GARCH(1,1) QML")
        ax.plot(dts, np.sqrt(preds["har_rv"]) * 100.0, color="#198754", linewidth=1.4, label="HAR-r² (日收益平方代理)")
        ax.set_ylabel("日波动率（%）")
        ax.set_title(f"{cfg.get('stock_name', '个股')}样本外波动率预测对比（最后 {n_oos} 日，信息截止 {T}）")
        ax.legend(loc="best", fontsize=8.5)
        ax.grid(alpha=0.25, linestyle=":")
        fig.autofmt_xdate()
        fig.tight_layout()
        fig.savefig(fig_path)
        plt.close(fig)

    best_f = forecasts[best_model]
    res = {
        "task": "forecast",
        "case_id": cfg["case_id"],
        "event_date": T,
        "info_cutoff": f"{T} 15:00 Asia/Shanghai",
        "n_total": int(len(r)),
        "oos_days": n_oos,
        "best_model_by_qlike": best_model,
        "garch_params": {"omega": om_f, "alpha": al_f, "beta": be_f, "persistence": float(al_f + be_f)},
        "metrics": metrics,
        "next_day_forecasts": forecasts,
        "recommended_forecast": {
            "model": best_model,
            **best_f,
            "garch_horizon_daily_vol": garch_path,
        },
        "figures": ["figures/volatility_forecast.png"],
    }
    labels = {"hist20": "历史20日基准", "ewma": "EWMA (λ=0.94)", "garch11": "GARCH(1,1)", "har_rv": "HAR-r² (日收益平方代理)"}
    rows_md = [
        f"| {labels[m]} | {forecasts[m]['next_daily_vol']*100:.2f}% | {forecasts[m]['next_annualized_vol']*100:.1f}% | "
        f"[{forecasts[m]['ret_95_low']*100:+.2f}%, {forecasts[m]['ret_95_high']*100:+.2f}%] | "
        f"{metrics[m]['oos_qlike']:.4f} | {metrics[m]['oos_rmse_var']:.6f} |"
        for m in ("hist20", "ewma", "garch11", "har_rv")
    ]
    md = "\n".join([
        f"# 样本外波动率预测 — {cfg.get('stock_name', '个股')}（信息截止 {T}）",
        "",
        f"严格遵循无前视约束：所有模型仅使用截至 `{T}` 收盘的历史收益率（共 {len(r)} 期，样本外滚动评估最后 {n_oos} 日）。",
        f"按样本外 **QLIKE 损失**（越小越好）排序，最优模型为 **{labels[best_model]}**：预测下一交易日日波动率为 **{best_f['next_daily_vol']*100:.2f}%**"
        f"（年化 {best_f['next_annualized_vol']*100:.1f}%），对应 95% 单日收益预测区间 **[{best_f['ret_95_low']*100:+.2f}%, {best_f['ret_95_high']*100:+.2f}%]**。",
        "",
        "| 模型 | 下一日波动率 | 年化波动率 | 95% 收益区间 | OOS QLIKE | OOS RMSE(方差) |",
        "| --- | ---: | ---: | --- | ---: | ---: |",
        *rows_md,
        "",
        f"GARCH(1,1) QML 参数：ω={om_f:.2e}，α={al_f:.3f}，β={be_f:.3f}，持续性 α+β={al_f+be_f:.3f}。",
        "说明：回测与正式预测共用同一一步递推函数 `_garch11_one_step_var`（每期历史观测仅递推一次）；因无日内高频数据，HAR 模型采用日收益率平方 r² 作为已实现方差代理（HAR-r²）。",
        "",
        "![样本外波动率预测](figures/volatility_forecast.png)",
        "",
    ])
    paths = _save_extended(case, "forecast", res, md)
    res["artifacts"] = paths
    return res


# ---------------------------------------------------------------------------
# 3. Event Study & Peer-Control Difference-in-Differences (DID)
# ---------------------------------------------------------------------------
def run_causal_event_study(case: Case, *, pre_window: int = 5, est_window: int = 120) -> dict:
    """Multi-day pre-event/event AR & CAR + control-group DID with parallel-trends test.

    Enforces strict identification gates:
    - Clock-time precision (`same_session` events required for day-T news attribution).
    - Pre-event parallel trends joint F-test (H0: delta_{-pre..-2} = 0).
    - Discloses control-group mechanical overlap when only `industry_return` is available.
    """
    cfg, sample = _load_sample_strict(case)
    T = str(cfg["event_date"])
    if len(sample) < pre_window + 25:
        raise PipelinePaused(f"insufficient rows for event study: have {len(sample)}")
    if str(sample["end_date"].iloc[-1]) != T:
        raise PipelinePaused(f"missing_event_row: sample ends on {sample['end_date'].iloc[-1]}, expected {T}")

    # Assign exact trading-day relative index directly on the aligned calendar ending on T
    sample = sample.copy()
    sample["rel_day"] = np.arange(len(sample)) - (len(sample) - 1)

    # Estimation sample ends strictly before the event window [T - pre_window, T]
    ev_start_idx = len(sample) - (pre_window + 1)
    est_df = sample.iloc[:ev_start_idx].copy()
    win_df = sample.iloc[ev_start_idx:].copy().reset_index(drop=True)
    use_w = min(est_window, len(est_df))
    fit = fit_ols(est_df.assign(sample_role="fit"), window=use_w, benchmark="market", se_type="hac")

    rel_days = list(range(-pre_window, 1))
    ar_rows = []
    car = 0.0
    for k, (_, r) in zip(rel_days, win_df.iterrows()):
        pred = fit["alpha"] + fit["beta"] * float(r["market_return"])
        ar = float(r["stock_return"]) - pred
        if k >= 0:
            car += ar
        v = np.array([1.0, float(r["market_return"])])
        pred_se = float(np.sqrt(max(fit["sigma"] ** 2 + float(v @ fit["cov_params"] @ v), 1e-12)))
        t_val = ar / pred_se
        p_val = float(2.0 * stats.t.sf(abs(t_val), df=max(1, fit["n"] - 2)))
        ar_rows.append({
            "rel_day": int(k),
            "end_date": str(r["end_date"]),
            "stock_return": float(r["stock_return"]),
            "market_return": float(r["market_return"]),
            "ar": float(ar),
            "se": pred_se,
            "t_stat": float(t_val),
            "p_value": p_val,
        })

    # Control-group DID: verify event-window & event-day T are NOT missing in the control!
    control_col = "peer_return" if ("peer_return" in sample.columns and sample["peer_return"].notna().sum() >= pre_window + 20) else (
        "industry_return" if ("industry_return" in sample.columns and sample["industry_return"].notna().sum() >= pre_window + 20) else None
    )
    did_result: dict | None = None
    parallel_ok = False
    control_overlap = False
    control_missing_event_win = False
    if control_col is not None:
        control_overlap = control_col == "industry_return"
        panel_df = sample.tail(min(60, len(sample))).copy()
        ev_slice = panel_df[panel_df["rel_day"] >= -pre_window]
        if len(ev_slice) < pre_window + 1 or ev_slice[control_col].isna().any() or ev_slice["stock_return"].isna().any():
            control_missing_event_win = True
        else:
            # Drop missing control observations ONLY inside the pre-window baseline (k < -pre_window)
            base_slice = panel_df[panel_df["rel_day"] < -pre_window].dropna(subset=["stock_return", control_col])
            if len(base_slice) >= 15:
                sub = pd.concat([base_slice, ev_slice], ignore_index=True).sort_values("rel_day").reset_index(drop=True)
                sub_rel = sub["rel_day"].to_numpy(dtype=int)
                diff = (sub["stock_return"] - sub[control_col]).to_numpy(dtype=float)
                # Include dummies for ALL k in [-pre_window, ..., -1, 0].
                # Intercept is strictly the mean treated-minus-control difference in the pre-window baseline (k < -pre_window).
                lead_ks = list(range(-pre_window, 1))
                D_cols = [(sub_rel == k).astype(float) for k in lead_ks]
                X = np.column_stack([np.ones(len(sub))] + D_cols)
                # Each event-window indicator has 1 obs -> classical OLS covariance (from baseline) gives full-rank F-test.
                res = sm.OLS(diff, X).fit()
                dyn = {}
                for idx, k in enumerate(lead_ks, start=1):
                    ci = res.conf_int()[idx]
                    dyn[str(k)] = {
                        "rel_day": int(k),
                        "end_date": str(sub.loc[sub_rel == k, "end_date"].iloc[0]),
                        "coef": float(res.params[idx]),
                        "se": float(res.bse[idx]),
                        "ci_low": float(ci[0]),
                        "ci_high": float(ci[1]),
                        "p_value": float(res.pvalues[idx]),
                    }
                pre_indices = [idx for idx, k in enumerate(lead_ks, start=1) if k < 0]
                if pre_indices:
                    R = np.zeros((len(pre_indices), X.shape[1]))
                    for r_i, c_i in enumerate(pre_indices):
                        R[r_i, c_i] = 1.0
                    wt = res.f_test(R)
                    pt_stat = float(np.asarray(wt.fvalue).squeeze())
                    pt_p = float(np.asarray(wt.pvalue).squeeze())
                    parallel_ok = bool(pt_p >= 0.10)
                else:
                    pt_stat, pt_p, parallel_ok = float("nan"), float("nan"), False
                ev_dyn = dyn["0"]
                did_result = {
                    "control_variable": control_col,
                    "control_overlap_warning": control_overlap,
                    "baseline_label": f"事前基线期 k < -{pre_window}（共 {len(base_slice)} 期均值）",
                    "baseline_periods": int(len(base_slice)),
                    "panel_periods": int(len(sub)),
                    "dynamic_effects": dyn,
                    "event_day_date": ev_dyn["end_date"],
                    "event_day_did_effect": ev_dyn["coef"],
                    "event_day_did_se": ev_dyn["se"],
                    "event_day_did_p_value": ev_dyn["p_value"],
                    "pretrend_joint_stat": pt_stat,
                    "pretrend_p_value": pt_p,
                    "parallel_trends_pass": parallel_ok,
                }

    # Event-timing gate from events_aligned.csv
    events = schemas.read_events_aligned(case.events_aligned_path)
    same_events = events[events["relation"] == "same_session"] if len(events) else events
    unk_events = events[events["relation"] == "time_unknown"] if len(events) else events
    after_events = events[events["relation"] == "after_event"] if len(events) else events

    blockers: list[str] = []
    if len(same_events) == 0:
        blockers.append("no_same_session_announcement: 未找到 T 日收盘前首次公开且带精确时分的公告")
    if len(unk_events) > 0:
        blockers.append(f"time_unknown_announcements: {len(unk_events)} 条公告缺少具体时分，无法判断发生于收盘前还是收盘后")
    if len(same_events) > 1:
        blockers.append(f"confounding_events: T 日收盘前有 {len(same_events)} 条同期公告，单一事件归因存在混淆")
    if control_missing_event_win:
        blockers.append(f"control_missing_in_event_window: 对照组 {control_col} 在事件日 {T} 或事件窗内存在缺失，已停止 DID 估计")
    elif did_result is None:
        blockers.append("no_control_group: 缺少同行或行业对照组，无法构造反事实 DID")
    else:
        if not parallel_ok:
            blockers.append(f"parallel_trends_rejected: 事前平行趋势联合检验 p={did_result['pretrend_p_value']:.3f} < 0.10")
        if control_overlap:
            blockers.append("control_overlap: 对照组为包含目标股票的行业指数（建议改用剔除自身的 peer_return）")

    verdict = "conditional_did_supported" if not blockers else "identification_blocked_association_only"
    verdict_cn = (
        "满足有条件 DID 识别前提（事前检验未拒绝不等同于证明平行趋势，仍需人工核验公告意外成分与未观测混淆）"
        if not blockers
        else "因果识别未通过，仅可报告相关偏离（AR/DID 关联）"
    )

    # Plot event study AR / dynamic DID
    fig_path = case.figures_dir / "did_event_study.png"
    case.figures_dir.mkdir(parents=True, exist_ok=True)
    with _PLOT_LOCK:
        _style()
        fig, ax = plt.subplots(figsize=(7.6, 4.1))
        if did_result:
            ks = sorted(int(k) for k in did_result["dynamic_effects"].keys())
            coefs = [did_result["dynamic_effects"][str(k)]["coef"] * 100.0 for k in ks]
            errs = [did_result["dynamic_effects"][str(k)]["se"] * 1.96 * 100.0 for k in ks]
            ax.errorbar(ks, coefs, yerr=errs, fmt="o-", color="#1f4e79", capsize=4, linewidth=1.6,
                        label=f"动态 DID vs {control_col}（相对事前基线期 k<-{pre_window} 均值，95% CI）")
            ax.set_ylabel(f"相对事前基线期（k < -{pre_window} 均值）超额收益差（%）")
            ax.set_title(f"事件研究动态 DID（事前联合检验 p={did_result['pretrend_p_value']:.3f}，未拒绝≠证明平行）")
        else:
            ks = [r["rel_day"] for r in ar_rows]
            ars = [r["ar"] * 100.0 for r in ar_rows]
            errs = [r["se"] * 1.96 * 100.0 for r in ar_rows]
            ax.errorbar(ks, ars, yerr=errs, fmt="s-", color="#c8553d", capsize=4, linewidth=1.6, label="市场模型 AR (95% CI)")
            ax.set_ylabel("异常收益 AR（%）")
            ax.set_title("多窗口异常收益 AR（对照组缺失或不可用，非因果 DID）")
        ax.axhline(0, color="black", linewidth=0.8)
        ax.axvline(0, color="#c8553d", linestyle="--", linewidth=1.0, alpha=0.7)
        ax.set_xlabel("相对事件日 k（交易日）")
        ax.legend(loc="best", fontsize=8.0)
        ax.grid(alpha=0.25, linestyle=":")
        fig.tight_layout()
        fig.savefig(fig_path)
        plt.close(fig)

    res = {
        "task": "did",
        "case_id": cfg["case_id"],
        "event_date": T,
        "est_window_used": int(use_w),
        "ar_series": ar_rows,
        "car_event_day": float(car),
        "did": did_result,
        "same_session_events": int(len(same_events)),
        "after_event_events": int(len(after_events)),
        "time_unknown_events": int(len(unk_events)),
        "identification_blockers": blockers,
        "identification_verdict": verdict,
        "identification_verdict_cn": verdict_cn,
        "figures": ["figures/did_event_study.png"],
    }
    md_lines = [
        f"# 事件研究与双重差分（DID）识别检验 — {cfg.get('stock_name', '个股')}（{T}）",
        "",
        f"**识别结论：{verdict_cn}**（`{verdict}`）",
        "",
        f"- 市场模型估计期（严格早于事件窗）：`n={use_w}`，T 日异常收益 AR={ar_rows[-1]['ar']*100:+.2f}%（p={ar_rows[-1]['p_value']:.4f}）",
        f"- 事件信息核验：当日可得 `same_session` {len(same_events)} 条，盘后顺延 {len(after_events)} 条，时分不明 {len(unk_events)} 条",
    ]
    if did_result:
        md_lines.append(
            f"- 对照组 `{did_result['control_variable']}`（基线：{did_result['baseline_label']}）：事件日（`{did_result['event_day_date']}`）DID 估计={did_result['event_day_did_effect']*100:+.2f}% "
            f"(p={did_result['event_day_did_p_value']:.4f})；事前联合检验 F={did_result['pretrend_joint_stat']:.3f}，p={did_result['pretrend_p_value']:.4f}"
        )
        md_lines.append("- 方法论提醒：**事前联合检验未拒绝零假设不等同于证明平行趋势成立**（低检验功效或结构变化仍可能隐藏事前偏差）。")
    if blockers:
        md_lines += ["", "## 识别阻塞项（因此不能作新闻因果断言）", ""] + [f"- `{b}`" for b in blockers]
    md_lines += ["", "![事件研究与DID](figures/did_event_study.png)", ""]
    paths = _save_extended(case, "did", res, "\n".join(md_lines))
    res["artifacts"] = paths
    return res


# ---------------------------------------------------------------------------
# 4. Instrumental Variables / Two-Stage Least Squares (2SLS)
# ---------------------------------------------------------------------------
def run_iv_2sls(df: pd.DataFrame, *, y_col: str, endog_col: str,
                instr_cols: list[str], exog_cols: list[str] | None = None,
                se_type: str = "hac") -> dict:
    """Closed-form 2SLS with correct residual covariance, weak-IV F-test & Wu-Hausman test."""
    exog_cols = list(exog_cols or [])
    needed = [y_col, endog_col] + list(instr_cols) + exog_cols
    data = df[needed].dropna().copy()
    n = len(data)
    if n < len(needed) + 10:
        raise ValueError(f"insufficient rows for 2SLS: have {n}")

    y = data[y_col].to_numpy(dtype=float)
    d = data[endog_col].to_numpy(dtype=float)
    Z_excl = data[list(instr_cols)].to_numpy(dtype=float)
    W = data[exog_cols].to_numpy(dtype=float) if exog_cols else np.empty((n, 0))

    ones = np.ones((n, 1))
    Z = np.column_stack([ones, W, Z_excl])
    X = np.column_stack([ones, W, d.reshape(-1, 1)])
    k = X.shape[1]

    # First stage: d = Z pi + v
    fs_full = sm.OLS(d, Z).fit()
    fs_restr = sm.OLS(d, np.column_stack([ones, W])).fit()
    df1 = Z_excl.shape[1]
    df2 = n - Z.shape[1]
    rss_r, rss_f = float(fs_restr.ssr), float(fs_full.ssr)
    f_stat = ((rss_r - rss_f) / df1) / max(rss_f / max(df2, 1), 1e-18)
    f_pval = float(stats.f.sf(f_stat, df1, max(df2, 1)))
    d_hat = np.asarray(fs_full.fittedvalues, dtype=float)
    v_hat = np.asarray(fs_full.resid, dtype=float)

    # Second stage using X_hat, residuals evaluated at ACTUAL X!
    X_hat = np.column_stack([ones, W, d_hat.reshape(-1, 1)])
    XtX_inv = np.linalg.inv(X_hat.T @ X_hat)
    beta = XtX_inv @ (X_hat.T @ y)
    resid = y - X @ beta

    if se_type == "hac":
        L = max(1, int(np.floor(4.0 * (n / 100.0) ** (2.0 / 9.0))))
        S = np.zeros((k, k))
        scores = X_hat * resid[:, None]
        S += scores.T @ scores
        for l in range(1, L + 1):
            w = 1.0 - l / (L + 1.0)
            Gamma = scores[l:].T @ scores[:-l]
            S += w * (Gamma + Gamma.T)
        cov = XtX_inv @ S @ XtX_inv
    elif se_type == "hc3":
        s2 = (resid ** 2)[:, None]
        cov = XtX_inv @ ((X_hat * s2).T @ X_hat) @ XtX_inv
    else:
        sigma2 = float((resid @ resid) / max(n - k, 1))
        cov = sigma2 * XtX_inv

    se = np.sqrt(np.maximum(np.diag(cov), 1e-24))
    t_stats = beta / se
    p_vals = 2.0 * stats.t.sf(np.abs(t_stats), df=max(1, n - k))
    endog_idx = k - 1
    t_crit = float(stats.t.ppf(0.975, df=max(1, n - k)))

    # Wu-Hausman endogeneity test (control function: y ~ X + v_hat)
    cf_res = sm.OLS(y, np.column_stack([X, v_hat.reshape(-1, 1)])).fit()
    wh_stat = float(cf_res.tvalues[-1] ** 2)
    wh_p = float(cf_res.pvalues[-1])

    weak_iv = bool(f_stat < 10.0)
    names = ["const"] + exog_cols + [endog_col]
    return {
        "model": "iv_2sls",
        "n": int(n),
        "se_type": se_type,
        "endog_col": endog_col,
        "instruments": list(instr_cols),
        "beta_endog": float(beta[endog_idx]),
        "se_endog": float(se[endog_idx]),
        "t_endog": float(t_stats[endog_idx]),
        "p_endog": float(p_vals[endog_idx]),
        "ci_95_low": float(beta[endog_idx] - t_crit * se[endog_idx]),
        "ci_95_high": float(beta[endog_idx] + t_crit * se[endog_idx]),
        "first_stage_f": float(f_stat),
        "first_stage_p": f_pval,
        "weak_instrument": weak_iv,
        "wu_hausman_stat": wh_stat,
        "wu_hausman_p": wh_p,
        "params": {name: float(b) for name, b in zip(names, beta)},
        "se": {name: float(s) for name, s in zip(names, se)},
        "verdict": "weak_instrument_warning" if weak_iv else "iv_first_stage_ok",
    }


# ---------------------------------------------------------------------------
# 5. Macro / Dynamic VAR & Cholesky Orthogonalized SVAR
# ---------------------------------------------------------------------------
def run_var_analysis(df: pd.DataFrame, variables: list[str], *,
                     maxlags: int = 5, horizon: int = 10,
                     fig_path: Path | None = None, title: str = "VAR / Cholesky SVAR 正交脉冲响应") -> dict:
    """Stationarity-checked VAR + Granger causality + orthogonalized IRF & FEVD."""
    raw = df[variables].dropna().copy().reset_index(drop=True)
    if len(raw) < 30:
        raise ValueError(f"insufficient rows for VAR: need >= 30, have {len(raw)}")

    adf_report = {}
    transformed = {}
    for col in variables:
        s = raw[col].to_numpy(dtype=float)
        try:
            pval = float(adfuller(s, autolag="AIC", result_object=False)[1])
        except TypeError:
            pval = float(adfuller(s, autolag="AIC")[1])
        except Exception:  # noqa: BLE001
            pval = 1.0
        if pval >= 0.05:
            transformed[col] = np.diff(s)
            adf_report[col] = {"raw_adf_p": pval, "differenced": True, "note": "非平稳，已做一阶差分"}
        else:
            transformed[col] = s[1:] if any(v.get("differenced") for v in adf_report.values()) else s
            adf_report[col] = {"raw_adf_p": pval, "differenced": False, "note": "平稳（原序列）"}

    min_len = min(len(v) for v in transformed.values())
    mat = pd.DataFrame({col: transformed[col][-min_len:] for col in variables})
    safe_max = max(1, min(int(maxlags), len(mat) // (len(variables) * 5 + 3)))
    model = VAR(mat)
    sel = model.select_order(maxlags=safe_max)
    chosen_lag = int(sel.aic or 1)
    chosen_lag = max(1, min(chosen_lag, safe_max))
    res = model.fit(chosen_lag)

    granger = {}
    for target in variables:
        for cause in variables:
            if target == cause:
                continue
            try:
                gt = res.test_causality(target, [cause], kind="f")
                granger[f"{cause}->{target}"] = {"f_stat": float(gt.test_statistic), "p_value": float(gt.pvalue)}
            except Exception as exc:  # noqa: BLE001
                granger[f"{cause}->{target}"] = {"f_stat": None, "p_value": None, "error": str(exc)[:100]}

    irf = res.irf(horizon)
    orth = irf.orth_irfs  # (horizon+1, neqs, neqs): [h, response, impulse]
    fevd = res.fevd(horizon)
    irf_table = {}
    fevd_table = {}
    for i, resp in enumerate(variables):
        for j, imp in enumerate(variables):
            irf_table[f"{imp}=>{resp}"] = [float(x) for x in orth[:, i, j]]
        fevd_table[resp] = {imp: float(fevd.decomp[i, -1, j]) for j, imp in enumerate(variables)}

    if fig_path is not None:
        fig_path = Path(fig_path)
        fig_path.parent.mkdir(parents=True, exist_ok=True)
        with _PLOT_LOCK:
            _style()
            neq = len(variables)
            fig, axes = plt.subplots(neq, neq, figsize=(max(6.8, 3.2 * neq), max(4.2, 2.5 * neq)), squeeze=False)
            steps = np.arange(horizon + 1)
            for i in range(neq):
                for j in range(neq):
                    ax = axes[i, j]
                    vals = orth[:, i, j]
                    ax.plot(steps, vals, color="#1f4e79", linewidth=1.6)
                    ax.axhline(0, color="#c8553d", linewidth=0.8, linestyle="--")
                    ax.set_title(f"{variables[j]} → {variables[i]}", fontsize=9)
                    ax.grid(alpha=0.2, linestyle=":")
            fig.suptitle(title, fontsize=11)
            fig.tight_layout()
            fig.savefig(fig_path)
            plt.close(fig)

    return {
        "model": "var_cholesky_svar",
        "variables": list(variables),
        "n_obs": int(len(mat)),
        "selected_lag_aic": chosen_lag,
        "aic": float(res.aic),
        "bic": float(res.bic),
        "adf_checks": adf_report,
        "granger_causality": granger,
        "irf_orth": irf_table,
        "fevd_final_step": fevd_table,
        "stable": bool(res.is_stable()),
    }


def run_var_for_case(case: Case, *, maxlags: int = 5, horizon: int = 10) -> dict:
    cfg, sample = _load_sample_strict(case)
    cols = ["market_return", "stock_return"]
    if "industry_return" in sample.columns and sample["industry_return"].notna().sum() >= 60:
        cols.insert(1, "industry_return")
    elif "peer_return" in sample.columns and sample["peer_return"].notna().sum() >= 60:
        cols.insert(1, "peer_return")
    fig_path = case.figures_dir / "var_irf.png"
    res = run_var_analysis(
        sample, cols, maxlags=maxlags, horizon=horizon,
        fig_path=fig_path, title=f"{cfg.get('stock_name', '个股')}多变量 VAR/SVAR 脉冲响应",
    )
    res["task"] = "var"
    res["case_id"] = cfg["case_id"]
    res["event_date"] = str(cfg["event_date"])
    res["figures"] = ["figures/var_irf.png"]
    g_lines = [
        f"| `{k}` | {v['f_stat']:.3f} | {v['p_value']:.4f} |"
        for k, v in res["granger_causality"].items() if v.get("f_stat") is not None
    ]
    md = "\n".join([
        f"# 动态 VAR / Cholesky SVAR 冲击分析 — {cfg.get('stock_name', '个股')}",
        "",
        f"- 变量排序（Cholesky）：`{' -> '.join(cols)}`；样本期：{res['n_obs']}；AIC 选择滞后阶数：**{res['selected_lag_aic']}**；系统稳定性：{'稳定' if res['stable'] else '存在单位根/不稳定'}",
        "",
        "## Granger 因果检验",
        "",
        "| 方向 | F 统计量 | p 值 |",
        "| --- | ---: | ---: |",
        *g_lines,
        "",
        "注：Cholesky 脉冲响应依赖变量排序假设，Granger 检验仅代表时间预测领先性，不等于结构因果效应。",
        "",
        "![VAR/SVAR脉冲响应](figures/var_irf.png)",
        "",
    ])
    paths = _save_extended(case, "var", res, md)
    res["artifacts"] = paths
    return res
