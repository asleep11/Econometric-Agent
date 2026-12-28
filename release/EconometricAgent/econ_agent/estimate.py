"""Estimate stage: OLS on the fit window, event-day decomposition, run ledger."""
from __future__ import annotations

import hashlib
import json
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import pandas as pd
import statsmodels.api as sm
from scipy import stats

from . import schemas
from .case import Case
from .validate import data_status, run_validate


class PipelinePaused(RuntimeError):
    """Raised when validation status is `pause`: attribution must not be computed."""


class InsufficientWindow(ValueError):
    """Raised when there are fewer valid fit rows than the requested window."""


MODEL_VERSION = "ols_v1.1"


def _utc_now() -> str:
    return datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")


def ensure_estimable(case: Case) -> dict:
    """Validate if needed (or stale); raise PipelinePaused when the data gate is closed."""
    cfg = case.load_config()
    st = data_status(case)
    needs_revalidate = st is None
    if not needs_revalidate:
        if str(st.get("event_date")) != str(cfg.get("event_date")):
            needs_revalidate = True
        elif case.integration_summary_path.exists():
            summary = case.read_json(case.integration_summary_path)
            if str(summary.get("event_date")) != str(cfg.get("event_date")):
                needs_revalidate = True
            elif str(st.get("composite_snapshot_id")) != str(summary.get("composite_snapshot_id")):
                needs_revalidate = True
            elif str(summary.get("price_basis", cfg.get("price_basis"))) != str(cfg.get("price_basis")):
                needs_revalidate = True
    if needs_revalidate:
        st = run_validate(case)
    if st["status"] == schemas.STATUS_PAUSE:
        raise PipelinePaused("; ".join(st.get("reasons", [])) or "data status is pause")
    return st


def select_fit(sample: pd.DataFrame, window: int) -> pd.DataFrame:
    fit = sample[sample["sample_role"] == "fit"].sort_values("end_date")
    if len(fit) < window:
        raise InsufficientWindow(f"insufficient_fit_rows: need {window}, have {len(fit)}")
    return fit.tail(window).reset_index(drop=True)


def fit_ols(sample: pd.DataFrame, *, window: int, benchmark: str = "market",
            se_type: str = "hac", hac_maxlags: int | None = None,
            alpha_level: float = 0.05, include_intercept: bool = True) -> dict:
    xcol = schemas.BENCHMARK_COLUMNS[benchmark]
    if xcol not in sample.columns:
        raise InsufficientWindow(f"benchmark_unavailable: column {xcol} not in sample")
    fit_all = sample[sample["sample_role"] == "fit"].sort_values("end_date")
    valid = fit_all.dropna(subset=["stock_return", xcol]).reset_index(drop=True)
    if len(valid) < window:
        raise InsufficientWindow(
            f"insufficient_fit_rows: need {window}, have {len(valid)} valid fit rows after dropping missing {xcol}")
    fit = valid.tail(window).reset_index(drop=True)
    dropped_missing = int(len(fit_all) - len(valid))
    y = fit["stock_return"].to_numpy(dtype=float)
    x = fit[xcol].to_numpy(dtype=float)
    X = np.column_stack([np.ones(len(x)), x]) if include_intercept else x.reshape(-1, 1)
    n = int(len(x))
    se_lag: float = float("nan")
    if se_type == "hac":
        maxlags = int(hac_maxlags) if hac_maxlags is not None else int(np.floor(4.0 * (n / 100.0) ** (2.0 / 9.0)))
        se_lag = float(max(1, maxlags))
        res = sm.OLS(y, X).fit(cov_type="HAC", cov_kwds={"maxlags": int(se_lag)})
    elif se_type == "hc3":
        res = sm.OLS(y, X).fit(cov_type="HC3")
    elif se_type in ("classical", "ols", "nonrobust"):
        res = sm.OLS(y, X).fit()
    else:
        raise ValueError(f"unknown se_type: {se_type!r}")
    ci = res.conf_int(alpha=alpha_level)
    if include_intercept:
        alpha, beta = float(res.params[0]), float(res.params[1])
        alpha_se, beta_se = float(res.bse[0]), float(res.bse[1])
        a_lo, a_hi, b_lo, b_hi = float(ci[0, 0]), float(ci[0, 1]), float(ci[1, 0]), float(ci[1, 1])
    else:
        alpha, alpha_se, a_lo, a_hi = float("nan"), float("nan"), float("nan"), float("nan")
        beta, beta_se = float(res.params[0]), float(res.bse[0])
        b_lo, b_hi = float(ci[0, 0]), float(ci[0, 1])
    return {
        "n": n,
        "alpha": alpha, "beta": beta,
        "alpha_se": alpha_se, "beta_se": beta_se,
        "alpha_ci_low": a_lo, "alpha_ci_high": a_hi,
        "beta_ci_low": b_lo, "beta_ci_high": b_hi,
        "r2": float(res.rsquared), "sigma": float(np.sqrt(res.ssr / res.df_resid)),
        "residuals": np.asarray(res.resid, dtype=float),
        "cov_params": np.asarray(res.cov_params(), dtype=float),
        "include_intercept": bool(include_intercept),
        "se_lag": se_lag,
        "dropped_missing": dropped_missing,
        "x": x, "y": y,
        "sample_start": str(fit["end_date"].iloc[0]), "sample_end": str(fit["end_date"].iloc[-1]),
        "fit_end_dates": [str(d) for d in fit["end_date"]],
    }


def decompose(fit: dict, sample: pd.DataFrame, benchmark: str, alpha_level: float) -> dict:
    xcol = schemas.BENCHMARK_COLUMNS[benchmark]
    ev = sample[sample["sample_role"] == "event"]
    if ev.empty:
        raise InsufficientWindow("missing_event_row")
    ev = ev.sort_values("end_date").iloc[-1]
    x_t, y_t = float(ev[xcol]), float(ev["stock_return"])
    if not (np.isfinite(x_t) and np.isfinite(y_t)):
        raise InsufficientWindow(f"event benchmark value missing: {xcol}")
    alpha, beta, sigma, n = fit["alpha"], fit["beta"], fit["sigma"], fit["n"]
    pred = (alpha if fit["include_intercept"] else 0.0) + beta * x_t
    unexplained = y_t - pred
    # Prediction variance: residual variance (sigma^2) + parameter uncertainty
    # v' Cov(b) v, where Cov(b) follows the chosen se_type (HAC / HC3 / classical).
    v = np.array([1.0, x_t]) if fit["include_intercept"] else np.array([x_t])
    var_yhat = float(v @ fit["cov_params"] @ v)
    pred_se = float(np.sqrt(max(sigma ** 2 + var_yhat, 0.0)))
    t_stat = float(unexplained / pred_se) if pred_se and np.isfinite(pred_se) and pred_se > 0 else float("nan")
    df_resid_t = n - (2 if fit["include_intercept"] else 1)
    p_value = float(2.0 * stats.t.sf(abs(t_stat), df=df_resid_t)) if np.isfinite(t_stat) else float("nan")
    residuals = fit["residuals"]
    percentile = float(np.mean(residuals <= unexplained)) if len(residuals) else float("nan")
    return {
        "event_date": str(ev["end_date"]),
        "actual_return": y_t,
        "benchmark_return": x_t,
        "benchmark_contribution": float(beta * x_t),
        "intercept_contribution": float(alpha) if fit["include_intercept"] else 0.0,
        "unexplained_return": float(unexplained),
        "pred_se": pred_se,
        "t_stat": t_stat,
        "p_value": p_value,
        "residual_percentile": percentile,
    }


def make_run_id(payload: dict) -> str:
    blob = json.dumps(payload, sort_keys=True, ensure_ascii=False, default=str)
    return "run_" + hashlib.sha256(blob.encode("utf-8")).hexdigest()[:10]


def _current_batch_id(case: Case, cfg: dict, composite: str) -> str:
    if not case.ledger_path.exists():
        return ""
    ledger = schemas.read_ledger(case.ledger_path)
    if ledger.empty:
        return ""
    mask = (
        ledger["adopted"]
        & (ledger["status"] == "ok")
        & (ledger["case_id"] == str(cfg.get("case_id", "")))
        & (ledger["event_date"] == str(cfg.get("event_date", "")))
        & (ledger["snapshot_id"] == str(composite))
    )
    if "price_basis" in ledger.columns:
        pb = ledger["price_basis"].astype(str)
        target_pb = str(cfg.get("price_basis", "price_return"))
        mask = mask & ((pb == target_pb) | (pb == ""))
    sub = ledger[mask]
    if sub.empty:
        return ""
    last = sub.iloc[-1]
    bid = str(last.get("batch_id", "")).strip()
    return bid if bid else str(last["run_id"])


def run_estimate(case: Case, *, window: int | None = None, benchmark: str = "market",
                 se_type: str | None = None, adopted: bool = True, rationale: str = "",
                 notes: str = "", include_intercept: bool = True,
                 batch_id: str | None = None, _status_checked: bool = False) -> dict:
    if not _status_checked:
        ensure_estimable(case)
    cfg = case.load_config()
    composite = ""
    if case.integration_summary_path.exists():
        composite = case.read_json(case.integration_summary_path).get("composite_snapshot_id", "")
    window = int(window if window is not None else cfg["main_window"])
    se_type = str(se_type or cfg["se_type"])
    alpha_level = float(cfg.get("alpha_level", 0.05))
    price_basis = str(cfg.get("price_basis", "price_return"))
    sample = pd.read_parquet(case.sample_path)

    fit = fit_ols(sample, window=window, benchmark=benchmark, se_type=se_type,
                  hac_maxlags=cfg.get("hac_maxlags"), alpha_level=alpha_level,
                  include_intercept=include_intercept)
    dec = decompose(fit, sample, benchmark, alpha_level)
    xcol = schemas.BENCHMARK_COLUMNS[benchmark]

    effective_lag = None if not np.isfinite(fit["se_lag"]) else float(fit["se_lag"])
    run_id = make_run_id({
        "case_id": cfg["case_id"], "snapshot_id": composite, "benchmark": benchmark,
        "model": "ols", "model_version": MODEL_VERSION, "price_basis": price_basis,
        "window": window, "se_type": se_type, "se_lag": effective_lag,
        "include_intercept": bool(include_intercept),
        "sample_start": fit["sample_start"], "sample_end": fit["sample_end"],
        "n": fit["n"], "alpha_level": alpha_level,
    })
    if adopted:
        effective_batch_id = batch_id or run_id
    else:
        effective_batch_id = batch_id or _current_batch_id(case, cfg, composite) or run_id

    intercept_part = "alpha + " if include_intercept else ""
    intercept_desc = "with intercept" if include_intercept else "without intercept (zero-intercept sensitivity)"
    if not notes and fit.get("dropped_missing", 0) > 0:
        notes = (f"缺失 {xcol} 的拟合区间不进入模型（共 {fit['dropped_missing']} 个），"
                 f"取最近 {fit['n']} 个有效区间，样本起点相应提前")
    row = {c: "" for c in schemas.LEDGER_COLUMNS}
    row.update({
        "run_id": run_id, "created_at": _utc_now(), "case_id": cfg["case_id"],
        "model": "ols", "model_version": MODEL_VERSION, "batch_id": effective_batch_id,
        "price_basis": price_basis, "include_intercept": bool(include_intercept),
        "benchmark": benchmark, "window": window,
        "sample_start": fit["sample_start"], "sample_end": fit["sample_end"], "n": fit["n"],
        "snapshot_id": composite, "se_type": se_type, "se_lag": fit["se_lag"],
        "formula": f"stock_return = {intercept_part}beta * {xcol} + eps; OLS {intercept_desc}; "
                   f"last {fit['n']} valid fit intervals ending {fit['sample_end']}",
        "alpha": fit["alpha"], "intercept": fit["alpha"],
        "intercept_se": fit["alpha_se"], "intercept_ci_low": fit["alpha_ci_low"],
        "intercept_ci_high": fit["alpha_ci_high"],
        "beta": fit["beta"], "beta_se": fit["beta_se"],
        "beta_ci_low": fit["beta_ci_low"], "beta_ci_high": fit["beta_ci_high"],
        "r2": fit["r2"], "sigma": fit["sigma"],
        "event_date": dec["event_date"], "actual_return": dec["actual_return"],
        "benchmark_return": dec["benchmark_return"],
        "benchmark_contribution": dec["benchmark_contribution"],
        "intercept_contribution": dec["intercept_contribution"],
        "unexplained_return": dec["unexplained_return"], "pred_se": dec["pred_se"],
        "t_stat": dec["t_stat"], "p_value": dec["p_value"],
        "residual_percentile": dec["residual_percentile"],
        "status": "ok", "adopted": bool(adopted),
        "rationale": rationale or ("主设定" if adopted else "敏感性检验"),
        "notes": notes,
    })
    case.runs_dir.mkdir(parents=True, exist_ok=True)
    detail = {
        "row": row,
        "fit_end_dates": fit["fit_end_dates"],
        "residuals": [float(v) for v in fit["residuals"]],
        "fit_x": [float(v) for v in fit["x"]],
        "fit_y": [float(v) for v in fit["y"]],
        "alpha_level": alpha_level,
        "unit": "decimal (report as %)",
        "config": {k: cfg.get(k) for k in ("event_date", "main_window", "price_basis", "se_type", "alpha_level")},
    }
    case.write_json(case.runs_dir / f"{run_id}.json", detail)
    schemas.upsert_ledger(case.ledger_path, row)
    if adopted:
        case.mark_stage("estimate", next_command=f'econ-agent robustness --case "{case.root}"')
    return row


def record_skipped(case: Case, *, window: int, benchmark: str, se_type: str,
                   rationale: str, reason: str, include_intercept: bool = True,
                   batch_id: str | None = None) -> dict:
    """Log a spec that could not be estimated (e.g. 250-day window with 120 fit rows)."""
    cfg = case.load_config()
    composite = ""
    if case.integration_summary_path.exists():
        composite = case.read_json(case.integration_summary_path).get("composite_snapshot_id", "")
    price_basis = str(cfg.get("price_basis", "price_return"))
    hac_maxlags = cfg.get("hac_maxlags")
    run_id = make_run_id({"case_id": cfg["case_id"], "snapshot_id": composite, "benchmark": benchmark,
                          "model": "ols", "model_version": MODEL_VERSION, "price_basis": price_basis,
                          "window": int(window), "se_type": se_type, "hac_maxlags": hac_maxlags,
                          "include_intercept": bool(include_intercept), "status": "skipped",
                          "reason": reason})
    effective_batch_id = batch_id or _current_batch_id(case, cfg, composite) or run_id
    row = {c: "" for c in schemas.LEDGER_COLUMNS}
    row.update({
        "run_id": run_id, "created_at": _utc_now(), "case_id": cfg["case_id"],
        "model": "ols", "model_version": MODEL_VERSION, "batch_id": effective_batch_id,
        "price_basis": price_basis, "include_intercept": bool(include_intercept),
        "benchmark": benchmark, "window": int(window),
        "snapshot_id": composite, "se_type": se_type, "event_date": str(cfg.get("event_date", "")),
        "status": "skipped", "adopted": False, "rationale": rationale, "notes": reason,
    })
    schemas.upsert_ledger(case.ledger_path, row)
    return row


def fit_two_factor_ols(sample: pd.DataFrame, *, window: int,
                       factor2: str = "industry", se_type: str = "hac",
                       hac_maxlags: int | None = None, alpha_level: float = 0.05) -> dict:
    """Fit stock_return = alpha + beta_m * market_return + beta_2 * factor2 + eps."""
    f2_col = schemas.BENCHMARK_COLUMNS[factor2]
    if f2_col not in sample.columns:
        raise InsufficientWindow(f"factor_unavailable: column {f2_col} not in sample")
    fit_all = sample[sample["sample_role"] == "fit"].sort_values("end_date")
    valid = fit_all.dropna(subset=["stock_return", "market_return", f2_col]).reset_index(drop=True)
    if len(valid) < window:
        raise InsufficientWindow(
            f"insufficient_fit_rows: need {window}, have {len(valid)} valid rows for market+{factor2}"
        )
    fit = valid.tail(window).reset_index(drop=True)
    dropped_missing = int(len(fit_all) - len(valid))
    y = fit["stock_return"].to_numpy(dtype=float)
    x1 = fit["market_return"].to_numpy(dtype=float)
    x2 = fit[f2_col].to_numpy(dtype=float)
    X = np.column_stack([np.ones(len(y)), x1, x2])
    n = int(len(y))
    se_lag: float = float("nan")
    if se_type == "hac":
        maxlags = int(hac_maxlags) if hac_maxlags is not None else int(np.floor(4.0 * (n / 100.0) ** (2.0 / 9.0)))
        se_lag = float(max(1, maxlags))
        res = sm.OLS(y, X).fit(cov_type="HAC", cov_kwds={"maxlags": int(se_lag)})
    elif se_type == "hc3":
        res = sm.OLS(y, X).fit(cov_type="HC3")
    elif se_type in ("classical", "ols", "nonrobust"):
        res = sm.OLS(y, X).fit()
    else:
        raise ValueError(f"unknown se_type: {se_type!r}")
    # Multicollinearity VIF between market and factor2
    aux = sm.OLS(x2, np.column_stack([np.ones(n), x1])).fit()
    r2_aux = float(aux.rsquared)
    vif = float("inf") if r2_aux >= 1.0 - 1e-12 else float(1.0 / (1.0 - r2_aux))
    ci = res.conf_int(alpha=alpha_level)

    ev = sample[sample["sample_role"] == "event"]
    if ev.empty:
        raise InsufficientWindow("missing_event_row")
    ev = ev.sort_values("end_date").iloc[-1]
    x1_t, x2_t, y_t = float(ev["market_return"]), float(ev[f2_col]), float(ev["stock_return"])
    if not (np.isfinite(x1_t) and np.isfinite(x2_t) and np.isfinite(y_t)):
        raise InsufficientWindow(f"event value missing for market+{factor2}")

    alpha, b1, b2 = float(res.params[0]), float(res.params[1]), float(res.params[2])
    m_contrib = float(b1 * x1_t)
    f2_contrib = float(b2 * x2_t)
    pred = alpha + m_contrib + f2_contrib
    unexplained = float(y_t - pred)
    v = np.array([1.0, x1_t, x2_t])
    var_yhat = float(v @ np.asarray(res.cov_params(), dtype=float) @ v)
    sigma = float(np.sqrt(res.ssr / res.df_resid))
    pred_se = float(np.sqrt(max(sigma ** 2 + var_yhat, 0.0)))
    t_stat = float(unexplained / pred_se) if pred_se > 0 and np.isfinite(pred_se) else float("nan")
    p_value = float(2.0 * stats.t.sf(abs(t_stat), df=n - 3)) if np.isfinite(t_stat) else float("nan")
    residuals = np.asarray(res.resid, dtype=float)
    percentile = float(np.mean(residuals <= unexplained)) if len(residuals) else float("nan")
    return {
        "n": n, "factor2": factor2, "f2_col": f2_col,
        "dropped_missing": dropped_missing,
        "sample_start": str(fit["end_date"].iloc[0]), "sample_end": str(fit["end_date"].iloc[-1]),
        "fit_end_dates": [str(d) for d in fit["end_date"]],
        "se_type": se_type, "se_lag": se_lag,
        "alpha": alpha, "alpha_se": float(res.bse[0]),
        "alpha_ci_low": float(ci[0, 0]), "alpha_ci_high": float(ci[0, 1]),
        "beta_market": b1, "beta_market_se": float(res.bse[1]),
        "beta_market_ci_low": float(ci[1, 0]), "beta_market_ci_high": float(ci[1, 1]),
        "beta_factor2": b2, "beta_factor2_se": float(res.bse[2]),
        "beta_factor2_ci_low": float(ci[2, 0]), "beta_factor2_ci_high": float(ci[2, 1]),
        "r2": float(res.rsquared), "adj_r2": float(res.rsquared_adj),
        "sigma": sigma, "vif": vif, "r2_aux": r2_aux,
        "event_date": str(ev["end_date"]), "actual_return": y_t,
        "market_return": x1_t, "factor2_return": x2_t,
        "market_contribution": m_contrib, "factor2_contribution": f2_contrib,
        "benchmark_contribution": float(m_contrib + f2_contrib),
        "intercept_contribution": alpha, "unexplained_return": unexplained,
        "pred_se": pred_se, "t_stat": t_stat, "p_value": p_value,
        "residual_percentile": percentile, "residuals": residuals,
    }


def run_two_factor_spec(case: Case, *, window: int | None = None, factor2: str = "industry",
                        se_type: str | None = None, batch_id: str | None = None,
                        rationale: str | None = None, _status_checked: bool = False) -> dict:
    """Estimate market + industry (or peer) dual-factor OLS and log to ledger & runs/."""
    if not _status_checked:
        ensure_estimable(case)
    cfg = case.load_config()
    composite = ""
    if case.integration_summary_path.exists():
        composite = case.read_json(case.integration_summary_path).get("composite_snapshot_id", "")
    window = int(window if window is not None else cfg["main_window"])
    se_type = str(se_type or cfg["se_type"])
    alpha_level = float(cfg.get("alpha_level", 0.05))
    price_basis = str(cfg.get("price_basis", "price_return"))
    sample = pd.read_parquet(case.sample_path)
    fit = fit_two_factor_ols(sample, window=window, factor2=factor2, se_type=se_type,
                             hac_maxlags=cfg.get("hac_maxlags"), alpha_level=alpha_level)
    effective_lag = None if not np.isfinite(fit["se_lag"]) else float(fit["se_lag"])
    bench_tag = f"market+{factor2}"
    run_id = make_run_id({
        "case_id": cfg["case_id"], "snapshot_id": composite, "benchmark": bench_tag,
        "model": "ols_two_factor", "model_version": MODEL_VERSION, "price_basis": price_basis,
        "window": window, "se_type": se_type, "se_lag": effective_lag,
        "sample_start": fit["sample_start"], "sample_end": fit["sample_end"],
        "n": fit["n"], "alpha_level": alpha_level,
    })
    effective_batch_id = batch_id or _current_batch_id(case, cfg, composite) or run_id
    vif_warn = f"；VIF={fit['vif']:.2f}（偏高，存在共线性）" if fit["vif"] >= 5.0 else f"；VIF={fit['vif']:.2f}"
    notes = (
        f"双因子分解：市场β={fit['beta_market']:.3f}（贡献 {fit['market_contribution']*100:+.2f}pp），"
        f"{factor2}β={fit['beta_factor2']:.3f}（贡献 {fit['factor2_contribution']*100:+.2f}pp）"
        f"{vif_warn}"
    )
    if fit["dropped_missing"] > 0:
        notes += f"；剔除 {fit['dropped_missing']} 个缺失 {fit['f2_col']} 的区间"
    row = {c: "" for c in schemas.LEDGER_COLUMNS}
    row.update({
        "run_id": run_id, "created_at": _utc_now(), "case_id": cfg["case_id"],
        "model": "ols_two_factor", "model_version": MODEL_VERSION, "batch_id": effective_batch_id,
        "price_basis": price_basis, "include_intercept": True,
        "benchmark": bench_tag, "window": window,
        "sample_start": fit["sample_start"], "sample_end": fit["sample_end"], "n": fit["n"],
        "snapshot_id": composite, "se_type": se_type, "se_lag": fit["se_lag"],
        "formula": f"stock_return = alpha + beta_m * market_return + beta_2 * {fit['f2_col']} + eps; "
                   f"two-factor OLS; last {fit['n']} valid fit intervals ending {fit['sample_end']}",
        "alpha": fit["alpha"], "intercept": fit["alpha"],
        "intercept_se": fit["alpha_se"], "intercept_ci_low": fit["alpha_ci_low"],
        "intercept_ci_high": fit["alpha_ci_high"],
        "beta": fit["beta_market"], "beta_se": fit["beta_market_se"],
        "beta_ci_low": fit["beta_market_ci_low"], "beta_ci_high": fit["beta_market_ci_high"],
        "r2": fit["r2"], "sigma": fit["sigma"],
        "event_date": fit["event_date"], "actual_return": fit["actual_return"],
        "benchmark_return": fit["market_return"],
        "benchmark_contribution": fit["benchmark_contribution"],
        "intercept_contribution": fit["intercept_contribution"],
        "unexplained_return": fit["unexplained_return"], "pred_se": fit["pred_se"],
        "t_stat": fit["t_stat"], "p_value": fit["p_value"],
        "residual_percentile": fit["residual_percentile"],
        "status": "ok", "adopted": False,
        "rationale": rationale or f"敏感性：市场+{factor2}双因子",
        "notes": notes,
    })
    case.runs_dir.mkdir(parents=True, exist_ok=True)
    detail = {
        "row": row,
        "two_factor": {k: v for k, v in fit.items() if k != "residuals"},
        "fit_end_dates": fit["fit_end_dates"],
        "residuals": [float(v) for v in fit["residuals"]],
        "alpha_level": alpha_level,
        "unit": "decimal (report as %)",
        "config": {k: cfg.get(k) for k in ("event_date", "main_window", "price_basis", "se_type", "alpha_level")},
    }
    case.write_json(case.runs_dir / f"{run_id}.json", detail)
    schemas.upsert_ledger(case.ledger_path, row)
    return row
