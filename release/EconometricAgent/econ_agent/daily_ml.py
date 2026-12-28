"""Deterministic multi-model econometrics, time-series, clustering & ML engine for Daily Mode.

Implements:
- Trend analysis: OLS linear trend with HAC (Newey-West) standard errors & ADF stationarity check
- Periodicity & seasonality: FFT spectral dominant period, ACF peak test, and seasonal-trend decomposition
- Unsupervised clustering: deterministic K-Means++ (K=3) market/series regime clustering
- Supervised & time-series forecasting with walk-forward out-of-sample evaluation:
  1. OLS (trend + lags + seasonal harmonics)
  2. ARMA / ARIMA (AIC order selection via statsmodels)
  3. CART Decision Tree Regressor (deterministic recursive variance-reduction tree)
  4. Random Forest Regressor (bagged feature-subspace ensemble of CART trees)
  5. RBF Support Vector Regression (epsilon-SVR dual via scipy L-BFGS-B)
"""
from __future__ import annotations

import math
import warnings
from dataclasses import dataclass
from typing import Any

import numpy as np
import pandas as pd
import statsmodels.api as sm
from scipy.optimize import minimize
from statsmodels.tsa.arima.model import ARIMA
from statsmodels.tsa.stattools import acf, adfuller


def _r(val: Any, nd: int = 4) -> float | None:
    if val is None:
        return None
    try:
        f = float(val)
    except (TypeError, ValueError):
        return None
    return None if (math.isnan(f) or math.isinf(f)) else round(f, nd)


# ---------------------------------------------------------------------------
# 1. Lightweight Deterministic ML Models (Zero extra C-extension dependencies)
# ---------------------------------------------------------------------------

@dataclass
class _TreeNode:
    feature: int = -1
    threshold: float = 0.0
    left: "_TreeNode | None" = None
    right: "_TreeNode | None" = None
    value: float = 0.0


class SimpleDecisionTreeRegressor:
    """Deterministic CART regression tree using variance reduction."""

    def __init__(self, max_depth: int = 4, min_samples_leaf: int = 3, max_features: int | None = None,
                 seed: int = 42):
        self.max_depth = max_depth
        self.min_samples_leaf = min_samples_leaf
        self.max_features = max_features
        self.rng = np.random.default_rng(seed)
        self.root: _TreeNode | None = None

    def fit(self, X: np.ndarray, y: np.ndarray) -> "SimpleDecisionTreeRegressor":
        X = np.asarray(X, dtype=float)
        y = np.asarray(y, dtype=float)
        self.root = self._grow(X, y, depth=0)
        return self

    def _grow(self, X: np.ndarray, y: np.ndarray, depth: int) -> _TreeNode:
        n, p = X.shape
        mean_val = float(np.mean(y)) if n else 0.0
        if depth >= self.max_depth or n < 2 * self.min_samples_leaf or np.ptp(y) < 1e-12:
            return _TreeNode(value=mean_val)

        feat_idx = np.arange(p)
        if self.max_features and self.max_features < p:
            feat_idx = self.rng.choice(p, size=self.max_features, replace=False)

        best_gain = 0.0
        best_feat = -1
        best_thr = 0.0
        base_sse = float(np.var(y) * n)

        for f in feat_idx:
            col = X[:, f]
            uniq = np.unique(col)
            if len(uniq) <= 1:
                continue
            if len(uniq) > 24:
                cands = np.quantile(col, np.linspace(0.1, 0.9, 17))
            else:
                cands = 0.5 * (uniq[:-1] + uniq[1:])
            for thr in np.unique(cands):
                left_mask = col <= thr
                n_left = int(left_mask.sum())
                n_right = n - n_left
                if n_left < self.min_samples_leaf or n_right < self.min_samples_leaf:
                    continue
                y_l, y_r = y[left_mask], y[~left_mask]
                sse = float(np.var(y_l) * n_left + np.var(y_r) * n_right)
                gain = base_sse - sse
                if gain > best_gain + 1e-12:
                    best_gain = gain
                    best_feat = int(f)
                    best_thr = float(thr)

        if best_feat < 0:
            return _TreeNode(value=mean_val)

        mask = X[:, best_feat] <= best_thr
        return _TreeNode(
            feature=best_feat,
            threshold=best_thr,
            left=self._grow(X[mask], y[mask], depth + 1),
            right=self._grow(X[~mask], y[~mask], depth + 1),
            value=mean_val,
        )

    def _pred_one(self, x: np.ndarray, node: _TreeNode) -> float:
        while node.feature >= 0 and node.left is not None and node.right is not None:
            node = node.left if x[node.feature] <= node.threshold else node.right
        return node.value

    def predict(self, X: np.ndarray) -> np.ndarray:
        X = np.asarray(X, dtype=float)
        if X.ndim == 1:
            X = X.reshape(1, -1)
        assert self.root is not None
        return np.array([self._pred_one(row, self.root) for row in X], dtype=float)


class SimpleRandomForestRegressor:
    """Bagged ensemble of CART decision trees with feature subsampling."""

    def __init__(self, n_estimators: int = 35, max_depth: int = 5, min_samples_leaf: int = 2, seed: int = 42):
        self.n_estimators = n_estimators
        self.max_depth = max_depth
        self.min_samples_leaf = min_samples_leaf
        self.seed = seed
        self.trees: list[SimpleDecisionTreeRegressor] = []

    def fit(self, X: np.ndarray, y: np.ndarray) -> "SimpleRandomForestRegressor":
        X = np.asarray(X, dtype=float)
        y = np.asarray(y, dtype=float)
        n, p = X.shape
        max_f = max(1, int(round(math.sqrt(p)))) if p > 2 else p
        rng = np.random.default_rng(self.seed)
        self.trees = []
        for i in range(self.n_estimators):
            idx = rng.integers(0, n, size=n)
            tree = SimpleDecisionTreeRegressor(
                max_depth=self.max_depth,
                min_samples_leaf=self.min_samples_leaf,
                max_features=max_f,
                seed=self.seed + i + 1,
            )
            tree.fit(X[idx], y[idx])
            self.trees.append(tree)
        return self

    def predict_with_std(self, X: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        X = np.asarray(X, dtype=float)
        if X.ndim == 1:
            X = X.reshape(1, -1)
        preds = np.vstack([t.predict(X) for t in self.trees])
        return preds.mean(axis=0), preds.std(axis=0, ddof=1) if len(self.trees) > 1 else np.zeros(len(X))

    def predict(self, X: np.ndarray) -> np.ndarray:
        return self.predict_with_std(X)[0]


class SimpleRBFSVR:
    """RBF-Kernel epsilon-Support Vector Regressor solved via L-BFGS-B dual optimization."""

    def __init__(self, C: float = 2.0, epsilon: float = 0.08, gamma: float | None = None):
        self.C = C
        self.epsilon = epsilon
        self.gamma = gamma
        self.x_mean_: np.ndarray | None = None
        self.x_std_: np.ndarray | None = None
        self.y_mean_: float = 0.0
        self.y_std_: float = 1.0
        self.X_train_: np.ndarray | None = None
        self.coef_: np.ndarray | None = None
        self.b_: float = 0.0
        self._gamma: float = 0.5

    def _rbf(self, A: np.ndarray, B: np.ndarray) -> np.ndarray:
        sq = np.sum(A ** 2, axis=1, keepdims=True) + np.sum(B ** 2, axis=1) - 2.0 * (A @ B.T)
        return np.exp(-self._gamma * np.maximum(sq, 0.0))

    def fit(self, X: np.ndarray, y: np.ndarray) -> "SimpleRBFSVR":
        X = np.asarray(X, dtype=float)
        y = np.asarray(y, dtype=float)
        if len(X) > 220:
            X = X[-220:]
            y = y[-220:]
        n, p = X.shape
        self.x_mean_ = X.mean(axis=0)
        self.x_std_ = np.where(X.std(axis=0) > 1e-9, X.std(axis=0), 1.0)
        Xs = (X - self.x_mean_) / self.x_std_

        self.y_mean_ = float(y.mean())
        self.y_std_ = float(y.std()) if y.std() > 1e-9 else 1.0
        ys = (y - self.y_mean_) / self.y_std_

        self._gamma = float(self.gamma) if self.gamma is not None else 1.0 / max(p, 1)
        K = self._rbf(Xs, Xs) + 1e-6 * np.eye(n)

        # Dual variables u = [alpha, alpha*] in [0, C]^(2n), beta = alpha - alpha*
        def obj(u: np.ndarray) -> tuple[float, np.ndarray]:
            a, a_star = u[:n], u[n:]
            beta = a - a_star
            Kb = K @ beta
            val = 0.5 * float(beta @ Kb) + self.epsilon * float(np.sum(a + a_star)) - float(ys @ beta)
            grad_a = Kb + self.epsilon - ys
            grad_as = -Kb + self.epsilon + ys
            return val, np.concatenate([grad_a, grad_as])

        u0 = np.zeros(2 * n, dtype=float)
        bounds = [(0.0, self.C)] * (2 * n)
        res = minimize(obj, u0, jac=True, method="L-BFGS-B", bounds=bounds, options={"maxiter": 180})
        a, a_star = res.x[:n], res.x[n:]
        beta = a - a_star
        f_no_b = K @ beta
        # KKT bias estimate from free support vectors (or median residual fallback)
        free_pos = (a > 1e-4) & (a < self.C - 1e-4)
        free_neg = (a_star > 1e-4) & (a_star < self.C - 1e-4)
        b_cands = []
        if np.any(free_pos):
            b_cands.extend((ys[free_pos] - f_no_b[free_pos] - self.epsilon).tolist())
        if np.any(free_neg):
            b_cands.extend((ys[free_neg] - f_no_b[free_neg] + self.epsilon).tolist())
        self.b_ = float(np.median(b_cands)) if b_cands else float(np.median(ys - f_no_b))
        self.X_train_ = Xs
        self.coef_ = beta
        return self

    def predict(self, X: np.ndarray) -> np.ndarray:
        X = np.asarray(X, dtype=float)
        if X.ndim == 1:
            X = X.reshape(1, -1)
        assert self.X_train_ is not None and self.coef_ is not None
        assert self.x_mean_ is not None and self.x_std_ is not None
        Xs = (X - self.x_mean_) / self.x_std_
        ys_hat = self._rbf(Xs, self.X_train_) @ self.coef_ + self.b_
        return ys_hat * self.y_std_ + self.y_mean_


def kmeans_regimes(values: np.ndarray, dates: list[str], *, k: int = 3, is_rate: bool = False) -> dict[str, Any]:
    """Deterministic K-Means++ regime clustering on (short-term change, rolling volatility)."""
    v = np.asarray(values, dtype=float)
    n = len(v)
    if n < 12:
        return {"ok": False, "reason": "样本不足 12 期，未执行聚类"}
    if is_rate or np.any(v <= 0):
        chg = np.diff(v, prepend=v[0])
    else:
        chg = np.r_[0.0, (v[1:] / v[:-1] - 1.0) * 100.0]
    win = min(12, max(3, n // 8))
    s_chg = pd.Series(chg)
    vol = s_chg.rolling(win, min_periods=2).std().bfill().fillna(0.0).to_numpy()
    mom = s_chg.rolling(max(2, win // 2), min_periods=1).mean().fillna(0.0).to_numpy()

    feats = np.column_stack([mom, vol])
    mu = feats.mean(axis=0)
    sd = np.where(feats.std(axis=0) > 1e-9, feats.std(axis=0), 1.0)
    Z = (feats - mu) / sd

    k_eff = min(k, max(2, n // 5))
    rng = np.random.default_rng(2026)
    # Deterministic K-Means++ initialization starting from median point
    med_idx = int(np.argmin(np.sum((Z - np.median(Z, axis=0)) ** 2, axis=1)))
    centers = [Z[med_idx]]
    for _ in range(1, k_eff):
        d2 = np.min([np.sum((Z - c) ** 2, axis=1) for c in centers], axis=0)
        tot = float(d2.sum())
        if tot <= 1e-12:
            centers.append(Z[rng.integers(0, n)])
        else:
            centers.append(Z[int(np.argmax(d2))])
    C = np.vstack(centers)

    labels = np.zeros(n, dtype=int)
    for _ in range(40):
        dists = np.column_stack([np.sum((Z - C[j]) ** 2, axis=1) for j in range(k_eff)])
        new_labels = np.argmin(dists, axis=1)
        if np.array_equal(new_labels, labels) and _ > 0:
            break
        labels = new_labels
        for j in range(k_eff):
            if np.any(labels == j):
                C[j] = Z[labels == j].mean(axis=0)

    # Order clusters from lowest momentum to highest momentum for intuitive naming
    order = np.argsort([mom[labels == j].mean() if np.any(labels == j) else 0.0 for j in range(k_eff)])
    remap = {int(old): idx for idx, old in enumerate(order)}
    ordered_labels = np.array([remap[int(lb)] for lb in labels], dtype=int)

    med_vol = float(np.median(vol))
    clusters = []
    for j in range(k_eff):
        mask = ordered_labels == j
        cnt = int(mask.sum())
        m_avg = float(mom[mask].mean()) if cnt else 0.0
        v_avg = float(vol[mask].mean()) if cnt else 0.0
        hi_v = "高波" if v_avg > med_vol * 1.15 else ("低波" if v_avg < med_vol * 0.85 else "常波")
        if j == 0 and m_avg < -1e-6:
            tag = f"{hi_v}回落/偏弱期"
        elif j == k_eff - 1 and m_avg > 1e-6:
            tag = f"{hi_v}上行/偏强期"
        else:
            tag = f"{hi_v}震荡/盘整期"
        clusters.append({
            "cluster_id": j,
            "name": tag,
            "count": cnt,
            "share_pct": _r(cnt / n * 100, 1),
            "avg_momentum": _r(m_avg, 4),
            "avg_volatility": _r(v_avg, 4),
        })

    cur_id = int(ordered_labels[-1])
    cur_cluster = clusters[cur_id]
    return {
        "ok": True,
        "k": k_eff,
        "current_date": str(dates[-1]),
        "current_cluster_id": cur_id,
        "current_regime": cur_cluster["name"],
        "clusters": clusters,
        "points": {
            "dates": [str(d) for d in dates],
            "momentum": [_r(x, 5) for x in mom],
            "volatility": [_r(x, 5) for x in vol],
            "labels": ordered_labels.tolist(),
        },
    }


# ---------------------------------------------------------------------------
# 2. Trend, Periodicity & Seasonality Diagnostics
# ---------------------------------------------------------------------------

def analyze_trend_and_cycle(values: np.ndarray, dates: list[str], *, frequency: str = "daily") -> dict[str, Any]:
    """Evaluate linear/segmented trend (HAC SE), ADF stationarity, and periodicity/seasonality."""
    y = np.asarray(values, dtype=float)
    n = len(y)
    t = np.arange(n, dtype=float)
    lags = max(1, min(12, int(4 * (n / 100.0) ** (2 / 9))))
    X = sm.add_constant(t)
    ols_fit = sm.OLS(y, X).fit(cov_type="HAC", cov_kwds={"maxlags": lags})
    slope = float(ols_fit.params[1])
    slope_p = float(ols_fit.pvalues[1])
    r2 = float(ols_fit.rsquared)
    trend_line = ols_fit.fittedvalues

    scale_per_year = {"daily": 252.0, "weekly": 52.0, "monthly": 12.0, "quarterly": 4.0, "annual": 1.0}.get(frequency, 12.0)
    annualized_slope = slope * scale_per_year

    if slope_p < 0.05:
        direction = "显著上升趋势" if slope > 0 else "显著下降趋势"
    elif slope_p < 0.15:
        direction = "温和上升倾向（统计弱显著）" if slope > 0 else "温和下降倾向（统计弱显著）"
    else:
        direction = "区间震荡（无显著单边线性趋势）"

    # Recent vs earlier half slope check for structural turning point
    half = n // 2
    recent_slope = float(np.polyfit(np.arange(n - half), y[half:], 1)[0]) if (n - half) >= 4 else slope
    early_slope = float(np.polyfit(np.arange(half), y[:half], 1)[0]) if half >= 4 else slope
    turning_note = ""
    if early_slope * recent_slope < 0 and abs(recent_slope) > 1e-8:
        turning_note = "前后半段趋势发生转向（前期" + ("上行" if early_slope > 0 else "下行") + "，近期转为" + ("上行" if recent_slope > 0 else "下行") + "）"

    # ADF stationarity
    adf_p = None
    stationary = None
    if n >= 16 and np.ptp(y) > 1e-10:
        try:
            with warnings.catch_warnings():
                warnings.simplefilter("ignore")
                adf_res = adfuller(y, autolag="AIC")
                adf_p = float(adf_res[1])
                stationary = bool(adf_p < 0.05)
        except Exception:
            pass

    # Detrended cycle & seasonality decomposition
    natural_period = {"monthly": 12, "quarterly": 4, "daily": 20, "weekly": 13}.get(frequency, 12)
    smooth_win = min(max(3, natural_period), max(3, n // 3))
    smooth_trend = pd.Series(y).rolling(smooth_win, center=True, min_periods=1).mean().to_numpy()
    detrended = y - smooth_trend

    # Seasonal profile if period fits at least twice
    seasonal = np.zeros(n, dtype=float)
    seasonal_strength = 0.0
    if n >= 2 * natural_period and natural_period >= 4:
        phase = np.arange(n) % natural_period
        phase_means = np.array([detrended[phase == j].mean() for j in range(natural_period)])
        phase_means -= phase_means.mean()
        seasonal = phase_means[phase]
        resid = detrended - seasonal
        denom = float(np.var(seasonal + resid))
        if denom > 1e-12:
            seasonal_strength = max(0.0, min(1.0, 1.0 - float(np.var(resid)) / denom))
    else:
        resid = detrended

    # FFT spectral peak for dominant cycle length
    dominant_period = None
    spectral_ratio = 0.0
    if n >= 16 and np.std(detrended) > 1e-10:
        centered = detrended - detrended.mean()
        fft_vals = np.fft.rfft(centered)
        power = np.abs(fft_vals) ** 2
        freqs = np.fft.rfftfreq(n, d=1.0)
        # Only consider cycles between 3 periods and n/2 periods
        valid = (freqs > 0) & ((1.0 / np.where(freqs > 0, freqs, 1.0)) >= 3.0) & ((1.0 / np.where(freqs > 0, freqs, 1.0)) <= n / 2.0)
        if np.any(valid):
            sub_power = power[valid]
            sub_freqs = freqs[valid]
            peak_idx = int(np.argmax(sub_power))
            dominant_period = float(1.0 / sub_freqs[peak_idx])
            spectral_ratio = float(sub_power[peak_idx] / max(np.sum(sub_power), 1e-12))

    # ACF peak check
    acf_peak_lag = None
    acf_peak_val = None
    if n >= 15 and np.std(detrended) > 1e-10:
        try:
            max_nlags = min(n // 2 - 1, max(natural_period + 2, 15))
            acf_vals = acf(detrended, nlags=max_nlags, fft=True)
            if len(acf_vals) > 3:
                # Look for local positive peak at lag >= 3
                cand_lags = [lag for lag in range(3, len(acf_vals) - 1)
                             if acf_vals[lag] > acf_vals[lag - 1] and acf_vals[lag] >= acf_vals[lag + 1]]
                if cand_lags:
                    best_l = max(cand_lags, key=lambda l: acf_vals[l])
                    acf_peak_lag = int(best_l)
                    acf_peak_val = float(acf_vals[best_l])
        except Exception:
            pass

    unit_label = {"daily": "个交易日", "weekly": "周", "monthly": "个月", "quarterly": "个季度", "annual": "年"}.get(frequency, "期")
    has_cycle = bool(seasonal_strength >= 0.22 or spectral_ratio >= 0.24 or (acf_peak_val is not None and acf_peak_val >= 0.28))
    if has_cycle:
        cyc_len = round(dominant_period, 1) if dominant_period else (acf_peak_lag or natural_period)
        cycle_summary = f"检测到较明显周期/季节波动（主周期约 {cyc_len} {unit_label}，季节/周期解释度 {seasonal_strength * 100:.1f}%）"
    else:
        cycle_summary = f"周期性/季节性较弱（季节解释度 {seasonal_strength * 100:.1f}%），波动主要由趋势与随机冲击驱动"

    return {
        "slope_per_period": _r(slope, 6),
        "annualized_slope": _r(annualized_slope, 4),
        "slope_p_value": _r(slope_p, 4),
        "trend_r2": _r(r2, 4),
        "trend_direction": direction,
        "turning_note": turning_note,
        "adf_p_value": _r(adf_p, 4),
        "is_stationary": stationary,
        "has_periodicity": has_cycle,
        "dominant_period": _r(dominant_period, 1),
        "acf_peak_lag": acf_peak_lag,
        "acf_peak_corr": _r(acf_peak_val, 3),
        "seasonal_strength_pct": _r(seasonal_strength * 100.0, 1),
        "cycle_summary": cycle_summary,
        "components": {
            "dates": [str(d) for d in dates],
            "ols_trend": [_r(v, 5) for v in trend_line],
            "smooth_trend": [_r(v, 5) for v in smooth_trend],
            "cycle_seasonal": [_r(v, 5) for v in (seasonal if np.std(seasonal) > 1e-9 else detrended)],
            "residual": [_r(v, 5) for v in resid],
        },
    }


# ---------------------------------------------------------------------------
# 3. 5-Model Walk-Forward Backtest + Multi-Step Forecasting
# ---------------------------------------------------------------------------

def _build_lag_features(y: np.ndarray, t_idx: int, lags: int, period: int) -> np.ndarray:
    """Construct feature vector at index t_idx using strictly past values y[:t_idx]."""
    past = [y[t_idx - k] for k in range(1, lags + 1)]
    diff1 = y[t_idx - 1] - y[t_idx - 2] if t_idx >= 2 else 0.0
    roll_mean = float(np.mean(y[max(0, t_idx - lags):t_idx]))
    roll_std = float(np.std(y[max(0, t_idx - lags):t_idx]))
    angle = 2.0 * math.pi * t_idx / max(period, 2)
    return np.array([*past, diff1, roll_mean, roll_std, float(t_idx), math.sin(angle), math.cos(angle)], dtype=float)


def _build_supervised_matrix(y: np.ndarray, lags: int, period: int) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    rows, targets, indices = [], [], []
    for t_idx in range(lags, len(y)):
        rows.append(_build_lag_features(y, t_idx, lags, period))
        targets.append(y[t_idx])
        indices.append(t_idx)
    return np.vstack(rows), np.array(targets, dtype=float), np.array(indices, dtype=int)


def _fit_best_arima(y_train: np.ndarray) -> Any:
    best_aic = float("inf")
    best_fit = None
    d_order = 1 if len(y_train) >= 16 else 0
    candidates = [(1, d_order, 0), (1, d_order, 1), (2, d_order, 0), (0, d_order, 1), (1, 0, 0)]
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        for order in candidates:
            try:
                fit = ARIMA(y_train, order=order).fit()
                if np.isfinite(fit.aic) and fit.aic < best_aic:
                    best_aic = float(fit.aic)
                    best_fit = (order, fit)
            except Exception:
                continue
    return best_fit


def run_multimodel_forecast(
    values: np.ndarray,
    dates: list[str],
    *,
    frequency: str = "daily",
    horizon: int | None = None,
) -> dict[str, Any]:
    """Compare OLS, ARMA/ARIMA, Decision Tree, Random Forest, and RBF-SVR out-of-sample, then forecast."""
    y = np.asarray(values, dtype=float)
    n = len(y)
    default_h = {"daily": 5, "weekly": 4, "monthly": 4, "quarterly": 3, "annual": 2}.get(frequency, 4)
    H = max(1, min(int(horizon or default_h), 24))
    period = {"monthly": 12, "quarterly": 4, "daily": 20, "weekly": 13, "annual": 3}.get(frequency, 12)

    if n < 18:
        return {"ok": False, "reason": f"有效样本仅 {n} 期（至少需 18 期才能进行多模型样本外评估与预测）"}

    lags = min(6, max(2, n // 10))
    X_all, y_target, idx_all = _build_supervised_matrix(y, lags, period)
    m = len(y_target)
    test_size = min(16, max(4, m // 5))
    train_end = m - test_size

    # Model trainers operating on tabular lag features (predict delta over y[t-1] to handle non-stationary trends cleanly!)
    # Target for tree/SVR models: delta_t = y_t - y_{t-1}, so trees/SVR extrapolate beyond historical min/max!
    prev_y = X_all[:, 0]  # lag-1 is column 0
    delta_target = y_target - prev_y

    # OLS uses [const, lag1, lag2, diff1, time, sin, cos]
    ols_cols = [0, 1, lags, lags + 3, lags + 4, lags + 5] if lags >= 2 else [0, lags, lags + 3, lags + 4, lags + 5]

    preds_oos: dict[str, list[float]] = {
        "OLS 计量回归": [],
        "ARMA/ARIMA 时序": [],
        "决策树 (CART)": [],
        "随机森林 (RF)": [],
        "支持向量机 (SVR)": [],
    }
    actual_oos = y_target[train_end:].tolist()
    prev_oos = prev_y[train_end:].tolist()

    # Walk-forward evaluation on test window (refit every step for small series, every 3 steps for long series)
    step_stride = 1 if test_size <= 8 else 2
    cached_models: dict[str, Any] = {}
    for k_step, pos in enumerate(range(train_end, m)):
        X_tr, y_tr, d_tr = X_all[:pos], y_target[:pos], delta_target[:pos]
        x_te = X_all[pos:pos + 1]
        base_prev = float(x_te[0, 0])
        raw_t = int(idx_all[pos])

        if k_step % step_stride == 0 or not cached_models:
            # 1. OLS
            X_ols_tr = np.column_stack([np.ones(len(X_tr)), X_tr[:, ols_cols]])
            ols_beta, *_ = np.linalg.lstsq(X_ols_tr, y_tr, rcond=None)
            # 2. Decision Tree on delta
            dt_m = SimpleDecisionTreeRegressor(max_depth=4, min_samples_leaf=max(2, len(X_tr) // 18), seed=42).fit(X_tr, d_tr)
            # 3. Random Forest on delta
            rf_m = SimpleRandomForestRegressor(n_estimators=35, max_depth=5, min_samples_leaf=max(2, len(X_tr) // 22), seed=42).fit(X_tr, d_tr)
            # 4. RBF SVR on delta
            svr_m = SimpleRBFSVR(C=2.0, epsilon=0.08).fit(X_tr, d_tr)
            # 5. ARIMA
            arima_info = _fit_best_arima(y[:raw_t])
            cached_models = {"ols": ols_beta, "dt": dt_m, "rf": rf_m, "svr": svr_m, "arima_order": arima_info[0] if arima_info else (1, 1, 0)}

        x_ols_te = np.r_[1.0, x_te[0, ols_cols]]
        preds_oos["OLS 计量回归"].append(float(x_ols_te @ cached_models["ols"]))
        preds_oos["决策树 (CART)"].append(base_prev + float(cached_models["dt"].predict(x_te)[0]))
        preds_oos["随机森林 (RF)"].append(base_prev + float(cached_models["rf"].predict(x_te)[0]))
        preds_oos["支持向量机 (SVR)"].append(base_prev + float(cached_models["svr"].predict(x_te)[0]))

        # ARIMA 1-step from history y[:raw_t]
        try:
            with warnings.catch_warnings():
                warnings.simplefilter("ignore")
                afit = ARIMA(y[:raw_t], order=cached_models["arima_order"]).fit()
                preds_oos["ARMA/ARIMA 时序"].append(float(afit.forecast(steps=1)[0]))
        except Exception:
            preds_oos["ARMA/ARIMA 时序"].append(base_prev)

    # Compute out-of-sample metrics for each model
    act_arr = np.array(actual_oos, dtype=float)
    prv_arr = np.array(prev_oos, dtype=float)
    act_dir = np.sign(act_arr - prv_arr)

    leaderboard = []
    for name, plist in preds_oos.items():
        parr = np.array(plist, dtype=float)
        err = act_arr - parr
        rmse = float(np.sqrt(np.mean(err ** 2)))
        mae = float(np.mean(np.abs(err)))
        dir_acc = float(np.mean(np.sign(parr - prv_arr) == act_dir) * 100.0)
        leaderboard.append({
            "model": name,
            "rmse": _r(rmse, 5),
            "mae": _r(mae, 5),
            "direction_accuracy_pct": _r(dir_acc, 1),
            "_raw_rmse": rmse,
            "_oos_resid_sd": float(np.std(err, ddof=1)) if len(err) > 2 else rmse,
        })

    leaderboard.sort(key=lambda r: r["_raw_rmse"])
    best_entry = leaderboard[0]
    best_model_name = best_entry["model"]
    oos_sigma = max(best_entry["_raw_rmse"], 1e-6)

    # Fit full-sample models for H-step recursive future forecast
    X_ols_full = np.column_stack([np.ones(len(X_all)), X_all[:, ols_cols]])
    ols_beta_full, *_ = np.linalg.lstsq(X_ols_full, y_target, rcond=None)
    dt_full = SimpleDecisionTreeRegressor(max_depth=4, min_samples_leaf=max(2, len(X_all) // 18), seed=42).fit(X_all, delta_target)
    rf_full = SimpleRandomForestRegressor(n_estimators=35, max_depth=5, min_samples_leaf=max(2, len(X_all) // 22), seed=42).fit(X_all, delta_target)
    svr_full = SimpleRBFSVR(C=2.0, epsilon=0.08).fit(X_all, delta_target)
    arima_full = _fit_best_arima(y)
    arima_order_str = f"ARIMA{arima_full[0]}" if arima_full else "ARIMA(1,1,0)"
    if arima_full:
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            arima_fc = np.asarray(arima_full[1].forecast(steps=H), dtype=float)
    else:
        arima_fc = np.repeat(y[-1], H)

    def _roll_forecast(predict_fn, is_delta: bool) -> list[float]:
        buf = list(y.astype(float))
        out_fc = []
        for h in range(H):
            t_idx = len(buf)
            feat = _build_lag_features(np.asarray(buf, dtype=float), t_idx, lags, period)
            val = float(predict_fn(feat))
            nxt = buf[-1] + val if is_delta else val
            buf.append(nxt)
            out_fc.append(nxt)
        return out_fc

    model_forecasts: dict[str, list[float]] = {
        "OLS 计量回归": _roll_forecast(lambda f: float(np.r_[1.0, f[ols_cols]] @ ols_beta_full), is_delta=False),
        "ARMA/ARIMA 时序": arima_fc.tolist(),
        "决策树 (CART)": _roll_forecast(lambda f: float(dt_full.predict(f)[0]), is_delta=True),
        "随机森林 (RF)": _roll_forecast(lambda f: float(rf_full.predict(f)[0]), is_delta=True),
        "支持向量机 (SVR)": _roll_forecast(lambda f: float(svr_full.predict(f)[0]), is_delta=True),
    }

    # Generate future date labels
    last_ts = pd.Timestamp(dates[-1])
    if frequency == "daily":
        fut_dates = [d.strftime("%Y-%m-%d") for d in pd.bdate_range(last_ts + pd.Timedelta(days=1), periods=H)]
    elif frequency == "weekly":
        fut_dates = [(last_ts + pd.Timedelta(weeks=i)).strftime("%Y-%m-%d") for i in range(1, H + 1)]
    elif frequency == "monthly":
        fut_dates = [(last_ts + pd.DateOffset(months=i) + pd.offsets.MonthEnd(0)).strftime("%Y-%m-%d") for i in range(1, H + 1)]
    elif frequency == "quarterly":
        fut_dates = [(last_ts + pd.DateOffset(months=3 * i) + pd.offsets.MonthEnd(0)).strftime("%Y-%m-%d") for i in range(1, H + 1)]
    else:
        fut_dates = [(last_ts + pd.DateOffset(years=i)).strftime("%Y-%m-%d") for i in range(1, H + 1)]

    best_fc = model_forecasts[best_model_name]
    top2_names = [leaderboard[0]["model"], leaderboard[1]["model"]]
    ensemble_fc = [0.5 * (model_forecasts[top2_names[0]][i] + model_forecasts[top2_names[1]][i]) for i in range(H)]

    forecast_rows = []
    for i in range(H):
        # Widening 95% interval scaled by sqrt(h+1) and cross-model dispersion
        cross_sd = float(np.std([model_forecasts[m_name][i] for m_name in model_forecasts]))
        band = 1.96 * math.sqrt((oos_sigma * math.sqrt(i + 1)) ** 2 + 0.25 * cross_sd ** 2)
        pt = best_fc[i]
        forecast_rows.append({
            "step": i + 1,
            "date": fut_dates[i],
            "point": _r(pt, 4),
            "ensemble_top2": _r(ensemble_fc[i], 4),
            "ci95_low": _r(pt - band, 4),
            "ci95_high": _r(pt + band, 4),
        })

    clean_board = [
        {
            "rank": idx + 1,
            "model": r["model"] + (f" ({arima_order_str})" if r["model"].startswith("ARMA") else ""),
            "raw_model": r["model"],
            "rmse": r["rmse"],
            "mae": r["mae"],
            "direction_accuracy_pct": r["direction_accuracy_pct"],
            "next_1_forecast": _r(model_forecasts[r["model"]][0], 4),
            "horizon_end_forecast": _r(model_forecasts[r["model"]][-1], 4),
        }
        for idx, r in enumerate(leaderboard)
    ]

    return {
        "ok": True,
        "test_window_n": test_size,
        "horizon": H,
        "best_model": clean_board[0]["model"],
        "best_raw_model": best_model_name,
        "best_rmse": clean_board[0]["rmse"],
        "arima_spec": arima_order_str,
        "leaderboard": clean_board,
        "forecast": forecast_rows,
        "all_model_paths": {k: [_r(v, 4) for v in vals] for k, vals in model_forecasts.items()},
    }
