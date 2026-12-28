"""IV/2SLS, sharp RDD and synthetic control for expert mode.

Each estimator returns the same shape as `core._did` / `core._fe`: a `main`
estimate, the diagnostics its method requires, and a list of robustness
specifications. None of them decides a grade; `core.grade` does that.

Fixed diagnostics follow docs/Expert_Mode_Workflow.md:
  IV / 2SLS      first-stage strength, weak-IV-robust interval, exclusion argument
  RDD            density at the cutoff, covariate continuity, bandwidth sensitivity
  synthetic      pre-treatment fit, placebo permutation, leave-one-donor-out
"""
from __future__ import annotations

import numpy as np
import pandas as pd
from scipy import optimize, stats

WEAK_IV_F = 10.0     # cluster-robust first-stage F below this: the instrument is weak
MIN_SIDE = 20        # RDD: observations needed on each side of the cutoff inside the bandwidth
MIN_DONORS = 10      # SCM: donors needed before a placebo distribution means anything
MIN_PRE = 5          # SCM: pre-intervention periods needed to fit weights

ASSUMPTIONS = {
    "iv": ["相关性：工具变量与内生解释变量相关（第一阶段可以检验）",
           "排他性：工具变量只通过内生解释变量影响结果（数据无法检验，依赖你的论证）",
           "外生性：工具变量与结果方程的扰动项不相关",
           "本程序不吸收个体与时间固定效应；需要控制时变混杂时，请把相应变量列为控制变量"],
    "rdd": ["断点处个体无法精确操纵运行变量",
            "断点两侧的潜在结果连续",
            "带宽内没有其他恰好在断点同时变化的政策或制度"],
    "scm": ["合成对照在干预前能复制处理单位的结果路径",
            "若没有干预，处理单位与合成对照之间的差异会保持稳定",
            "干预不影响对照单位"],
}


# ---- shared helpers ----------------------------------------------------------

def _ols_cluster(y: np.ndarray, X: np.ndarray, clusters) -> tuple[np.ndarray, np.ndarray, np.ndarray, int]:
    """OLS with cluster-robust covariance. Returns (beta, cov, resid, n_clusters)."""
    n, k = X.shape
    XtX_inv = np.linalg.pinv(X.T @ X)
    beta = XtX_inv @ (X.T @ y)
    resid = y - X @ beta
    groups = pd.factorize(np.asarray(clusters))[0]
    G = int(groups.max()) + 1
    meat = np.zeros((k, k))
    for g in range(G):
        m = groups == g
        s = X[m].T @ resid[m]
        meat += np.outer(s, s)
    scale = (G / max(G - 1, 1)) * ((n - 1) / max(n - k, 1))
    return beta, scale * XtX_inv @ meat @ XtX_inv, resid, G


def _wald(beta: np.ndarray, cov: np.ndarray, idx: list[int]) -> tuple[float, int]:
    b, V = beta[idx], cov[np.ix_(idx, idx)]
    return float(b @ np.linalg.pinv(V) @ b), int(np.linalg.matrix_rank(V))


def _main(term: str, est: float, se: float | None, n: int) -> dict:
    if se is None:
        return {"term": term, "estimate": float(est), "se": None, "low": None, "high": None, "n": int(n)}
    return {"term": term, "estimate": float(est), "se": float(se), "low": float(est - 1.96 * se),
            "high": float(est + 1.96 * se), "n": int(n)}


# ---- IV / 2SLS ---------------------------------------------------------------

def iv(df: pd.DataFrame, d: dict) -> dict:
    endog = d["endogenous"]
    instr, controls = list(d["instruments"]), list(d["controls"])
    y = df[d["outcome"]].to_numpy(dtype=float)
    x_endog = df[endog].to_numpy(dtype=float)
    Z_excl = df[instr].to_numpy(dtype=float)
    W = df[controls].to_numpy(dtype=float) if controls else np.empty((len(df), 0))
    clusters = df[d["cluster"]].to_numpy()
    n = len(df)
    ones = np.ones((n, 1))
    Z = np.column_stack([ones, W, Z_excl])
    X = np.column_stack([ones, W, x_endog.reshape(-1, 1)])
    k, q = X.shape[1], Z_excl.shape[1]
    excl = list(range(1 + W.shape[1], 1 + W.shape[1] + q))

    def second_stage(Z_excl_used, W_used):
        """2SLS with cluster-robust covariance; residuals are evaluated at the actual regressors."""
        Zm = np.column_stack([ones, W_used, Z_excl_used])
        Xm = np.column_stack([ones, W_used, x_endog.reshape(-1, 1)])
        pi, _, v_hat, _ = _ols_cluster(x_endog, Zm, clusters)
        X_hat = np.column_stack([ones, W_used, (Zm @ pi).reshape(-1, 1)])
        XtX_inv = np.linalg.pinv(X_hat.T @ X_hat)
        b = XtX_inv @ (X_hat.T @ y)
        e = y - Xm @ b
        groups = pd.factorize(clusters)[0]
        meat = np.zeros((X_hat.shape[1], X_hat.shape[1]))
        for g in range(G):
            sel = groups == g
            s = X_hat[sel].T @ e[sel]
            meat += np.outer(s, s)
        cov = (G / max(G - 1, 1)) * ((n - 1) / max(n - X_hat.shape[1], 1)) * XtX_inv @ meat @ XtX_inv
        return b, cov, v_hat, Xm, e

    G = int(pd.factorize(clusters)[1].size)
    beta, cov, v_hat, X_actual, resid = second_stage(Z_excl, W)
    se = np.sqrt(np.maximum(np.diag(cov), 1e-24))
    endog_idx = k - 1

    # First stage: cluster-robust Wald on the excluded instruments.
    pi, V_pi, _, _ = _ols_cluster(x_endog, Z, clusters)
    fs_stat, fs_df = _wald(pi, V_pi, excl)
    fs_p = float(stats.chi2.sf(fs_stat, max(fs_df, 1)))
    weak = fs_stat < WEAK_IV_F

    # Anderson-Rubin: the weak-instrument-robust interval for the endogenous coefficient.
    crit = float(stats.chi2.ppf(0.95, max(q, 1)))

    def ar_stat(b0: float) -> float:
        g, Vg, _, _ = _ols_cluster(y - b0 * x_endog, Z, clusters)
        return _wald(g, Vg, excl)[0]

    grid = np.linspace(beta[endog_idx] - 20 * se[endog_idx], beta[endog_idx] + 20 * se[endog_idx], 2001)
    inside = [float(b) for b in grid if ar_stat(float(b)) <= crit]
    bounded = bool(inside) and bool(inside[0] > grid[0]) and bool(inside[-1] < grid[-1])
    ar = {"bounded": bounded, "low": inside[0] if inside else None, "high": inside[-1] if inside else None,
          "critical": crit}

    # Wu-Hausman: does the first-stage residual enter the outcome equation?
    cf_beta, cf_cov, _, _ = _ols_cluster(y, np.column_stack([X_actual, v_hat.reshape(-1, 1)]), clusters)
    wh = float(cf_beta[-1] ** 2 / max(cf_cov[-1, -1], 1e-30))
    wh_p = float(stats.chi2.sf(wh, 1))

    # Sargan, homoskedastic only; a cluster-robust Hansen J needs efficient GMM, which is not implemented here.
    sargan = None
    if q > 1:
        Pz = Z @ np.linalg.pinv(Z.T @ Z) @ Z.T
        sigma2 = float(resid @ resid) / max(n - k, 1)
        stat = float(resid @ Pz @ resid) / max(sigma2, 1e-30)
        sargan = {"stat": stat, "df": q - 1, "p": float(stats.chi2.sf(stat, q - 1))}

    robustness = []
    if controls:
        b2, _, _, _, _ = second_stage(Z_excl, np.empty((n, 0)))
        robustness.append({"spec": "不加控制变量", "estimate": float(b2[-1])})
    if q > 1:
        for j, name in enumerate(instr):
            keep = [i for i in range(q) if i != j]
            b2, _, _, _, _ = second_stage(Z_excl[:, keep], W)
            robustness.append({"spec": f"剔除工具变量 {name}", "estimate": float(b2[-1])})

    return {
        "main": _main(f"{endog} 的 2SLS 系数", beta[endog_idx], se[endog_idx], n),
        "coefficients": [{"term": name, "estimate": float(b), "se": float(s)}
                         for name, b, s in zip(["const", *controls, endog], beta, se)],
        "first_stage": {"f": fs_stat, "p": fs_p, "weak": bool(weak), "instruments": instr, "clusters": G},
        "weak_iv_ci": ar,
        "wu_hausman": {"stat": wh, "p": wh_p},
        "sargan": sargan,
        "exclusion": d["exclusion"],
        "untestable": ["排他性：工具变量只能通过内生解释变量影响结果。数据无法检验这一点，结论以你写下的论证为前提。"],
        "robustness": robustness,
        "n": n,
        "engine_warnings": [],
    }


# ---- sharp RDD ---------------------------------------------------------------

def _ik_bandwidth(x: np.ndarray) -> float:
    """Rule-of-thumb bandwidth for a local linear fit: 1.06 * sd * n^(-1/5)."""
    return float(1.06 * np.std(x, ddof=1) * len(x) ** (-0.2))


def rdd(df: pd.DataFrame, d: dict) -> dict:
    running, outcome = d["running"], d["outcome"]
    cutoff = float(d["cutoff"])
    sign = 1.0 if d["treat_side"] == "above" else -1.0
    x = sign * (df[running].to_numpy(dtype=float) - cutoff)   # positive = treated side
    y = df[outcome].to_numpy(dtype=float)
    clusters = df[d["cluster"]].to_numpy()
    n = len(df)
    auto = not d.get("bandwidth")
    h = float(d["bandwidth"]) if d.get("bandwidth") else _ik_bandwidth(x)
    if h <= 0:
        raise ValueError("带宽必须为正数")

    def fit(target: np.ndarray, width: float) -> dict | None:
        # Observations exactly at the cutoff are dropped: their treatment status is undefined.
        m = (x != 0) & (np.abs(x) <= width)
        n_left, n_right = int(((x < 0) & m).sum()), int(((x > 0) & m).sum())
        if n_left < MIN_SIDE or n_right < MIN_SIDE:
            return None
        X = np.column_stack([np.ones(int(m.sum())), x[m], (x[m] > 0).astype(float),
                             (x[m] > 0).astype(float) * x[m]])
        beta, cov, _, G = _ols_cluster(target[m], X, clusters[m])
        se = float(np.sqrt(max(cov[2, 2], 1e-24)))
        return {"estimate": float(beta[2]), "se": se, "low": float(beta[2] - 1.96 * se),
                "high": float(beta[2] + 1.96 * se), "p": float(2 * stats.norm.sf(abs(beta[2]) / se)),
                "n_left": n_left, "n_right": n_right, "n": int(m.sum()), "clusters": G}

    main = fit(y, h)
    if main is None:
        raise ValueError(f"带宽 {h:.4g} 内断点两侧的观测不足（每侧至少 {MIN_SIDE} 个），无法估计。"
                         "请增大带宽或检查运行变量与断点。")

    # Density at the cutoff. Manipulation shows up as a pile-up right at the cutoff, so the test
    # uses a narrow symmetric window; over the whole bandwidth the pile-up is diluted away.
    # The narrow window is the 25th percentile of |x|, which keeps it local while guaranteeing
    # enough observations on each side. Under continuity, half the observations fall on each side.
    def density(width: float) -> dict:
        m = (x != 0) & (np.abs(x) <= width)
        left, right = int(((x < 0) & m).sum()), int(((x > 0) & m).sum())
        if left + right < 2 * MIN_SIDE:
            return {"window": float(width), "n_left": left, "n_right": right, "p": None}
        return {"window": float(width), "n_left": left, "n_right": right,
                "p": float(stats.binomtest(left, left + right, 0.5).pvalue)}

    nonzero = np.abs(x[x != 0])
    narrow = density(float(np.quantile(nonzero, 0.25))) if len(nonzero) else density(h)
    wide = density(h)

    balance = []
    for name in d.get("controls") or []:
        b = fit(df[name].to_numpy(dtype=float), h)
        if b is None:
            balance.append({"term": name, "available": False})
        else:
            balance.append({"term": name, "available": True, "estimate": b["estimate"], "p": b["p"]})

    robustness = []
    for label, width in (("带宽减半", h / 2), ("带宽加倍", h * 2)):
        alt = fit(y, width)
        robustness.append({"spec": f"{label}（{width:.4g}）",
                           **({"estimate": alt["estimate"]} if alt else {"error": f"带宽内每侧不足 {MIN_SIDE} 个观测"})})

    return {
        "main": _main("断点处局部线性跳跃", main["estimate"], main["se"], main["n"]),
        "bandwidth": {"value": h, "auto": auto},
        "density": {"narrow": narrow, "wide": wide,
                    "n_left": narrow["n_left"], "n_right": narrow["n_right"], "p": narrow["p"]},
        "balance": balance,
        "robustness": robustness,
        "n": n,
        "engine_warnings": [],
    }


# ---- synthetic control -------------------------------------------------------

def _simplex_fit(y: np.ndarray, D: np.ndarray) -> np.ndarray:
    """Non-negative weights that sum to one and best reproduce y from the donors."""
    k = D.shape[1]
    if k == 1:
        return np.array([1.0])
    f = lambda w: float(np.sum((y - D @ w) ** 2))
    g = lambda w: -2.0 * (D.T @ (y - D @ w))
    res = optimize.minimize(f, np.full(k, 1.0 / k), jac=g, method="SLSQP", bounds=[(0.0, 1.0)] * k,
                            constraints=[{"type": "eq", "fun": lambda w: float(w.sum() - 1.0),
                                          "jac": lambda w: np.ones(k)}],
                            options={"ftol": 1e-12, "maxiter": 1000})
    w = np.clip(np.asarray(res.x, dtype=float), 0.0, 1.0)
    total = float(w.sum())
    return w / total if total > 0 else np.full(k, 1.0 / k)


def scm(df: pd.DataFrame, d: dict) -> dict:
    unit, time, outcome = d["unit"], d["time"], d["outcome"]
    treated = str(d["treated_unit"])
    t0 = float(pd.to_numeric(pd.Series([d["intervention"]]), errors="coerce").iloc[0])
    wide = df.pivot(index=time, columns=unit, values=outcome).sort_index()
    if treated not in wide.columns:
        raise ValueError(f"处理单位 {treated!r} 不在个体列中")
    wide = wide.dropna(axis=1)          # a donor with holes cannot be matched period by period
    if treated not in wide.columns:
        raise ValueError("处理单位的结果序列有缺失值，无法构造合成对照")
    pre, post = wide.index < t0, wide.index >= t0
    if int(pre.sum()) < MIN_PRE:
        raise ValueError(f"干预前至少需要 {MIN_PRE} 期，当前 {int(pre.sum())} 期")
    if int(post.sum()) < 1:
        raise ValueError("干预后没有观测期")
    donors = [c for c in wide.columns if c != treated]
    if len(donors) < MIN_DONORS:
        raise ValueError(f"有效对照单位不足 {MIN_DONORS} 个，当前 {len(donors)} 个")

    def gap_for(target: str, pool: list[str]) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        y_pre = wide.loc[pre, target].to_numpy(dtype=float)
        D_pre = wide.loc[pre, pool].to_numpy(dtype=float)
        w = _simplex_fit(y_pre, D_pre)
        post_gap = wide.loc[post, target].to_numpy(dtype=float) - wide.loc[post, pool].to_numpy(dtype=float) @ w
        return w, y_pre - D_pre @ w, post_gap

    w, pre_resid, gap = gap_for(treated, donors)
    pre_rmspe = float(np.sqrt(np.mean(pre_resid ** 2)))
    post_rmspe = float(np.sqrt(np.mean(gap ** 2)))

    # Placebo: every unit takes a turn as the treated one. The real unit must have the largest
    # post/pre RMSPE ratio to stand out; ranking it against the donors that beat it is the p-value.
    ratios, pre_fits = {}, {}
    for j in [treated] + donors:
        others = [c for c in wide.columns if c != j]
        if len(others) < 2:
            continue
        _, pre_j, post_j = gap_for(j, others)
        pre_fits[j] = float(np.sqrt(np.mean(pre_j ** 2)))
        ratios[j] = float(np.sqrt(np.mean(post_j ** 2))) / max(pre_fits[j], 1e-12)
    rank = 1 + sum(1 for j in donors if j in ratios and ratios[j] > ratios[treated])
    placebo_p = rank / max(len(ratios), 1)
    pre_median = float(np.median([v for k, v in pre_fits.items() if k != treated] or [pre_rmspe]))

    robustness = []
    for i, col in enumerate(donors):
        if w[i] > 0.01:
            keep = [c for j, c in enumerate(donors) if j != i]
            _, _, g2 = gap_for(treated, keep)
            robustness.append({"spec": f"剔除对照 {col}", "estimate": float(np.mean(g2))})

    return {
        "main": _main("干预后平均缺口", float(np.mean(gap)), None, int(post.sum())),
        "path": [{"period": str(p), "gap": float(g)} for p, g in zip(wide.index[post], gap)],
        "weights": [{"unit": c, "weight": float(v)} for c, v in zip(donors, w) if v > 1e-4],
        "pre_fit": {"rmspe": pre_rmspe, "placebo_median": pre_median, "periods": int(pre.sum())},
        "placebo": {"rank": rank, "of": len(ratios), "p": placebo_p},
        "robustness": robustness,
        "n": int(len(df)),
        "engine_warnings": [],
    }
