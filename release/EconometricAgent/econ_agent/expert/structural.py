"""Audited structural econometrics engine (Two-Step Optimal GMM + SMM).

Runs inside the controlled pandas/numpy/scipy backend (never inside the bare
Monty sandbox). Provides:
  1. Two-step efficient linear GMM with HC1 or Newey-West HAC weighting and
     Hansen J overidentification test (covers Euler equations, linear SDF,
     overidentified IV-GMM, dynamic panel moments).
  2. Deterministic Simulated Method of Moments (SMM) templates for canonical
     financial structural models (corporate financing-friction investment,
     consumption/asset-pricing Euler SDF) with numerical Jacobian sensitivity
     (Andrews-Gentzkow-Shapiro style moment-to-parameter mapping) and
     counterfactual policy simulation.
"""
from __future__ import annotations

import numpy as np
import pandas as pd
from scipy import optimize, stats


STRUCTURAL_ASSUMPTIONS = [
    "经济主体最优化与均衡条件成立（欧拉方程 / Bellman 方程 / SDF 无套利条件设定正确）",
    "深层结构参数 θ 在反事实政策变动下保持不变（应对卢卡斯批判的核心前提）",
    "矩条件在真实参数 θ0 处满足 E[g(x_t, θ0)] = 0，且雅可比矩阵 G = ∂E[g]/∂θ 列满秩（局部识别）",
    "外部校准参数（如折现率、折旧率）取值准确，其设定误差会向待估参数传导",
]


def _hac_S(g: np.ndarray, lags: int) -> np.ndarray:
    """Newey-West Bartlett-kernel long-run covariance of moment matrix g (n x q)."""
    n, q = g.shape
    S = (g.T @ g) / n
    for ell in range(1, max(0, lags) + 1):
        w = 1.0 - ell / (lags + 1.0)
        gamma = (g[ell:].T @ g[:-ell]) / n
        S = S + w * (gamma + gamma.T)
    return S


def gmm_two_step(
    y: np.ndarray,
    X: np.ndarray,
    Z: np.ndarray,
    *,
    x_names: list[str],
    z_names: list[str],
    hac_lags: int = 0,
    add_constant: bool = True,
    counterfactual_shift: dict[str, float] | None = None,
) -> dict:
    """Two-step efficient linear GMM: E[Z_t (y_t - X_t' theta)] = 0.

    Returns estimated parameters, SEs, t/p-values, 95% CIs, Hansen J test,
    first-stage relevance R^2, and optional linear counterfactual shift.
    """
    y = np.asarray(y, dtype=float).reshape(-1)
    X = np.asarray(X, dtype=float)
    Z = np.asarray(Z, dtype=float)
    if X.ndim == 1:
        X = X.reshape(-1, 1)
    if Z.ndim == 1:
        Z = Z.reshape(-1, 1)
    n = len(y)
    names_x = list(x_names)
    names_z = list(z_names)
    if add_constant:
        ones = np.ones((n, 1))
        X = np.column_stack([ones, X])
        Z = np.column_stack([ones, Z])
        names_x = ["const"] + names_x
        names_z = ["const"] + names_z

    k, q = X.shape[1], Z.shape[1]
    if q < k:
        raise ValueError(f"矩条件不足（阶条件失败）：工具/矩数量 q={q} < 待估参数数量 k={k}，模型欠识别。")
    if n <= max(k, q) + 5:
        raise ValueError(f"有效样本量 n={n} 过少，不足以做两步最优 GMM 估计（至少需 > {max(k, q) + 5}）。")

    # Step 1: W1 = (Z'Z / n)^(-1)
    W1 = np.linalg.pinv((Z.T @ Z) / n)
    G = (Z.T @ X) / n  # q x k
    Zy = (Z.T @ y) / n  # q
    theta1 = np.linalg.pinv(G.T @ W1 @ G) @ (G.T @ W1 @ Zy)
    e1 = y - X @ theta1

    # Optimal weighting matrix W2 = S^(-1)
    g1 = Z * e1[:, None]  # n x q
    lags = int(hac_lags) if hac_lags and hac_lags > 0 else 0
    S = _hac_S(g1, lags)
    # Small ridge safeguard only if singular
    W2 = np.linalg.pinv(S)

    # Step 2: Efficient GMM
    A = G.T @ W2 @ G
    A_inv = np.linalg.pinv(A)
    theta2 = A_inv @ (G.T @ W2 @ Zy)
    e2 = y - X @ theta2
    g2 = Z * e2[:, None]
    S2 = _hac_S(g2, lags)
    # Sandwich covariance (robust even if S2 slightly differs from S)
    V = (A_inv @ (G.T @ W2 @ S2 @ W2 @ G) @ A_inv) / n
    se = np.sqrt(np.maximum(np.diag(V), 1e-24))

    params = []
    for i, name in enumerate(names_x):
        est = float(theta2[i])
        s_i = float(se[i])
        t_val = est / s_i if s_i > 0 else 0.0
        p_val = float(2.0 * stats.norm.sf(abs(t_val)))
        params.append({
            "parameter": name,
            "estimate": round(est, 6),
            "se": round(s_i, 6),
            "t_stat": round(t_val, 4),
            "p_value": round(p_val, 6),
            "ci95": [round(est - 1.96 * s_i, 6), round(est + 1.96 * s_i, 6)],
        })

    # Hansen J overidentification test
    df_j = q - k
    g_bar = g2.mean(axis=0)
    j_stat = float(n * (g_bar @ W2 @ g_bar))
    if df_j > 0:
        j_p = float(stats.chi2.sf(max(j_stat, 0.0), df_j))
        hansen_j = {
            "stat": round(j_stat, 4),
            "df": int(df_j),
            "p_value": round(j_p, 6),
            "pass_05": bool(j_p >= 0.05),
            "note": "p >= 0.05 表示未拒绝矩条件联合有效；p < 0.05 提示模型设定或工具排他性可能存在违背。",
        }
    else:
        hansen_j = {
            "stat": 0.0,
            "df": 0,
            "p_value": None,
            "pass_05": None,
            "note": "恰好识别（q = k），无自由度执行 Hansen J 过度识别检验。",
        }

    # Counterfactual policy shift (if requested)
    cf_out = None
    if counterfactual_shift:
        param_map = {p["parameter"]: p["estimate"] for p in params}
        delta_y = 0.0
        used_shifts = {}
        for k_name, delta_x in counterfactual_shift.items():
            if k_name in param_map:
                delta_y += param_map[k_name] * float(delta_x)
                used_shifts[k_name] = float(delta_x)
        if used_shifts:
            cf_out = {
                "shifts": used_shifts,
                "predicted_outcome_change": round(float(delta_y), 6),
                "baseline_y_mean": round(float(np.mean(y)), 6),
                "counterfactual_y_mean": round(float(np.mean(y) + delta_y), 6),
                "caveat": "线性反事实外推假设深层结构参数 θ 在冲击下保持不变（无卢卡斯批判偏移）。",
            }

    return {
        "estimator": "Two-Step Optimal GMM",
        "n": int(n),
        "n_params": int(k),
        "n_moments": int(q),
        "cov_type": f"Newey-West HAC (lags={lags})" if lags > 0 else "Heteroskedasticity-Robust (HC)",
        "parameters": params,
        "hansen_j": hansen_j,
        "instruments": names_z,
        "counterfactual": cf_out,
        "assumptions": STRUCTURAL_ASSUMPTIONS,
    }


# ---- Deterministic SMM Structural Templates ----------------------------------

def _simulate_corporate_investment(theta: np.ndarray, eps: np.ndarray) -> np.ndarray:
    """Stylized dynamic corporate investment model with financing & adjustment frictions.

    theta = [rho (productivity persistence), psi (convex adj cost), lam (financing friction)]
    Returns 4 simulated moments: [mean_ik, std_ik, ac1_ik, cf_sensitivity].
    """
    rho, psi, lam = float(theta[0]), float(theta[1]), float(theta[2])
    # eps shape: (n_firms, n_periods)
    n_firms, T = eps.shape
    z = np.zeros((n_firms, T))
    for t in range(1, T):
        z[:, t] = rho * z[:, t - 1] + 0.12 * eps[:, t]
    # Cash flow rises with productivity; external financing friction raises shadow cost
    cf = 0.14 + 0.35 * z + 0.03 * eps
    # Optimal investment rate balances productivity, adjustment cost psi, and financing wedge lam
    ik = np.zeros((n_firms, T))
    ik[:, 0] = 0.10
    smooth = psi / (1.0 + psi)
    cf_pass = 0.12 + 0.55 * (lam / (1.0 + lam))
    for t in range(1, T):
        target_ik = 0.08 + (0.28 / (1.0 + 0.8 * psi)) * z[:, t] + cf_pass * (cf[:, t] - 0.14) - 0.025 * lam
        ik[:, t] = smooth * ik[:, t - 1] + (1.0 - smooth) * target_ik

    burn = T // 3
    ik_s = ik[:, burn:]
    cf_s = cf[:, burn:]
    mean_ik = float(np.mean(ik_s))
    std_ik = float(np.std(ik_s))
    # Pooled lag-1 autocorrelation
    x0, x1 = ik_s[:, :-1].ravel(), ik_s[:, 1:].ravel()
    ac1_ik = float(np.corrcoef(x0, x1)[0, 1]) if np.std(x0) > 1e-12 and np.std(x1) > 1e-12 else 0.0
    # Cash-flow sensitivity of investment (slope of ik on cf)
    cov_ic = float(np.cov(cf_s.ravel(), ik_s.ravel())[0, 1])
    var_c = float(np.var(cf_s.ravel()))
    cf_sens = cov_ic / max(var_c, 1e-12)
    return np.array([mean_ik, std_ik, ac1_ik, cf_sens], dtype=float)


def _simulate_consumption_sdf(theta: np.ndarray, eps: np.ndarray) -> np.ndarray:
    """Stylized CRRA consumption/asset-pricing Euler model (log-normal approximation).

    theta = [beta (discount factor), gamma (relative risk aversion)]
    Returns 3 moments: [risk_free_rate_pct, equity_premium_pct, sharpe_ratio].
    """
    beta, gamma = float(theta[0]), float(theta[1])
    # Simulated annual consumption growth ~ N(mu_c, sigma_c^2), market return correlated with c
    mu_c = 0.02
    sigma_c = 0.032
    dc = mu_c + sigma_c * eps[0]
    # Log SDF m = ln(beta) - gamma * dc
    m = np.log(max(beta, 1e-6)) - gamma * dc
    rf = (np.exp(-float(np.mean(m)) - 0.5 * float(np.var(m))) - 1.0) * 100.0
    # Equity return with cov(dc, r_m) = 0.0024, sigma_m = 0.16
    sigma_m = 0.16
    cov_cm = 0.0024
    eq_prem = (gamma * cov_cm) * 100.0
    sharpe = (eq_prem / 100.0) / sigma_m
    return np.array([rf, eq_prem, sharpe], dtype=float)


SMM_TEMPLATES = {
    "corporate_investment_friction": {
        "name": "动态公司金融投资与融资约束结构模型（SMM）",
        "param_names": ["rho_prod", "psi_adj_cost", "lambda_fin_friction"],
        "moment_names": ["mean_ik", "std_ik", "ac1_ik", "cf_sensitivity"],
        "bounds": [(0.10, 0.95), (0.05, 5.0), (0.0, 3.0)],
        "x0": [0.65, 1.0, 0.5],
        "sim_fn": _simulate_corporate_investment,
        "eps_shape": (120, 45),
        "default_cf": {"lambda_fin_friction": -0.25},  # e.g., credit/refinancing policy lowering friction
    },
    "consumption_euler_sdf": {
        "name": "消费欧拉方程与随机折现因子定价模型（CRRA-SDF SMM）",
        "param_names": ["beta_discount", "gamma_risk_aversion"],
        "moment_names": ["risk_free_rate_pct", "equity_premium_pct", "sharpe_ratio"],
        "bounds": [(0.85, 0.999), (0.5, 20.0)],
        "x0": [0.97, 5.0],
        "sim_fn": _simulate_consumption_sdf,
        "eps_shape": (1, 2000),
        "default_cf": {"gamma_risk_aversion": -1.0},
    },
}


def smm_match(
    template: str,
    target_moments: dict[str, float],
    *,
    seed: int = 42,
    counterfactual_shift: dict[str, float] | None = None,
) -> dict:
    """Estimate structural parameters via deterministic SMM moment matching."""
    if template not in SMM_TEMPLATES:
        raise ValueError(f"不支持的 SMM 模板 {template!r}。可选：{', '.join(SMM_TEMPLATES)}")
    spec = SMM_TEMPLATES[template]
    m_names = spec["moment_names"]
    p_names = spec["param_names"]
    missing = [m for m in m_names if m not in target_moments]
    if missing:
        raise ValueError(f"模板 {template} 缺少目标矩：{', '.join(missing)}。需要：{', '.join(m_names)}")

    m_data = np.array([float(target_moments[m]) for m in m_names], dtype=float)
    # Normalize weights by squared scale of empirical moments so objective is scale-invariant
    scale = np.maximum(np.abs(m_data), 0.05)
    W = np.diag(1.0 / (scale ** 2))

    rng = np.random.default_rng(int(seed))
    eps = rng.standard_normal(spec["eps_shape"])
    sim_fn = spec["sim_fn"]

    def obj(th: np.ndarray) -> float:
        diff = m_data - sim_fn(th, eps)
        return float(diff @ W @ diff)

    res = optimize.minimize(
        obj,
        x0=np.array(spec["x0"], dtype=float),
        method="L-BFGS-B",
        bounds=spec["bounds"],
        options={"maxiter": 200},
    )
    th_hat = res.x
    m_sim = sim_fn(th_hat, eps)

    # Numerical Jacobian ∂m / ∂θ (shows which moment identifies which parameter)
    h_step = 1e-4
    jac = np.zeros((len(m_names), len(p_names)))
    for j in range(len(p_names)):
        th_p = th_hat.copy()
        th_m = th_hat.copy()
        th_p[j] = min(spec["bounds"][j][1], th_p[j] + h_step)
        th_m[j] = max(spec["bounds"][j][0], th_m[j] - h_step)
        denom = max(th_p[j] - th_m[j], 1e-8)
        jac[:, j] = (sim_fn(th_p, eps) - sim_fn(th_m, eps)) / denom

    ident_map = []
    for j, pname in enumerate(p_names):
        col_abs = np.abs(jac[:, j] / scale)
        top_idx = int(np.argmax(col_abs))
        ident_map.append({
            "parameter": pname,
            "estimate": round(float(th_hat[j]), 6),
            "primary_identifying_moment": m_names[top_idx],
            "standardized_sensitivity": round(float(col_abs[top_idx]), 4),
        })

    moment_fit = [
        {
            "moment": m_names[i],
            "data": round(float(m_data[i]), 6),
            "simulated": round(float(m_sim[i]), 6),
            "diff": round(float(m_sim[i] - m_data[i]), 6),
        }
        for i in range(len(m_names))
    ]

    # Counterfactual policy simulation
    cf_spec = counterfactual_shift if counterfactual_shift is not None else spec["default_cf"]
    th_cf = th_hat.copy()
    applied_cf = {}
    for j, pname in enumerate(p_names):
        if pname in cf_spec:
            lo, hi = spec["bounds"][j]
            new_val = float(np.clip(th_cf[j] + float(cf_spec[pname]), lo, hi))
            applied_cf[pname] = {"before": round(float(th_cf[j]), 6), "after": round(new_val, 6)}
            th_cf[j] = new_val
    m_cf = sim_fn(th_cf, eps)
    cf_table = [
        {
            "moment": m_names[i],
            "baseline_sim": round(float(m_sim[i]), 6),
            "counterfactual_sim": round(float(m_cf[i]), 6),
            "delta": round(float(m_cf[i] - m_sim[i]), 6),
        }
        for i in range(len(m_names))
    ]

    return {
        "estimator": "Simulated Method of Moments (SMM)",
        "template": template,
        "template_name": spec["name"],
        "seed": int(seed),
        "converged": bool(res.success),
        "objective": round(float(res.fun), 6),
        "parameters": ident_map,
        "moment_fit": moment_fit,
        "counterfactual": {
            "parameter_shifts": applied_cf,
            "simulated_effects": cf_table,
            "note": "固定随机种子与外生冲击路径下的反事实政策模拟，避免蒙特卡洛抽样噪声干扰。",
        },
        "assumptions": STRUCTURAL_ASSUMPTIONS,
    }
