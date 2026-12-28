"""Audited financial & econometric variable construction library.

Heavy rolling/panel computations live here (using pandas/numpy) instead of
asking the model to hand-code loops inside the restricted Monty sandbox.
Each constructed variable returns a clean (date, value) Series handle ready for
downstream regression, event study, or plotting.
"""
from __future__ import annotations

import numpy as np
import pandas as pd


SUPPORTED_VARIABLES = (
    "amihud_illiq",
    "turnover",
    "realized_vol",
    "hl_spread_proxy",      # 旧名，等价于 range_vol_proxy（是波动代理，不是价差）
    "range_vol_proxy",
    "cs_spread",
    "ar_spread",
    "zero_return_days",
    "log_return",
    "volume_ratio",
    "size_ln_mv",
    "bm_ratio",
    "cf_constraint_sa",
)

_CS_DENOM = 3.0 - 2.0 * np.sqrt(2.0)


def _winsorize(s: pd.Series, pct: float = 0.01) -> pd.Series:
    if pct <= 0 or s.dropna().size < 20:
        return s
    lo, hi = float(s.quantile(pct)), float(s.quantile(1.0 - pct))
    return s.clip(lower=lo, upper=hi)


def _col(df: pd.DataFrame, name: str) -> pd.Series:
    return pd.to_numeric(df[name], errors="coerce")


def _corwin_schultz(high: pd.Series, low: pd.Series) -> pd.Series:
    """Corwin–Schultz (2012) daily spread estimate from 2-day high/low ranges.

    beta  = ln(H_t/L_t)^2 + ln(H_{t-1}/L_{t-1})^2
    gamma = ln(max(H_t,H_{t-1}) / min(L_t,L_{t-1}))^2
    alpha = (sqrt(2*beta) - sqrt(beta)) / (3-2*sqrt(2)) - sqrt(gamma / (3-2*sqrt(2)))
    S     = 2*(exp(alpha)-1)/(1+exp(alpha))
    Negative estimates are set to zero (the estimator is downward biased when prices trend).
    """
    h, l = high.where(high > 0), low.where(low > 0)
    hl = np.log(h / l)
    beta = hl.pow(2) + hl.shift(1).pow(2)
    gamma = np.log(h.combine(h.shift(1), np.maximum) / l.combine(l.shift(1), np.minimum)).pow(2)
    alpha = (np.sqrt(2 * beta) - np.sqrt(beta)) / _CS_DENOM - np.sqrt(gamma / _CS_DENOM)
    s = 2.0 * (np.exp(alpha) - 1.0) / (1.0 + np.exp(alpha))
    return s.clip(lower=0.0)


def _abdi_ranaldo(close: pd.Series, high: pd.Series, low: pd.Series) -> pd.Series:
    """Abdi–Ranaldo (2017) two-day spread estimate from close, high, low.

    eta_t = (ln H_t + ln L_t)/2 ; s_t = sqrt(max(4*(c_t - eta_t)*(c_t - eta_{t+1}), 0))
    The estimate for day t needs day t+1's high/low, so the series is shifted one day
    forward to keep it point-in-time (value at date d is known at d's close).
    """
    c = np.log(close.where(close > 0))
    eta = (np.log(high.where(high > 0)) + np.log(low.where(low > 0))) / 2.0
    prod = 4.0 * (c - eta) * (c - eta.shift(-1))
    two_day = np.sqrt(prod.clip(lower=0.0))
    return two_day.shift(1)


def build_variable(
    frame: pd.DataFrame,
    variable: str,
    *,
    window: int = 20,
    winsorize: bool = True,
) -> tuple[pd.DataFrame, dict]:
    """Compute one audited financial variable from a Series frame.

    Returns (out_frame[date, value], metadata_dict).
    Raises ValueError with explicit missing-field diagnostics when inputs lack
    required columns.
    """
    if variable not in SUPPORTED_VARIABLES:
        raise ValueError(f"不支持的变量 {variable!r}。可选：{', '.join(SUPPORTED_VARIABLES)}")
    w = int(window)
    if not 2 <= w <= 252:
        raise ValueError("window 必须在 2 至 252 个交易日之间")

    df = frame.copy()
    df["value"] = pd.to_numeric(df["value"], errors="coerce")
    ret = df["value"].pct_change()
    cols = set(df.columns)
    caveats: list[str] = []

    if variable == "amihud_illiq":
        if "amount" in cols and df["amount"].notna().sum() >= w:
            dollar_vol = pd.to_numeric(df["amount"], errors="coerce")
            basis = "使用成交额（amount）计算 |r_t| / amount_t"
            degraded = False
        elif "volume" in cols and df["volume"].notna().sum() >= w:
            dollar_vol = pd.to_numeric(df["volume"], errors="coerce") * df["value"]
            basis = "缺少成交额 amount，退化使用 close × volume 近似成交额计算 |r_t| / (close×volume)"
            caveats.append("未获得真实成交额，以收盘价×成交量近似；跨品种横向比较需谨慎")
            degraded = True
        else:
            raise ValueError(
                "构造 amihud_illiq 缺少成交额（amount）或成交量（volume）字段；"
                f"当前序列仅有列：{sorted(cols)}。请使用个股日线（stock:600519.SH）或带成交量的指数日线。"
            )
        # Scale must match the magnitude of dollar volume: an index's amount is ~1e11,
        # so a fixed 1e8 scaling yields ~1e-5 and the printed series is all zeros.
        med = float(dollar_vol.replace(0, np.nan).median() or np.nan)
        if not np.isfinite(med) or med <= 0:
            raise ValueError("amihud_illiq：成交额中位数无效，无法确定缩放量纲")
        scale = 1e8 if med < 1e10 else 1e12
        exp = 8 if scale == 1e8 else 12
        daily_illiq = (ret.abs() / dollar_vol.replace(0, np.nan)) * scale
        val = daily_illiq.rolling(w, min_periods=max(5, w // 2)).mean()
        if float(val.abs().max(skipna=True) or 0.0) < 1e-4:
            raise ValueError(
                f"amihud_illiq 量纲不匹配：成交额中位数 {med:.3g}，缩放 1e{exp} 后最大值仍 < 1e-4，"
                "疑似指数与个股混用或成交额字段单位异常；已拒绝返回一列 0。"
            )
        if winsorize:
            val = _winsorize(val, 0.01)
            caveats.append("已做 1%/99% 缩尾处理以缓解右偏极值")
        caveats.append(f"按成交额中位数自动定标：×1e{exp}；不同量级样本之间不可直接比较水平值")
        meta = {"label": f"Amihud非流动性({w}日)", "unit": f"×1e-{exp}", "formula": f"{basis} × 1e{exp}",
                "caveats": caveats, "scale_applied": scale, "degraded": degraded,
                "median_dollar_volume": med}

    elif variable == "turnover":
        if "turnover" not in cols or df["turnover"].notna().sum() < 5:
            raise ValueError(
                "构造 turnover 缺少换手率（turnover）字段；"
                f"当前序列仅有列：{sorted(cols)}。A股个股日线（stock:XXXXXX.SH/SZ）包含该字段，宽基指数通常不含。"
            )
        raw_t = pd.to_numeric(df["turnover"], errors="coerce")
        val = raw_t.rolling(w, min_periods=max(3, w // 2)).mean() if w > 2 else raw_t
        meta = {"label": f"换手率({w}日均值)", "unit": "%", "formula": f"{w}日滚动平均换手率", "caveats": caveats}

    elif variable == "realized_vol":
        log_r = np.log(df["value"] / df["value"].shift(1))
        val = log_r.rolling(w, min_periods=max(5, w // 2)).std(ddof=1) * np.sqrt(252.0) * 100.0
        caveats.append("基于日度对数收益率滚动标准差年化，属于日频已实现波动率代理（非高频 5 分钟 RV）")
        meta = {"label": f"年化波动率({w}日)", "unit": "%", "formula": f"std(ln(P_t/P_{{t-1}}), {w}) × √252 × 100", "caveats": caveats}

    elif variable in ("hl_spread_proxy", "range_vol_proxy"):
        if {"high", "low"}.issubset(cols) and df["high"].notna().sum() >= 5:
            hi = pd.to_numeric(df["high"], errors="coerce")
            lo = pd.to_numeric(df["low"], errors="coerce")
            mid = (hi + lo) / 2.0
            raw_sp = ((hi - lo) / mid.replace(0, np.nan)) * 100.0
            val = raw_sp.rolling(w, min_periods=max(3, w // 2)).mean()
            basis = f"{w}日滚动均值 (high - low) / ((high + low)/2) × 100"
        elif "amplitude" in cols and df["amplitude"].notna().sum() >= 5:
            val = pd.to_numeric(df["amplitude"], errors="coerce").rolling(w, min_periods=max(3, w // 2)).mean()
            basis = f"{w}日滚动平均振幅（amplitude）"
        else:
            raise ValueError(
                f"构造 {variable} 缺少 high/low 或 amplitude 字段；当前仅有列：{sorted(cols)}。"
            )
        caveats.append("这是高低价振幅，混含买卖价差与日内波动，属波动代理，不是价差；价差请用 cs_spread 或 ar_spread")
        meta = {"label": f"日内振幅波动代理({w}日)", "unit": "%", "formula": basis, "caveats": caveats,
                "is_spread": False}

    elif variable == "cs_spread":
        if not {"high", "low"}.issubset(cols) or df["high"].notna().sum() < w:
            raise ValueError(
                "构造 cs_spread 需要 high 与 low 字段；"
                f"当前序列仅有列：{sorted(cols)}。"
            )
        daily = _corwin_schultz(_col(df, "high"), _col(df, "low"))
        val = daily.rolling(w, min_periods=max(5, w // 2)).mean() * 100.0
        caveats.append("Corwin–Schultz (2012) 两日高低价估计量；负估计已截为 0，价格单边趋势时向下偏")
        caveats.append("日频价差代理，不能替代日内有效价差；与波动率高度相关时需同时控制波动")
        meta = {"label": f"CS价差估计({w}日)", "unit": "%", "formula": "Corwin–Schultz(2012) 两日估计量，滚动均值 ×100",
                "caveats": caveats, "is_spread": True}

    elif variable == "ar_spread":
        if not {"high", "low"}.issubset(cols) or df["high"].notna().sum() < w:
            raise ValueError(
                "构造 ar_spread 需要 high 与 low 字段；"
                f"当前序列仅有列：{sorted(cols)}。"
            )
        daily = _abdi_ranaldo(df["value"], _col(df, "high"), _col(df, "low"))
        val = daily.rolling(w, min_periods=max(5, w // 2)).mean() * 100.0
        caveats.append("Abdi–Ranaldo (2017) 两日估计量：sqrt(max(4(c_t−η_t)(c_t−η_{t+1}),0))；η 为高低价对数均值")
        caveats.append("需 t+1 日高低价，已右移一日使取值时点对齐；负值截为 0")
        meta = {"label": f"AR价差估计({w}日)", "unit": "%", "formula": "Abdi–Ranaldo(2017) 两日估计量，滚动均值 ×100",
                "caveats": caveats, "is_spread": True}

    elif variable == "zero_return_days":
        r = df["value"].pct_change()
        z = (r.abs() < 1e-6).astype(float).where(r.notna())
        val = z.rolling(w, min_periods=max(5, w // 2)).mean() * 100.0
        caveats.append("Lesmond–Ogden–Trzcinka (1999) 零收益天数占比，交易成本型流动性代理；仅需收盘价")
        meta = {"label": f"零收益天数占比({w}日)", "unit": "%", "formula": f"share(|r_t| < 1e-6, {w}) × 100",
                "caveats": caveats}

    elif variable == "log_return":
        val = np.log(df["value"] / df["value"].shift(1)) * 100.0
        meta = {"label": "日度对数收益率", "unit": "%", "formula": "ln(P_t / P_{t-1}) × 100", "caveats": caveats}

    elif variable == "volume_ratio":
        if "volume" not in cols or df["volume"].notna().sum() < w:
            raise ValueError(f"构造 volume_ratio 缺少 volume 字段或有效样本不足 {w} 期；当前列：{sorted(cols)}。")
        vol = pd.to_numeric(df["volume"], errors="coerce")
        ma = vol.rolling(w, min_periods=max(5, w // 2)).mean()
        val = vol / ma.replace(0, np.nan)
        caveats.append("量比是相对成交量（活跃度），不是流动性；暴涨后必然回落至 1 以下，属均值回归")
        meta = {"label": f"量比({w}日)", "unit": "倍", "formula": f"volume_t / mean(volume, {w})", "caveats": caveats}

    elif variable == "size_ln_mv":
        if "market_cap" not in cols:
            raise ValueError(f"构造 size_ln_mv 需要 market_cap 字段（当前列：{sorted(cols)}）。")
        val = np.log(pd.to_numeric(df["market_cap"], errors="coerce").where(lambda x: x > 0))
        meta = {"label": "规模 ln(MV)", "unit": "ln", "formula": "ln(market_cap)", "caveats": ["实证回归请滞后一期防前视偏差"]}

    elif variable == "bm_ratio":
        if not {"book_equity", "market_cap"}.issubset(cols):
            raise ValueError(f"构造 bm_ratio 需要 book_equity 与 market_cap 字段（当前列：{sorted(cols)}）。")
        be = pd.to_numeric(df["book_equity"], errors="coerce")
        mv = pd.to_numeric(df["market_cap"], errors="coerce").replace(0, np.nan)
        val = be / mv
        meta = {"label": "账面市值比 BM", "unit": "比值", "formula": "book_equity / market_cap", "caveats": ["须按财报实际发布日对齐而非会计期末"]}

    else:  # cf_constraint_sa
        if not {"total_assets", "firm_age"}.issubset(cols):
            raise ValueError(f"构造 cf_constraint_sa（Hadlock-Pierce SA 指数）需要 total_assets 与 firm_age 字段（当前列：{sorted(cols)}）。")
        size = np.log(pd.to_numeric(df["total_assets"], errors="coerce").where(lambda x: x > 0))
        age = pd.to_numeric(df["firm_age"], errors="coerce")
        val = -0.737 * size + 0.043 * (size ** 2) - 0.040 * age
        meta = {"label": "SA 融资约束指数", "unit": "指数", "formula": "-0.737*Size + 0.043*Size^2 - 0.040*Age", "caveats": caveats}

    out = pd.DataFrame({"date": df["date"].astype(str), "value": pd.to_numeric(val, errors="coerce")})
    out = out.replace([np.inf, -np.inf], np.nan).dropna(subset=["date", "value"]).reset_index(drop=True)
    if out.empty:
        raise ValueError(f"变量 {variable} 计算后无有效观测值（可能样本期短于窗口 {w}）")
    meta["window"] = w
    meta["valid_rows"] = int(len(out))
    return out, meta
