"""Daily Mode visual & multi-model quantitative insight engine.

Contrasts with Deep Research (Proposal) by delivering:
- Direct, crystal-clear conclusions first (3-5 plain-language bullets backed by exact engine numbers)
- One rich 4-panel dashboard chart per question
- Three flagship capabilities:
  1. Market Overview ("今天股市如何"): core indices, market fund flow, volume/turnover ratio,
     20D annualized volatility, Beta vs CSI 300, and K-Means market regime.
  2. Stock Diagnosis ("问个股"): stock vs belonging industry trend + market benchmark,
     CAPM OLS (HAC SE) Alpha & Beta, 2-factor market+industry decomposition, and ML trend check.
  3. Universal Smart Series Forecast ("房价[默认全国] / 衣服价格波动 / 国债收益率 / CPI / 商品等"):
     OLS trend + FFT/ACF periodicity & seasonality + K-Means clustering + 5-model walk-forward
     comparison & forecast (OLS, ARMA/ARIMA, Decision Tree, Random Forest, RBF-SVR).
"""
from __future__ import annotations

import datetime as dt
import json
import math
import os
import re
import threading
import uuid
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import statsmodels.api as sm

from . import daily_ml, symbols
from .agent.market_prices import daily_prices
from .datahub import catalog, fetchers, planner
from .datahub.catalog import BY_KEY
from .datahub.cn_extra import MAIN_CITIES, UNCOVERED_CITIES
from .datahub.hub import fetch_variable

_DAILY_PLOT_LOCK = threading.Lock()

# 70-city NBS list for automatic city extraction when user specifies a city; defaults to 全国 otherwise
NBS_70_CITIES = (
    "北京", "天津", "石家庄", "太原", "呼和浩特", "沈阳", "大连", "长春", "哈尔滨",
    "上海", "南京", "无锡", "徐州", "杭州", "宁波", "温州", "金华", "合肥", "蚌埠", "安庆",
    "福州", "厦门", "泉州", "南昌", "九江", "赣州", "济南", "青岛", "烟台", "济宁",
    "郑州", "洛阳", "平顶山", "武汉", "宜昌", "襄阳", "长沙", "岳阳", "常德",
    "广州", "深圳", "韶关", "湛江", "惠州", "南宁", "桂林", "北海", "海口", "三亚",
    "重庆", "成都", "泸州", "南充", "贵阳", "遵义", "昆明", "大理",
    "西安", "兰州", "西宁", "银川", "乌鲁木齐", "唐山", "秦皇岛", "包头", "丹东", "锦州", "吉林", "牡丹江", "扬州",
)

CORE_INDICES = (
    ("sh000001", "000001.SH", "上证指数"),
    ("sz399001", "399001.SZ", "深证成指"),
    ("sh000300", "000300.SH", "沪深300"),
    ("sz399006", "399006.SZ", "创业板指"),
    ("sh000905", "000905.SH", "中证500"),
    ("sh000688", "000688.SH", "科创50"),
)

# Map Shenwan industry codes to common EastMoney industry board names
SW_TO_EM_BOARD = {
    "801770.SW": "通信设备",
    "801080.SW": "半导体",
    "801750.SW": "软件开发",
    "801730.SW": "电池",
    "801780.SW": "银行",
    "801790.SW": "证券",
    "801120.SW": "酿酒行业",
    "801150.SW": "化学制药",
    "801880.SW": "汽车整车",
    "801180.SW": "房地产开发",
}


def _r(x: Any, nd: int = 4) -> float | None:
    if x is None:
        return None
    try:
        f = float(x)
    except (TypeError, ValueError):
        return None
    return None if (math.isnan(f) or math.isinf(f)) else round(f, nd)


def _setup_mpl():
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    plt.rcParams["font.sans-serif"] = ["Microsoft YaHei", "SimHei", "Noto Sans CJK SC", "DejaVu Sans"]
    plt.rcParams["axes.unicode_minus"] = False
    return plt


def _style_ax(ax):
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    ax.grid(alpha=0.22, linestyle="--", linewidth=0.7)
    ax.tick_params(labelsize=8.5)


def _make_run_dir(project_root: Path, run_dir: Path | None = None) -> tuple[str, Path]:
    if run_dir is not None:
        (run_dir / "figures").mkdir(parents=True, exist_ok=True)
        return run_dir.name, run_dir
    rid = "daily_" + dt.datetime.now().strftime("%Y%m%d_%H%M%S") + "_" + uuid.uuid4().hex[:6]
    out = Path(project_root) / "hub_runs" / rid
    (out / "figures").mkdir(parents=True, exist_ok=True)
    return rid, out


def _effective_offline(offline: bool) -> bool:
    return bool(offline or os.environ.get("ECON_AGENT_NO_NETWORK"))


# ---------------------------------------------------------------------------
# Intent Detection for Direct Daily Mode Routing
# ---------------------------------------------------------------------------

_MARKET_OVERVIEW_RE = re.compile(
    r"(?:今天|今日|最近|近期|当前|现在|目前|本周|天)?\s*(?:A股|股市|大盘|盘面|沪深股市|市场行情|股票市场)\s*(?:如何|怎么样|怎么走|表现|情况|走势|概览|复盘|好不好|行不行)"
    r"|(?:大盘|股市|盘面|市场)\s*(?:资金流向|主力资金|成交量|热度|全景)"
    r"|^今天股市|^今日大盘|^今天盘面|^今日盘面|^天盘面|^股市如何|^大盘怎么样|^盘面怎么样",
    re.I,
)

_SECTOR_QUERY_RE = re.compile(
    r"跑赢|跑输|超额收益|强于大盘|弱于大盘|行业|板块|申万|alpha|阿尔法|beta|贝塔|走势|如何|怎么样|表现|预测",
    re.I,
)

_FORECAST_OR_ML_RE = re.compile(
    r"预测|未来|接下来|往后|机器学习|随机森林|决策树|支持向量机|\bSVM\b|\bSVR\b|聚类|\bK-?Means\b|\bARMA\b|\bARIMA\b|时间序列|周期性|趋势性|季节性|走势回归",
    re.I,
)

_CLOTHING_RE = re.compile(r"衣服|衣着|服装|服饰|穿衣", re.I)
_HOUSING_RE = re.compile(r"房价|住宅价格|商品房价格|楼市价格|新房价格|二手房价格", re.I)


def classify_daily_intent(
    message: str,
    *,
    parsed: dict | None = None,
    active_case_id: str | None = None,
) -> str | None:
    """Return 'market' | 'stock' | 'series' if DailyInsightEngine should handle this daily turn, else None.

    Carefully preserves legacy v0.7.2/v0.2 contracts:
    - Single-day stock event attribution with explicit event_date (e.g. '中际旭创 2026-12-18 跌了多少？') -> None (legacy case engine)
    - Policy event checks / FOMC event windows (e.g. '2026年12月美联储降息对中国10年期国债的影响') -> None (legacy event verifier)
    - Pure conceptual explanations ('为什么降息了债券价格反而跌了？') or hypothetical scenarios ('假如美联储降息25bp') -> None
    - Two-variable relation checks ('中国房价跟M2有关系吗？') -> None (legacy relation planner)
    - Government document searches -> None
    """
    q = str(message or "").strip()
    if not q:
        return None
    if re.search(planner.EXPLAIN_RE, q) or re.search(r"假如|假设|倘若|情景分析", q):
        return None
    if re.search(planner.DOC_RE, q):
        return None
    # Factor, option-IV and city series are served by the data hub, not the stock engine
    if re.search(r"隐含波动率|隐波|(?:规模|市值|价值|动量|大小盘)因子|SMB|HML", q, re.I):
        return None
    if re.search(r"GDP|生产总值", q, re.I) and any(c in q for c in (*MAIN_CITIES, *UNCOVERED_CITIES)):
        return None
    # Policy event turns belong to the verified event pipeline
    subj, _ = planner.parse_subject(q)
    if subj and not _FORECAST_OR_ML_RE.search(q):
        return None

    # 1. Today's stock market overview
    if _MARKET_OVERVIEW_RE.search(q) and not (parsed and parsed.get("stock")):
        return "market"

    # 2. Daily stock diagnosis (industry trend + market Alpha/Beta) when NO specific single-day event_date is asked
    stock_info = (parsed or {}).get("stock") or symbols.resolve_from_text(q).get("stock")
    has_event_date = bool((parsed or {}).get("event_date") or re.search(r"20\d{2}[-/年]\d{1,2}[-/月]\d{1,2}", q))
    if stock_info and not has_event_date and not active_case_id:
        # If user asks about a stock in general (trend, industry, alpha, beta, forecast, or "茅台怎么样")
        if not re.search(r"今天跌了多少|昨日跌了多少", q) or re.search(r"行业|alpha|阿尔法|beta|贝塔|走势|如何|怎么样|预测|分析|看看", q, re.I):
            return "stock"

    # 2.5 Industry / sector vs market diagnosis (e.g. "通信行业跑赢大盘了吗", "半导体板块走势和alpha")
    sector_hits = symbols.resolve_sectors_from_text(q)
    if sector_hits and not stock_info and not has_event_date and _SECTOR_QUERY_RE.search(q):
        # Do not hijack general macro / clothing / housing questions unless sector comparison or '行业/板块/申万/跑赢' is asked
        if re.search(r"行业|板块|申万|跑赢|跑输|超额|大盘|沪深300|上证|指数|alpha|beta", q, re.I):
            return "sector"

    # 3. Housing price (default national unless a city is specified), except 2-variable relation questions
    if _HOUSING_RE.search(q):
        if re.search(planner.RELATION_RE, q):
            return None
        return "series"

    # 4. Clothing price volatility
    if _CLOTHING_RE.search(q):
        return "series"

    # 5. Explicit forecast / ML / periodicity / trend regression on bonds, macro, commodities, FX
    if _FORECAST_OR_ML_RE.search(q) and not stock_info:
        # Check if we can match a series topic
        if resolve_series_topic(q) is not None:
            return "series"

    return None


# ---------------------------------------------------------------------------
# 1. Market Overview ("今天股市如何")
# ---------------------------------------------------------------------------

def _fetch_index_ohlcv(sina_code: str, std_code: str, start: str, end: str, *, offline: bool,
                       project_root: Path) -> tuple[pd.DataFrame | None, str]:
    if offline:
        # Check bundled offline snapshots for CSI300 & CSI500
        if std_code == "000905.SH" and (project_root / "examples" / "CSI500.csv").is_file():
            fr = pd.read_csv(project_root / "examples" / "CSI500.csv")
            fr = fr.rename(columns={"value": "close"})
            fr = fr[fr["date"] >= start].tail(120).reset_index(drop=True)
            if not fr.empty:
                return fr, "本地快照 (examples/CSI500.csv)"
        if std_code == "000300.SH":
            snap_p = project_root / "snapshots" / "snap_2a4c7809538a" / "data.parquet"
            if snap_p.is_file():
                fr = pd.read_parquet(snap_p).reset_index()
                if "date" not in fr.columns:
                    fr = fr.rename(columns={fr.columns[0]: "date"})
                fr["date"] = pd.to_datetime(fr["date"]).dt.strftime("%Y-%m-%d")
                fr = fr.sort_values("date").tail(120).reset_index(drop=True)
                return fr, "本地快照 (snap_2a4c7809538a)"
        return None, "离线无快照"

    # Live: try akshare index_zh_daily_sina first to preserve volume + high/low
    try:
        ak = fetchers._ak()
        fn = getattr(ak, "index_zh_daily_sina", None) or getattr(ak, "stock_zh_index_daily", None)
        if fn is not None:
            raw = fn(symbol=sina_code)
            if raw is not None and not raw.empty:
                out = pd.DataFrame({
                    "date": pd.to_datetime(raw["date"], errors="coerce").dt.strftime("%Y-%m-%d"),
                    "close": pd.to_numeric(raw["close"], errors="coerce"),
                })
                for col in ("open", "high", "low", "volume"):
                    if col in raw.columns:
                        out[col] = pd.to_numeric(raw[col], errors="coerce")
                out = out.dropna(subset=["date", "close"])
                out = out[(out["date"] >= start) & (out["date"] <= end)].sort_values("date").reset_index(drop=True)
                if len(out) >= 15:
                    return out, "新浪财经指数日线 (含成交量)"
    except Exception:
        pass

    # Fallback: daily_prices (OpenBB / AKShare)
    try:
        fr, trace = daily_prices(std_code, "index", start, end, "auto")
        if fr is not None and not fr.empty:
            out = fr.rename(columns={"value": "close"}).copy()
            return out, f"{trace.get('provider', 'auto')} 指数日线"
    except Exception:
        pass
    return None, "未取得行情"


def _fetch_market_fund_flow(*, offline: bool) -> pd.DataFrame | None:
    if offline:
        return None
    try:
        ak = fetchers._ak()
        raw = ak.stock_fund_flow_market_em()
        if raw is None or raw.empty:
            return None
        out = pd.DataFrame({
            "date": pd.to_datetime(raw["日期"], errors="coerce").dt.strftime("%Y-%m-%d"),
            "main_net_yi": pd.to_numeric(raw["主力净流入-净额"], errors="coerce") / 1e8,
            "main_ratio_pct": pd.to_numeric(raw["主力净流入-净占比"], errors="coerce"),
            "super_net_yi": pd.to_numeric(raw["超大单净流入-净额"], errors="coerce") / 1e8,
            "large_net_yi": pd.to_numeric(raw["大单净流入-净额"], errors="coerce") / 1e8,
            "medium_net_yi": pd.to_numeric(raw.get("中单净流入-净额"), errors="coerce") / 1e8 if "中单净流入-净额" in raw.columns else np.nan,
            "small_net_yi": pd.to_numeric(raw.get("小单净流入-净额"), errors="coerce") / 1e8 if "小单净流入-净额" in raw.columns else np.nan,
        }).dropna(subset=["date", "main_net_yi"]).sort_values("date").reset_index(drop=True)
        return out if not out.empty else None
    except Exception:
        return None


def resolve_sector_spec(sector_or_code: str) -> dict[str, str]:
    """Resolve an industry name, alias, Shenwan code, or EastMoney board name into {sw_code, name, em_board}."""
    raw = str(sector_or_code or "").strip()
    norm = raw.upper()
    if re.fullmatch(r"801\d{3}(?:\.SW)?", norm):
        sw = norm if norm.endswith(".SW") else f"{norm}.SW"
        meta = symbols.INDUSTRY_INDICES.get(sw, {})
        return {"sw_code": sw, "name": meta.get("name", sw), "em_board": meta.get("em_board", "")}
    hits = symbols.resolve_sectors_from_text(raw)
    if hits:
        h = hits[0]
        return {"sw_code": h["instrument"], "name": h["name"], "em_board": h.get("em_board", "")}
    clean = re.sub(r"(?:申万|中证|东财|东方财富|行业指数|板块指数|行业|板块|概念)$", "", raw).strip() or raw
    return {"sw_code": "", "name": raw, "em_board": clean}


def fetch_sector_series(
    sector_or_code: str,
    start: str,
    end: str,
    *,
    offline: bool = False,
    project_root: Path,
) -> tuple[pd.DataFrame | None, str]:
    """Fetch daily OHLCV for an industry/sector index (Shenwan 801xxx.SW + EastMoney board dual fallback)."""
    spec = resolve_sector_spec(sector_or_code)
    sw_code = spec["sw_code"]
    em_board = spec["em_board"]

    if offline:
        if sw_code == "801770.SW":
            snap_p = project_root / "snapshots" / "snap_5c219a2b2d9e" / "data.parquet"
            if snap_p.is_file():
                fr = pd.read_parquet(snap_p).reset_index()
                if "date" not in fr.columns:
                    fr = fr.rename(columns={fr.columns[0]: "date"})
                fr["date"] = pd.to_datetime(fr["date"]).dt.strftime("%Y-%m-%d")
                fr = fr[(fr["date"] >= start) & (fr["date"] <= end)].sort_values("date").reset_index(drop=True)
                if not fr.empty:
                    return fr, "本地快照 (申万通信 snap_5c219a2b2d9e)"
        return None, "离线无该行业指数快照"

    ak = None
    try:
        ak = fetchers._ak()
    except Exception:
        return None, "AKShare 未就绪"

    explicit_sw = str(sector_or_code).strip().upper().endswith(".SW") or str(sector_or_code).strip().lower().startswith("sw801")

    def _try_sw() -> tuple[pd.DataFrame | None, str]:
        if not sw_code or not hasattr(ak, "index_hist_sw"):
            return None, ""
        try:
            raw = ak.index_hist_sw(symbol=sw_code[:6], period="day")
            if raw is not None and not raw.empty:
                out = pd.DataFrame({
                    "date": pd.to_datetime(raw["日期"], errors="coerce").dt.strftime("%Y-%m-%d"),
                    "close": pd.to_numeric(raw["收盘"], errors="coerce"),
                })
                for cn, en in (("开盘", "open"), ("最高", "high"), ("最低", "low"), ("成交量", "volume")):
                    if cn in raw.columns:
                        out[en] = pd.to_numeric(raw[cn], errors="coerce")
                out = out.dropna(subset=["date", "close"])
                out = out[(out["date"] >= start) & (out["date"] <= end)].sort_values("date").reset_index(drop=True)
                if len(out) >= 10:
                    return out, f"申万一级行业指数 ({sw_code})"
        except Exception:
            pass
        return None, ""

    def _try_em() -> tuple[pd.DataFrame | None, str]:
        cands = [c for c in dict.fromkeys([em_board, str(sector_or_code).strip(), re.sub(r"(?:行业|板块)$", "", str(sector_or_code).strip())]) if c]
        for bname in cands:
            for fn_name, tag in (("stock_board_industry_hist_em", "东方财富行业板块指数"),
                                 ("stock_board_concept_hist_em", "东方财富概念板块指数")):
                fn = getattr(ak, fn_name, None)
                if fn is None:
                    continue
                try:
                    raw = fn(symbol=bname, start_date=start.replace("-", ""), end_date=end.replace("-", ""),
                             period="日k", adjust="qfq")
                    if raw is not None and not raw.empty:
                        out = pd.DataFrame({
                            "date": pd.to_datetime(raw["日期"], errors="coerce").dt.strftime("%Y-%m-%d"),
                            "close": pd.to_numeric(raw["收盘"], errors="coerce"),
                        })
                        for cn, en in (("开盘", "open"), ("最高", "high"), ("最低", "low"), ("成交量", "volume")):
                            if cn in raw.columns:
                                out[en] = pd.to_numeric(raw[cn], errors="coerce")
                        out = out.dropna(subset=["date", "close"])
                        out = out[(out["date"] >= start) & (out["date"] <= end)].sort_values("date").reset_index(drop=True)
                        if len(out) >= 10:
                            return out, f"{tag} ({bname})"
                except Exception:
                    continue
        return None, ""

    steps = (_try_sw, _try_em) if explicit_sw else (_try_em, _try_sw)
    for step in steps:
        fr, src = step()
        if fr is not None and not fr.empty:
            return fr, src
    return None, "申万与东方财富行业接口均未返回该板块数据"


def _evaluate_sector_vs_market(
    sec_name: str,
    sec_df: pd.DataFrame,
    sec_src: str,
    bench_name: str,
    bench_df: pd.DataFrame,
    sh_df: pd.DataFrame | None = None,
) -> dict[str, Any] | None:
    s_close = sec_df.set_index("date")["close"].astype(float)
    b_close = bench_df.set_index("date")["close"].astype(float)
    common = s_close.index.intersection(b_close.index)
    if len(common) < 12:
        return None
    s_c = s_close.loc[common]
    b_c = b_close.loc[common]
    r_s = (s_c.pct_change() * 100.0).dropna()
    r_b = (b_c.pct_change() * 100.0).reindex(r_s.index).dropna()
    common_r = r_s.index.intersection(r_b.index)
    if len(common_r) < 10:
        return None
    r_s, r_b = r_s.loc[common_r], r_b.loc[common_r]

    last_dt = str(common[-1])
    ret_1d = float(r_s.iloc[-1])
    bench_1d = float(r_b.iloc[-1])
    ex_1d_bench = ret_1d - bench_1d

    sh_1d = None
    ex_1d_sh = None
    if sh_df is not None and not sh_df.empty:
        sh_c = sh_df.set_index("date")["close"].astype(float)
        sh_r = sh_c.pct_change() * 100.0
        if last_dt in sh_r.index and pd.notna(sh_r.loc[last_dt]):
            sh_1d = float(sh_r.loc[last_dt])
            ex_1d_sh = ret_1d - sh_1d

    # Month-to-date return comparison
    cur_ym = last_dt[:7]
    prev_month_dates = [d for d in common if str(d)[:7] < cur_ym]
    mtd_sec, mtd_bench, ex_mtd = None, None, None
    if prev_month_dates:
        base_d = prev_month_dates[-1]
        mtd_sec = float((s_c.iloc[-1] / s_c.loc[base_d] - 1.0) * 100.0)
        mtd_bench = float((b_c.iloc[-1] / b_c.loc[base_d] - 1.0) * 100.0)
        ex_mtd = mtd_sec - mtd_bench

    win_sec = float((s_c.iloc[-1] / s_c.iloc[0] - 1.0) * 100.0)
    win_bench = float((b_c.iloc[-1] / b_c.iloc[0] - 1.0) * 100.0)
    ex_win = win_sec - win_bench
    vol_20 = float(r_s.tail(20).std(ddof=1) * math.sqrt(252)) if len(r_s) >= 5 else 0.0

    lags = max(1, min(6, int(4 * (len(r_s) / 100.0) ** (2 / 9))))
    fit = sm.OLS(r_s, sm.add_constant(r_b)).fit(cov_type="HAC", cov_kwds={"maxlags": lags})
    alpha_d = float(fit.params["const"])
    alpha_ann = alpha_d * 252.0
    alpha_p = float(fit.pvalues["const"])
    beta = float(fit.params.iloc[1])
    beta_p = float(fit.pvalues.iloc[1])

    return {
        "name": sec_name,
        "date": last_dt,
        "close": _r(float(s_c.iloc[-1]), 2),
        "ret_1d_pct": _r(ret_1d, 2),
        "bench_name": bench_name,
        "bench_1d_pct": _r(bench_1d, 2),
        "outperformed_today_vs_bench": bool(ex_1d_bench > 0),
        "excess_1d_vs_bench_pct": _r(ex_1d_bench, 2),
        "sh_1d_pct": _r(sh_1d, 2),
        "outperformed_today_vs_sh": bool(ex_1d_sh > 0) if ex_1d_sh is not None else None,
        "excess_1d_vs_sh_pct": _r(ex_1d_sh, 2),
        "mtd_month": cur_ym,
        "mtd_return_pct": _r(mtd_sec, 2),
        "mtd_bench_pct": _r(mtd_bench, 2),
        "excess_mtd_pct": _r(ex_mtd, 2),
        "ret_window_pct": _r(win_sec, 2),
        "bench_window_pct": _r(win_bench, 2),
        "excess_window_pct": _r(ex_win, 2),
        "vol_20d_ann_pct": _r(vol_20, 2),
        "alpha_daily_pct": _r(alpha_d, 4),
        "alpha_ann_pct": _r(alpha_ann, 2),
        "alpha_p_value": _r(alpha_p, 4),
        "beta": _r(beta, 3),
        "beta_p_value": _r(beta_p, 4),
        "r2": _r(float(fit.rsquared), 4),
        "n": int(len(r_s)),
        "source": sec_src,
    }


def run_market_overview(
    project_root: Path,
    *,
    offline: bool = False,
    days: int = 60,
    sectors: list[str] | None = None,
    today: dt.date | None = None,
    emit=None,
    run_dir: Path | None = None,
    fig_id: str = "f1",
) -> dict[str, Any]:
    """Fetch core A-share indices (+ optional industry sectors) + fund flow + volume + volatility + Beta."""
    say = emit or (lambda *_: None)
    eff_off = _effective_offline(offline)
    today = today or dt.date.today()
    rid, out_dir = _make_run_dir(project_root, run_dir)
    start = (pd.Timestamp(today) - pd.DateOffset(days=max(130, int(days * 2.4)))).strftime("%Y-%m-%d")
    end = today.isoformat()

    say("fetch", "running", "拉取核心宽基指数（点位、成交量、振幅）、大盘资金流向" + ("及指定行业指数" if sectors else ""))
    frames: dict[str, pd.DataFrame] = {}
    sources: dict[str, str] = {}
    for sina_code, std_code, name in CORE_INDICES:
        fr, src = _fetch_index_ohlcv(sina_code, std_code, start, end, offline=eff_off, project_root=project_root)
        if fr is not None and len(fr) >= 15:
            frames[name] = fr.tail(max(days, 60)).reset_index(drop=True)
            sources[name] = src

    if not frames:
        msg = (
            "### ⚠️ 暂未获取到股市大盘数据\n\n"
            + ("当前处于**离线模式**且未找到指数快照。请点击页面顶部 **「🌐 联网取数」** 后再问「今天股市如何」。"
               if eff_off else "联网指数行情接口暂时超时，请稍后重试或检查本机网络连接。")
        )
        return {"ok": False, "status": "unavailable", "run_id": rid, "markdown": msg}

    fund_df = _fetch_market_fund_flow(offline=eff_off)

    # Benchmark for Beta: prefer 沪深300, else 上证指数, else first available
    bench_name = "沪深300" if "沪深300" in frames else ("上证指数" if "上证指数" in frames else next(iter(frames)))
    bench_df = frames[bench_name].copy()
    bench_ret = bench_df.set_index("date")["close"].pct_change() * 100.0

    # Optional sector comparisons requested in the same prompt (e.g. "今天盘面怎么样，通信行业跑赢大盘了吗")
    sector_comparisons: list[dict[str, Any]] = []
    sector_frames: dict[str, pd.DataFrame] = {}
    for sec_q in dict.fromkeys(sectors or []):
        spec = resolve_sector_spec(sec_q)
        s_fr, s_src = fetch_sector_series(spec["sw_code"] or spec["em_board"] or sec_q, start, end,
                                          offline=eff_off, project_root=project_root)
        if s_fr is not None and len(s_fr) >= 15:
            s_fr_clip = s_fr.tail(max(days, 60)).reset_index(drop=True)
            ev = _evaluate_sector_vs_market(
                spec["name"], s_fr_clip, s_src, bench_name, bench_df, frames.get("上证指数")
            )
            if ev is not None:
                sector_comparisons.append(ev)
                sector_frames[spec["name"]] = s_fr_clip
                sources[spec["name"]] = s_src

    say("analyze", "running", f"计算各指数相对{bench_name}的 Beta、20日年化波动率、量比与市场状态聚类")
    index_metrics = []
    for _, _, name in CORE_INDICES:
        if name not in frames:
            continue
        df = frames[name].copy()
        s_close = df.set_index("date")["close"].astype(float)
        ret = s_close.pct_change() * 100.0
        last_close = float(s_close.iloc[-1])
        last_date = str(s_close.index[-1])
        ret_1d = float(ret.iloc[-1]) if len(ret) >= 2 and pd.notna(ret.iloc[-1]) else 0.0
        ret_win = float((s_close.iloc[-1] / s_close.iloc[0] - 1.0) * 100.0)
        vol_20 = float(ret.dropna().tail(20).std(ddof=1) * math.sqrt(252)) if len(ret.dropna()) >= 5 else 0.0

        # Amplitude & volume ratio
        amp_1d = None
        if {"high", "low"} <= set(df.columns) and len(df) >= 2:
            hi, lo, prev_c = df["high"].iloc[-1], df["low"].iloc[-1], df["close"].iloc[-2]
            if pd.notna(hi) and pd.notna(lo) and prev_c > 0:
                amp_1d = float((hi - lo) / prev_c * 100.0)
        vol_last = None
        vol_ratio = None
        if "volume" in df.columns and df["volume"].notna().sum() >= 5:
            v_ser = df["volume"].dropna()
            vol_last = float(v_ser.iloc[-1])
            ma20_v = float(v_ser.tail(21).iloc[:-1].mean()) if len(v_ser) > 5 else float(v_ser.mean())
            if ma20_v > 0:
                vol_ratio = float(vol_last / ma20_v)

        # Beta vs benchmark (OLS with HAC SE)
        beta_val, beta_p = (1.0, 0.0) if name == bench_name else (None, None)
        if name != bench_name:
            aligned = pd.concat([ret.rename("y"), bench_ret.rename("x")], axis=1).dropna()
            if len(aligned) >= 15 and aligned["x"].std() > 1e-9:
                fit = sm.OLS(aligned["y"], sm.add_constant(aligned["x"])).fit(
                    cov_type="HAC", cov_kwds={"maxlags": 4}
                )
                beta_val = float(fit.params["x"])
                beta_p = float(fit.pvalues["x"])

        index_metrics.append({
            "name": name,
            "date": last_date,
            "close": _r(last_close, 2),
            "ret_1d_pct": _r(ret_1d, 2),
            "ret_window_pct": _r(ret_win, 2),
            "vol_20d_ann_pct": _r(vol_20, 2),
            "amplitude_pct": _r(amp_1d, 2),
            "volume": _r(vol_last, 0),
            "volume_ratio_20d": _r(vol_ratio, 2),
            "beta": _r(beta_val, 3),
            "beta_p_value": _r(beta_p, 4),
            "source": sources[name],
        })

    # Regime clustering on benchmark
    regime = daily_ml.kmeans_regimes(bench_df["close"].to_numpy(dtype=float), bench_df["date"].tolist(), k=3)

    # Fund flow summary
    flow_summary = None
    if fund_df is not None and not fund_df.empty:
        last_f = fund_df.iloc[-1]
        flow_5d = float(fund_df["main_net_yi"].tail(5).sum())
        flow_summary = {
            "date": str(last_f["date"]),
            "main_net_yi": _r(last_f["main_net_yi"], 2),
            "main_ratio_pct": _r(last_f["main_ratio_pct"], 2),
            "super_net_yi": _r(last_f["super_net_yi"], 2),
            "large_net_yi": _r(last_f["large_net_yi"], 2),
            "medium_net_yi": _r(last_f.get("medium_net_yi"), 2),
            "small_net_yi": _r(last_f.get("small_net_yi"), 2),
            "main_5d_sum_yi": _r(flow_5d, 2),
        }

    # Plot 4-panel dashboard
    fig_rel = f"/api/hub/{rid}/figure/{fig_id}"
    fig_path = out_dir / "figures" / f"{fig_id}.png"
    with _DAILY_PLOT_LOCK:
        plt = _setup_mpl()
        fig, axes = plt.subplots(2, 2, figsize=(12.2, 8.2))
        palette = ["#1f4e79", "#d1495b", "#0b7583", "#e09f3e", "#6a4c93", "#2a9d8f"]

        # Panel 1: Normalized index trajectories (=100)
        ax1 = axes[0, 0]
        for idx_i, m in enumerate(index_metrics):
            df_i = frames[m["name"]]
            norm = df_i["close"].astype(float) / float(df_i["close"].iloc[0]) * 100.0
            ax1.plot(pd.to_datetime(df_i["date"]), norm, lw=1.6, color=palette[idx_i % len(palette)],
                     label=f"{m['name']} ({m['ret_window_pct']:+.1f}%)")
        for sc in sector_comparisons:
            df_s = sector_frames[sc["name"]]
            norm_s = df_s["close"].astype(float) / float(df_s["close"].iloc[0]) * 100.0
            ax1.plot(pd.to_datetime(df_s["date"]), norm_s, lw=2.4, ls="-", color="#c1121f",
                     label=f"★ {sc['name']} ({sc['ret_window_pct']:+.1f}%)")
        ax1.axhline(100, color="#888", ls=":", lw=0.9)
        ax1.set_title("① 核心指数" + ("与所问行业" if sector_comparisons else "") + "归一化走势（起点=100）",
                      fontsize=10.5, fontweight="bold", loc="left")
        ax1.set_ylabel("归一化指数")
        ax1.legend(fontsize=7.6, ncol=2, frameon=False)
        _style_ax(ax1)

        # Panel 2: Today return (%) + Beta annotations
        ax2 = axes[0, 1]
        plot_bars_meta = list(index_metrics) + [
            {"name": f"★ {sc['name']}", "ret_1d_pct": sc["ret_1d_pct"], "beta": sc["beta"], "vol_20d_ann_pct": sc["vol_20d_ann_pct"]}
            for sc in sector_comparisons
        ]
        names_bar = [m["name"] for m in plot_bars_meta]
        rets_bar = [m["ret_1d_pct"] or 0.0 for m in plot_bars_meta]
        colors_bar = ["#d1495b" if r >= 0 else "#2a9d8f" for r in rets_bar]
        y_pos = np.arange(len(names_bar))
        bars = ax2.barh(y_pos, rets_bar, color=colors_bar, height=0.56, alpha=0.88)
        ax2.axvline(0, color="#444", lw=0.9)
        ax2.set_yticks(y_pos)
        ax2.set_yticklabels([f"{m['name']} (β={m['beta']:.2f})" if m["beta"] is not None else m["name"] for m in plot_bars_meta])
        ax2.invert_yaxis()
        for b, m in zip(bars, plot_bars_meta):
            val = m["ret_1d_pct"] or 0.0
            ax2.text(val + (0.04 if val >= 0 else -0.04), b.get_y() + b.get_height() / 2,
                     f"{val:+.2f}% | 波动 {m['vol_20d_ann_pct']:.1f}%",
                     va="center", ha="left" if val >= 0 else "right", fontsize=8)
        span = max(max(abs(r) for r in rets_bar) * 1.65, 0.8)
        ax2.set_xlim(-span, span)
        ax2.set_title(f"② 最新单日涨跌幅、年化波动率与相对{bench_name} Beta", fontsize=10.5, fontweight="bold", loc="left")
        ax2.set_xlabel("单日涨跌幅 (%)")
        _style_ax(ax2)

        # Panel 3: Volume + Rolling 20D Annualized Volatility
        ax3 = axes[1, 0]
        vol_host_name = "上证指数" if "上证指数" in frames and "volume" in frames["上证指数"] else bench_name
        vdf = frames[vol_host_name].copy()
        vx = pd.to_datetime(vdf["date"])
        vret = vdf["close"].astype(float).pct_change() * 100.0
        rvol = vret.rolling(20, min_periods=5).std() * math.sqrt(252)
        if "volume" in vdf.columns and vdf["volume"].notna().sum() >= 5:
            v_scaled = vdf["volume"].astype(float) / 1e8
            v_colors = ["#d1495b" if c >= 0 else "#2a9d8f" for c in vret.fillna(0.0)]
            ax3.bar(vx, v_scaled, color=v_colors, alpha=0.38, width=1.0, label=f"{vol_host_name}成交量 (亿股/手)")
            ax3.set_ylabel("成交量 (亿)")
            ax3_r = ax3.twinx()
            ax3_r.plot(vx, rvol, color="#1f4e79", lw=1.8, label="20日年化波动率 (%)")
            ax3_r.set_ylabel("20日年化波动率 (%)", color="#1f4e79")
            ax3_r.spines["top"].set_visible(False)
            ax3_r.tick_params(labelsize=8.5, colors="#1f4e79")
        else:
            ax3.plot(vx, rvol, color="#1f4e79", lw=1.8, label=f"{vol_host_name} 20日年化波动率 (%)")
            ax3.set_ylabel("年化波动率 (%)")
            ax3.legend(fontsize=8, frameon=False)
        ax3.set_title(f"③ {vol_host_name}成交量变化与 20 日滚动年化波动率", fontsize=10.5, fontweight="bold", loc="left")
        _style_ax(ax3)

        # Panel 4: Market Main-Force Net Fund Flow (or Beta vs Volatility scatter if offline)
        ax4 = axes[1, 1]
        if fund_df is not None and len(fund_df) >= 3:
            sub_f = fund_df.tail(25)
            fx = pd.to_datetime(sub_f["date"])
            fvals = sub_f["main_net_yi"].to_numpy(dtype=float)
            fcols = ["#d1495b" if v >= 0 else "#2a9d8f" for v in fvals]
            ax4.bar(fx, fvals, color=fcols, alpha=0.85, width=0.8)
            ax4.axhline(0, color="#444", lw=0.9)
            ax4.set_title("④ 两市大盘主力资金净流入（亿元，红流入/绿流出）", fontsize=10.5, fontweight="bold", loc="left")
            ax4.set_ylabel("主力净流入 (亿元)")
        else:
            for idx_i, m in enumerate(index_metrics):
                bx = m["beta"] if m["beta"] is not None else 1.0
                vy = m["vol_20d_ann_pct"] or 0.0
                ax4.scatter(bx, vy, s=90, color=palette[idx_i % len(palette)])
                ax4.annotate(m["name"], (bx, vy), xytext=(5, 4), textcoords="offset points", fontsize=8.5)
            ax4.set_title("④ 指数 Beta 弹性 vs 年化波动率风险分布", fontsize=10.5, fontweight="bold", loc="left")
            ax4.set_xlabel(f"相对{bench_name} Beta")
            ax4.set_ylabel("20日年化波动率 (%)")
        _style_ax(ax4)

        latest_dt = index_metrics[0]["date"]
        fig.suptitle(f"A股市场日常全景仪表盘 · 截至 {latest_dt}" + ("（离线快照）" if eff_off else ""),
                     fontsize=12.5, fontweight="bold", y=0.99)
        fig.tight_layout(rect=[0, 0, 1, 0.965])
        fig.savefig(fig_path, dpi=125)
        plt.close(fig)

    # Compose crisp, intuitive daily summary
    lead = next((m for m in index_metrics if m["name"] == "上证指数"), index_metrics[0])
    bench_m = next((m for m in index_metrics if m["name"] == bench_name), index_metrics[0])
    up_cnt = sum(1 for m in index_metrics if (m["ret_1d_pct"] or 0) > 0)
    mood = "普涨偏强" if up_cnt >= len(index_metrics) - 1 and (lead["ret_1d_pct"] or 0) > 0 else (
        "普跌调整" if up_cnt <= 1 and (lead["ret_1d_pct"] or 0) < 0 else "结构分化/震荡"
    )
    high_beta = max(index_metrics, key=lambda m: m["beta"] if m["beta"] is not None else -99)

    bullets = [
        f"- **盘面温度（{mood}）**：截至 `{lead['date']}`，{lead['name']}收于 **{lead['close']}** 点（单日 **{lead['ret_1d_pct']:+.2f}%**），"
        f"{bench_m['name']}收于 **{bench_m['close']}** 点（单日 **{bench_m['ret_1d_pct']:+.2f}%**）；核心宽基中 {up_cnt}/{len(index_metrics)} 个指数上涨。"
    ]
    if flow_summary:
        dir_word = "净流入" if (flow_summary["main_net_yi"] or 0) >= 0 else "净流出"
        bullets.append(
            f"- **大盘资金流向**：`{flow_summary['date']}` 两市主力资金**{dir_word} {abs(flow_summary['main_net_yi']):.2f} 亿元**"
            f"（净占比 `{flow_summary['main_ratio_pct']:+.2f}%`；其中超大单 `{flow_summary['super_net_yi']:+.2f}` 亿、大单 `{flow_summary['large_net_yi']:+.2f}` 亿），"
            f"近 5 日主力累计 `{flow_summary['main_5d_sum_yi']:+.2f}` 亿元。"
        )
    else:
        bullets.append("- **大盘资金流向**：当前未获取到实时主力资金流明细（离线模式或接口未返回），可开启顶部「🌐 联网取数」实时刷新。")

    vol_ratio_str = (
        f"成交量较 20 日均量**{'放量' if lead['volume_ratio_20d'] >= 1.05 else ('缩量' if lead['volume_ratio_20d'] <= 0.95 else '持平')}**（量比 **{lead['volume_ratio_20d']:.2f}** 倍），"
        if lead.get("volume_ratio_20d") is not None else ""
    )
    reg_str = f"，K-Means 量价聚类显示当前处于**「{regime['current_regime']}」**" if regime.get("ok") else ""
    bullets.append(
        f"- **成交量与波动程度**：{vol_ratio_str}{bench_m['name']} 20 日年化波动率为 **{bench_m['vol_20d_ann_pct']:.2f}%**{reg_str}。"
    )
    bullets.append(
        f"- **风格弹性（Beta）**：以{bench_name}为基准（$\\beta=1.00$），当前宽基中弹性最高的是 **{high_beta['name']}**（$\\beta={high_beta['beta']:.2f}$）。"
    )
    for sc in sector_comparisons:
        win_word = "**跑赢**" if sc["outperformed_today_vs_bench"] else "**跑输**"
        sh_part = (
            f"；相对上证指数（`{sc['sh_1d_pct']:+.2f}%`）单日{'跑赢' if sc['outperformed_today_vs_sh'] else '跑输'} `{sc['excess_1d_vs_sh_pct']:+.2f}` 个百分点"
            if sc.get("excess_1d_vs_sh_pct") is not None else ""
        )
        mtd_part = (
            f"；`{sc['mtd_month']}` 当月累计 `{sc['mtd_return_pct']:+.2f}%`（相对{bench_name}超额 `{sc['excess_mtd_pct']:+.2f}` 个百分点）"
            if sc.get("excess_mtd_pct") is not None else ""
        )
        sig_a = "显著正超额" if sc["alpha_p_value"] < 0.05 and sc["alpha_daily_pct"] > 0 else (
            "显著负超额" if sc["alpha_p_value"] < 0.05 and sc["alpha_daily_pct"] < 0 else "Alpha 统计不显著（主要由高/低 Beta 市场联动解释）"
        )
        bullets.append(
            f"- **🎯 {sc['name']} vs 大盘判定**：最新交易日（`{sc['date']}`）{sc['name']}涨跌 **{sc['ret_1d_pct']:+.2f}%**，"
            f"当日{win_word}{bench_name}（`{sc['bench_1d_pct']:+.2f}%`）**{sc['excess_1d_vs_bench_pct']:+.2f} 个百分点**{sh_part}{mtd_part}，"
            f"近 {sc['n']} 日累计相对{bench_name}超额 **{sc['excess_window_pct']:+.2f} 个百分点**。"
            f"CAPM 回归 **$\\beta={sc['beta']:.2f}$**，年化 **$\\alpha={sc['alpha_ann_pct']:+.2f}\\%$**（$p={sc['alpha_p_value']:.3f}$，{sig_a}）。"
        )

    tbl = [
        f"| 指数 / 行业板块 | 最新收盘 ({lead['date']}) | 单日涨跌 | 近{days}日涨跌 | 量比 (vs 20日均量) | 20日年化波动率 | 相对{bench_name} Beta |",
        "|---|---:|---:|---:|---:|---:|---:|",
    ]
    for m in index_metrics:
        vr = f"{m['volume_ratio_20d']:.2f}x" if m["volume_ratio_20d"] is not None else "—"
        bt = f"{m['beta']:.2f}" if m["beta"] is not None else "1.00"
        tbl.append(
            f"| {m['name']} | {m['close']:.2f} | {m['ret_1d_pct']:+.2f}% | {m['ret_window_pct']:+.2f}% | {vr} | {m['vol_20d_ann_pct']:.2f}% | {bt} |"
        )
    for sc in sector_comparisons:
        tbl.append(
            f"| **★ {sc['name']}** | {sc['close']:.2f} | **{sc['ret_1d_pct']:+.2f}%** | {sc['ret_window_pct']:+.2f}% | — | {sc['vol_20d_ann_pct']:.2f}% | {sc['beta']:.2f} |"
        )

    md = "\n\n".join([
        f"### 📊 今日股市全景" + ("与行业对比结论" if sector_comparisons else "结论") + f"（截至 {lead['date']}）",
        "\n".join(bullets),
        f"![股市全景仪表盘]({fig_rel})",
        "\n".join(tbl),
        f"> 数据来源：{'、'.join( sorted(set(sources.values())) )}" + ("；东方财富大盘资金流。" if flow_summary else "。")
        + f" 复算存档：`hub_runs/{rid}/`。",
    ])

    payload = {
        "ok": True,
        "kind": "market_overview",
        "status": "complete" if flow_summary or not eff_off else "partial",
        "run_id": rid,
        "figure": fig_id,
        "figure_url": fig_rel,
        "benchmark": bench_name,
        "indices": index_metrics,
        "sectors": sector_comparisons,
        "fund_flow": flow_summary,
        "regime": {k: v for k, v in regime.items() if k != "points"},
        "markdown": md,
    }
    (out_dir / "daily_result.json").write_text(json.dumps(payload, ensure_ascii=False, indent=2, default=str), encoding="utf-8")
    say("done_daily", "done", "大盘全景图表与 Beta/资金流分析完成")
    return payload


# ---------------------------------------------------------------------------
# 2. Stock Alpha & Industry Diagnosis ("问个股：所属行业走势 + 相对大盘 Alpha")
# ---------------------------------------------------------------------------

def _fetch_stock_and_industry(
    stock_info: dict,
    start: str,
    end: str,
    *,
    benchmark: str = "000300.SH",
    offline: bool = False,
    project_root: Path,
) -> dict[str, Any]:
    sym = stock_info["instrument"]
    code6 = sym[:6]
    stock_name = stock_info.get("name") or sym
    ind_name = stock_info.get("industry_name") or ""
    ind_code = stock_info.get("industry") or ""

    # Offline fallback: look for matching case sample or snapshots
    if offline:
        cases_dir = project_root / "cases"
        if cases_dir.is_dir():
            matches = sorted([p for p in cases_dir.iterdir() if p.is_dir() and p.name.startswith(code6 + "_")])
            if matches and (matches[-1] / "analysis_sample.parquet").is_file():
                sp = pd.read_parquet(matches[-1] / "analysis_sample.parquet")
                cfg = json.loads((matches[-1] / "case_config.json").read_text(encoding="utf-8"))
                sp["date"] = pd.to_datetime(sp["date"]).dt.strftime("%Y-%m-%d")
                sp = sp.dropna(subset=["stock_return", "market_return"]).sort_values("date").reset_index(drop=True)
                s_close = 100.0 * np.cumprod(1.0 + sp["stock_return"].to_numpy(dtype=float))
                m_close = 100.0 * np.cumprod(1.0 + sp["market_return"].to_numpy(dtype=float))
                s_df = pd.DataFrame({"date": sp["date"], "close": s_close})
                m_df = pd.DataFrame({"date": sp["date"], "close": m_close})
                i_df = None
                if "industry_return" in sp.columns and sp["industry_return"].notna().sum() >= 20:
                    sub_i = sp.dropna(subset=["industry_return"]).copy()
                    i_df = pd.DataFrame({
                        "date": sub_i["date"],
                        "close": 100.0 * np.cumprod(1.0 + sub_i["industry_return"].to_numpy(dtype=float)),
                    })
                return {
                    "ok": True,
                    "stock_name": cfg.get("stock_name", stock_name),
                    "instrument": sym,
                    "benchmark_name": cfg.get("market_name", "沪深300"),
                    "industry_name": cfg.get("industry_name", ind_name or "所属行业"),
                    "stock_df": s_df,
                    "market_df": m_df,
                    "industry_df": i_df,
                    "source": f"本地离线案例快照 ({matches[-1].name})",
                }
        return {"ok": False, "reason": f"离线模式下未找到 {stock_name} ({sym}) 的本地快照，请点击顶部「🌐 联网取数」后查询。"}

    # Live fetch: 1) enrich stock name & EastMoney industry board name via stock_individual_info_em
    em_board = None
    try:
        ak = fetchers._ak()
        info_df = ak.stock_individual_info_em(symbol=code6)
        if info_df is not None and not info_df.empty:
            kv = dict(zip(info_df["item"].astype(str), info_df["value"].astype(str)))
            if kv.get("股票简称"):
                stock_name = kv["股票简称"].strip()
            if kv.get("行业"):
                em_board = kv["行业"].strip()
    except Exception:
        pass

    # 2) Stock daily prices
    s_df, s_trace = daily_prices(sym, "equity", start, end, "auto")
    if s_df is None or len(s_df) < 20:
        return {"ok": False, "reason": f"未能取得 {stock_name} ({sym}) 的有效日线行情。"}
    s_df = s_df.rename(columns={"value": "close"}).copy()

    # 3) Market benchmark daily prices
    b_sina = "sh" + benchmark[:6] if benchmark.endswith(".SH") else "sz" + benchmark[:6]
    b_name = symbols.INDICES.get(benchmark, {}).get("name", "沪深300")
    m_df, m_src = _fetch_index_ohlcv(b_sina, benchmark, start, end, offline=False, project_root=project_root)
    if m_df is None or len(m_df) < 20:
        return {"ok": False, "reason": f"未能取得大盘基准 {b_name} 日线行情。"}

    # 4) Industry board daily prices (3-tier fallback: EastMoney board -> mapped EM board -> peer portfolio)
    i_df = None
    used_ind_name = em_board or ind_name or "所属行业"
    ind_src = ""
    board_candidates = [b for b in (em_board, SW_TO_EM_BOARD.get(ind_code)) if b]
    for b_cand in dict.fromkeys(board_candidates):
        try:
            ak = fetchers._ak()
            raw_b = ak.stock_board_industry_hist_em(
                symbol=b_cand,
                start_date=start.replace("-", ""),
                end_date=end.replace("-", ""),
                period="日k",
                adjust="qfq",
            )
            if raw_b is not None and len(raw_b) >= 20:
                i_df = pd.DataFrame({
                    "date": pd.to_datetime(raw_b["日期"], errors="coerce").dt.strftime("%Y-%m-%d"),
                    "close": pd.to_numeric(raw_b["收盘"], errors="coerce"),
                }).dropna().sort_values("date").reset_index(drop=True)
                used_ind_name = f"{b_cand}（行业板块）"
                ind_src = "东方财富行业板块指数"
                break
        except Exception:
            continue

    if i_df is None:
        # Fallback to equal-weighted sector peers from symbols.py
        peers = symbols.get_peers(sym, exclude_self=True, max_peers=3)
        peer_rets = []
        for p in peers:
            try:
                pf, _ = daily_prices(p["instrument"], "equity", start, end, "auto")
                if pf is not None and len(pf) >= 20:
                    s_p = pf.set_index("date")[pf.columns[-1]].astype(float).pct_change()
                    peer_rets.append(s_p)
            except Exception:
                continue
        if peer_rets:
            avg_r = pd.concat(peer_rets, axis=1).mean(axis=1).dropna()
            if len(avg_r) >= 20:
                i_df = pd.DataFrame({
                    "date": avg_r.index.astype(str),
                    "close": 100.0 * np.cumprod(1.0 + avg_r.to_numpy(dtype=float)),
                })
                used_ind_name = f"{ind_name or '同业'}（同行等权）"
                ind_src = "同行业代表股等权指数"

    return {
        "ok": True,
        "stock_name": stock_name,
        "instrument": sym,
        "benchmark_name": b_name,
        "industry_name": used_ind_name,
        "stock_df": s_df,
        "market_df": m_df,
        "industry_df": i_df,
        "source": f"个股: {s_trace.get('provider', 'AKShare/OpenBB')} ({s_trace.get('basis', '前复权')})；大盘: {m_src}"
                  + (f"；行业: {ind_src}" if ind_src else ""),
    }


def run_stock_diagnosis(
    question_or_symbol: str,
    project_root: Path,
    *,
    offline: bool = False,
    benchmark: str = "000300.SH",
    days: int = 120,
    today: dt.date | None = None,
    emit=None,
    run_dir: Path | None = None,
    fig_id: str = "f1",
) -> dict[str, Any]:
    """Stock vs Belonging Industry vs Market Alpha/Beta OLS regression + ML trend & 4-panel chart."""
    say = emit or (lambda *_: None)
    eff_off = _effective_offline(offline)
    today = today or dt.date.today()
    rid, out_dir = _make_run_dir(project_root, run_dir)

    resolved = symbols.resolve_from_text(question_or_symbol)
    stock_info = resolved.get("stock") or symbols.lookup_equity(question_or_symbol.strip(), allow_online=not eff_off)
    if not stock_info:
        return {
            "ok": False,
            "status": "needs_input",
            "run_id": rid,
            "markdown": "请提供明确的 A 股名称或 6 位证券代码（例如：`600519`、`贵州茅台`、`300308`、`比亚迪`）。",
        }
    if resolved.get("market"):
        benchmark = resolved["market"]["instrument"]

    start = (pd.Timestamp(today) - pd.DateOffset(days=max(200, int(days * 2.2)))).strftime("%Y-%m-%d")
    end = today.isoformat()
    say("fetch", "running", f"获取 {stock_info['name']}、所属行业板块及大盘基准日线")
    bundle = _fetch_stock_and_industry(stock_info, start, end, benchmark=benchmark, offline=eff_off, project_root=project_root)
    if not bundle.get("ok"):
        return {"ok": False, "status": "unavailable", "run_id": rid, "markdown": "### ⚠️ 数据未就绪\n\n" + bundle["reason"]}

    s_df = bundle["stock_df"].tail(days).reset_index(drop=True)
    m_df = bundle["market_df"]
    i_df = bundle["industry_df"]
    sname = bundle["stock_name"]
    sym = bundle["instrument"]
    bname = bundle["benchmark_name"]
    iname = bundle["industry_name"]

    # Align daily returns (%)
    s_close = s_df.set_index("date")["close"].astype(float)
    m_close = m_df.set_index("date")["close"].astype(float)
    df_ret = pd.concat([
        (s_close.pct_change() * 100.0).rename("r_stock"),
        (m_close.pct_change() * 100.0).rename("r_mkt"),
    ], axis=1)
    if i_df is not None and not i_df.empty:
        i_close = i_df.set_index("date")["close"].astype(float)
        df_ret["r_ind"] = i_close.pct_change() * 100.0
    df_ret = df_ret.dropna(subset=["r_stock", "r_mkt"])
    if len(df_ret) < 18:
        return {"ok": False, "status": "unavailable", "run_id": rid, "markdown": "对齐后的共同交易日不足 18 天，无法稳健回归。"}

    say("regress", "running", f"执行 CAPM 大盘回归与所属行业双因子分解，测算 Alpha 与 Beta")
    hac_lags = max(1, min(8, int(4 * (len(df_ret) / 100.0) ** (2 / 9))))
    capm = sm.OLS(df_ret["r_stock"], sm.add_constant(df_ret["r_mkt"])).fit(cov_type="HAC", cov_kwds={"maxlags": hac_lags})
    alpha_daily = float(capm.params["const"])       # % per day
    alpha_ann = alpha_daily * 252.0                 # annualized simple %
    alpha_p = float(capm.pvalues["const"])
    beta_mkt = float(capm.params["r_mkt"])
    beta_p = float(capm.pvalues["r_mkt"])
    capm_r2 = float(capm.rsquared)

    # 2-factor Market + Industry regression if industry available
    two_factor = None
    has_ind = "r_ind" in df_ret.columns and df_ret["r_ind"].notna().sum() >= 18
    if has_ind:
        sub2 = df_ret.dropna(subset=["r_stock", "r_mkt", "r_ind"])
        fit2 = sm.OLS(sub2["r_stock"], sm.add_constant(sub2[["r_mkt", "r_ind"]])).fit(
            cov_type="HAC", cov_kwds={"maxlags": hac_lags}
        )
        two_factor = {
            "pure_alpha_daily_pct": _r(fit2.params["const"], 4),
            "pure_alpha_ann_pct": _r(fit2.params["const"] * 252.0, 2),
            "pure_alpha_p": _r(fit2.pvalues["const"], 4),
            "beta_market": _r(fit2.params["r_mkt"], 3),
            "beta_industry": _r(fit2.params["r_ind"], 3),
            "r2": _r(fit2.rsquared, 4),
        }

    # Cumulative returns over aligned window
    common_dates = df_ret.index.tolist()
    s_aligned = s_close.reindex(common_dates).dropna()
    m_aligned = m_close.reindex(s_aligned.index).dropna()
    common_idx = s_aligned.index.intersection(m_aligned.index)
    s_norm = s_aligned.loc[common_idx] / float(s_aligned.loc[common_idx].iloc[0]) * 100.0
    m_norm = m_aligned.loc[common_idx] / float(m_aligned.loc[common_idx].iloc[0]) * 100.0
    stock_tot_pct = float(s_norm.iloc[-1] - 100.0)
    mkt_tot_pct = float(m_norm.iloc[-1] - 100.0)
    excess_vs_mkt_pct = stock_tot_pct - mkt_tot_pct

    i_norm = None
    ind_tot_pct = None
    excess_vs_ind_pct = None
    if has_ind:
        i_aligned = i_df.set_index("date")["close"].astype(float).reindex(common_idx).ffill().bfill()
        if len(i_aligned) == len(common_idx) and float(i_aligned.iloc[0]) > 0:
            i_norm = i_aligned / float(i_aligned.iloc[0]) * 100.0
            ind_tot_pct = float(i_norm.iloc[-1] - 100.0)
            excess_vs_ind_pct = stock_tot_pct - ind_tot_pct

    vol_ann = float(df_ret["r_stock"].tail(20).std(ddof=1) * math.sqrt(252))
    roll_max = s_norm.cummax()
    max_dd_pct = float(((s_norm / roll_max - 1.0) * 100.0).min())

    # Multi-model forecast & regime on stock close
    fc_out = daily_ml.run_multimodel_forecast(
        s_aligned.loc[common_idx].to_numpy(dtype=float),
        [str(d) for d in common_idx],
        frequency="daily",
        horizon=5,
    )
    regime = daily_ml.kmeans_regimes(s_aligned.loc[common_idx].to_numpy(dtype=float), [str(d) for d in common_idx], k=3)

    # 4-Panel Diagnostic Figure
    fig_rel = f"/api/hub/{rid}/figure/{fig_id}"
    fig_path = out_dir / "figures" / f"{fig_id}.png"
    with _DAILY_PLOT_LOCK:
        plt = _setup_mpl()
        fig, axes = plt.subplots(2, 2, figsize=(12.2, 8.2))
        dt_x = pd.to_datetime(common_idx)

        # Panel 1: Stock vs Industry vs Market normalized (=100)
        ax1 = axes[0, 0]
        ax1.plot(dt_x, s_norm, color="#d1495b", lw=2.0, label=f"{sname} ({stock_tot_pct:+.1f}%)")
        if i_norm is not None:
            ax1.plot(dt_x, i_norm, color="#e09f3e", lw=1.7, label=f"{iname} ({ind_tot_pct:+.1f}%)")
        ax1.plot(dt_x, m_norm, color="#1f4e79", lw=1.6, ls="--", label=f"{bname} ({mkt_tot_pct:+.1f}%)")
        ax1.axhline(100, color="#888", ls=":", lw=0.8)
        ax1.set_title("① 个股 vs 所属行业 vs 大盘归一化走势（基期=100）", fontsize=10.5, fontweight="bold", loc="left")
        ax1.set_ylabel("归一化净值")
        ax1.legend(fontsize=8.2, frameon=False)
        _style_ax(ax1)

        # Panel 2: CAPM Scatter + OLS Alpha/Beta line
        ax2 = axes[0, 1]
        xv = df_ret["r_mkt"].to_numpy(dtype=float)
        yv = df_ret["r_stock"].to_numpy(dtype=float)
        ax2.scatter(xv, yv, color="#1f4e79", alpha=0.52, s=26, edgecolors="none", label="日收益率观测")
        x_grid = np.linspace(xv.min(), xv.max(), 60)
        ax2.plot(x_grid, alpha_daily + beta_mkt * x_grid, color="#d1495b", lw=2.0,
                 label=f"OLS: α={alpha_daily:+.3f}%/日 (年化{alpha_ann:+.1f}%), β={beta_mkt:.2f}")
        ax2.axhline(0, color="#888", lw=0.7, ls=":")
        ax2.axvline(0, color="#888", lw=0.7, ls=":")
        ax2.set_title(f"② 相对{bname}回归（R²={capm_r2:.2f}, n={len(df_ret)}）", fontsize=10.5, fontweight="bold", loc="left")
        ax2.set_xlabel(f"{bname} 日收益率 (%)")
        ax2.set_ylabel(f"{sname} 日收益率 (%)")
        ax2.legend(fontsize=8, frameon=False, loc="upper left")
        _style_ax(ax2)

        # Panel 3: Cumulative Excess Return Curve (vs Market & vs Industry)
        ax3 = axes[1, 0]
        ex_mkt_curve = s_norm - m_norm
        ax3.plot(dt_x, ex_mkt_curve, color="#0b7583", lw=1.8, label=f"相对{bname}累计超额 ({excess_vs_mkt_pct:+.1f}%)")
        ax3.fill_between(dt_x, 0, ex_mkt_curve, color="#0b7583", alpha=0.12)
        if i_norm is not None:
            ex_ind_curve = s_norm - i_norm
            ax3.plot(dt_x, ex_ind_curve, color="#6a4c93", lw=1.5, ls="-.", label=f"相对{iname}超额 ({excess_vs_ind_pct:+.1f}%)")
        ax3.axhline(0, color="#555", lw=0.9, ls="--")
        ax3.set_title("③ 累计超额收益走势（跑赢>0 / 跑输<0）", fontsize=10.5, fontweight="bold", loc="left")
        ax3.set_ylabel("累计超额百分点")
        ax3.legend(fontsize=8, frameon=False)
        _style_ax(ax3)

        # Panel 4: Recent trajectory + Multi-Model 5-Day Forecast Band
        ax4 = axes[1, 1]
        tail_s = s_aligned.loc[common_idx].tail(45)
        tx = pd.to_datetime(tail_s.index)
        ax4.plot(tx, tail_s.to_numpy(dtype=float), color="#1f4e79", lw=1.8, label="近期收盘价")
        if fc_out.get("ok"):
            f_rows = fc_out["forecast"]
            fx = pd.to_datetime([tail_s.index[-1]] + [r["date"] for r in f_rows])
            fy = [float(tail_s.iloc[-1])] + [float(r["point"]) for r in f_rows]
            flo = [float(tail_s.iloc[-1])] + [float(r["ci95_low"]) for r in f_rows]
            fhi = [float(tail_s.iloc[-1])] + [float(r["ci95_high"]) for r in f_rows]
            ax4.plot(fx, fy, color="#d1495b", lw=2.0, ls="--", marker="o", ms=3.5,
                     label=f"最优模型({fc_out['best_raw_model']}) 5日外推")
            ax4.fill_between(fx, flo, fhi, color="#d1495b", alpha=0.15, label="95% 统计参考带")
        ax4.set_title("④ 近期价格走势与多模型样本外选优短期区间", fontsize=10.5, fontweight="bold", loc="left")
        ax4.set_ylabel("价格")
        ax4.legend(fontsize=7.8, frameon=False)
        _style_ax(ax4)

        fig.suptitle(f"{sname} ({sym}) · 行业对比、Alpha/Beta 回归与多模型诊断", fontsize=12.5, fontweight="bold", y=0.99)
        fig.tight_layout(rect=[0, 0, 1, 0.965])
        fig.savefig(fig_path, dpi=125)
        plt.close(fig)

    alpha_sig = "统计显著" if alpha_p < 0.05 else ("边际显著" if alpha_p < 0.10 else "统计上不显著（超额波动主要在正常噪音范围内）")
    last_dt = str(common_idx[-1])
    last_px = float(s_aligned.loc[common_idx].iloc[-1])

    bullets = [
        f"- **走势与行业对比**：截至 `{last_dt}`，**{sname}（{sym}）**最新收盘 **{last_px:.2f}**，近 {len(common_idx)} 个交易日累计 **{stock_tot_pct:+.2f}%**；"
        + (f"同期所属 **{iname}** 走势为 **{ind_tot_pct:+.2f}%**（个股相对行业 **{excess_vs_ind_pct:+.2f}** 个百分点），" if ind_tot_pct is not None else "")
        + f"同期 **{bname}** 为 **{mkt_tot_pct:+.2f}%**（相对大盘超额 **{excess_vs_mkt_pct:+.2f}** 个百分点）。",
        f"- **相对大盘 Alpha 与 Beta（OLS-HAC 回归）**：市场弹性 **$\\beta = {beta_mkt:.2f}$**（$p={beta_p:.4f}$，$R^2={capm_r2:.2f}$），"
        f"日均超额 **$\\alpha = {alpha_daily:+.3f}\\%$**（折合年化 **{alpha_ann:+.2f}%**，$p={alpha_p:.3f}$，{alpha_sig}）。",
    ]
    if two_factor:
        bullets.append(
            f"- **大盘+行业双因子拆解**：同时控制大盘与{iname}后，行业联动系数为 **{two_factor['beta_industry']:.2f}**、大盘系数变为 **{two_factor['beta_market']:.2f}**，"
            f"剔除行业风口后的纯个股年化 Alpha 为 **{two_factor['pure_alpha_ann_pct']:+.2f}%**（解释度提升至 $R^2={two_factor['r2']:.2f}$）。"
        )
    reg_txt = f"当前处于 **「{regime['current_regime']}」**，" if regime.get("ok") else ""
    fc_txt = (
        f"5 类模型滚动回测中 **{fc_out['best_model']}** 样本外误差最小（RMSE={fc_out['best_rmse']}），未来 5 个交易日统计中枢参考 **{fc_out['forecast'][-1]['point']:.2f}**（95% 区间 `[{fc_out['forecast'][-1]['ci95_low']:.2f}, {fc_out['forecast'][-1]['ci95_high']:.2f}]`）。"
        if fc_out.get("ok") else ""
    )
    bullets.append(
        f"- **波动风险与状态**：20 日年化波动率 **{vol_ann:.2f}%**，区间最大回撤 **{max_dd_pct:.2f}%**；{reg_txt}{fc_txt}"
    )

    md = "\n\n".join([
        f"### 📈 {sname}（{sym}）日常回归诊断结论",
        "\n".join(bullets),
        f"![{sname}诊断图]({fig_rel})",
        f"> 数据与口径：{bundle['source']}。历史回归 Alpha 与多模型外推仅作风险与趋势刻画，不构成个股买卖建议。复算存档：`hub_runs/{rid}/`。",
    ])

    payload = {
        "ok": True,
        "kind": "stock_diagnosis",
        "status": "complete",
        "run_id": rid,
        "figure": fig_id,
        "figure_url": fig_rel,
        "stock": {"name": sname, "instrument": sym, "last_date": last_dt, "last_close": _r(last_px, 3),
                  "window_return_pct": _r(stock_tot_pct, 2), "vol_20d_ann_pct": _r(vol_ann, 2), "max_drawdown_pct": _r(max_dd_pct, 2)},
        "benchmark": {"name": bname, "window_return_pct": _r(mkt_tot_pct, 2), "excess_pct": _r(excess_vs_mkt_pct, 2)},
        "industry": {"name": iname, "window_return_pct": _r(ind_tot_pct, 2), "excess_pct": _r(excess_vs_ind_pct, 2)} if ind_tot_pct is not None else None,
        "capm": {"alpha_daily_pct": _r(alpha_daily, 4), "alpha_ann_pct": _r(alpha_ann, 2), "alpha_p_value": _r(alpha_p, 4),
                 "beta": _r(beta_mkt, 3), "beta_p_value": _r(beta_p, 4), "r2": _r(capm_r2, 4), "n": int(len(df_ret))},
        "two_factor": two_factor,
        "forecast": fc_out if fc_out.get("ok") else None,
        "regime": {k: v for k, v in regime.items() if k != "points"},
        "markdown": md,
    }
    (out_dir / "daily_result.json").write_text(json.dumps(payload, ensure_ascii=False, indent=2, default=str), encoding="utf-8")
    say("done_daily", "done", f"{sname} 行业对比与 Alpha/Beta 回归完成")
    return payload


# ---------------------------------------------------------------------------
# 3. Universal Smart Series Forecast (房价默认全国 / 衣服价格波动 / 国债收益率 / 宏观与商品)
# ---------------------------------------------------------------------------

def resolve_series_topic(question: str) -> dict[str, Any] | None:
    """Resolve user question or catalog ID into a concrete series specification."""
    q = str(question or "").strip()
    if not q:
        return None

    # Direct catalog key passed by tool
    if q in BY_KEY:
        v = BY_KEY[q]
        return {"kind": "catalog", "key": v.key, "label": v.name, "unit": v.unit, "frequency": v.frequency}

    # 1. Housing price: default 全国 unless a specific NBS city is named!
    if _HOUSING_RE.search(q):
        named_city = next((c for c in NBS_70_CITIES if c in q), None)
        is_second = bool(re.search(r"二手房|二手住宅", q))
        metric = "二手住宅价格指数-定基" if is_second else "新建商品住宅价格指数-定基"
        kind_word = "二手住宅" if is_second else "新建商品住宅"
        if named_city:
            return {
                "kind": "housing_city",
                "city": named_city,
                "metric": metric,
                "label": f"{named_city}{kind_word}价格定基指数",
                "unit": "2020年=100",
                "frequency": "monthly",
                "scope_note": f"已按提问识别城市：{named_city}（国家统计局70城口径）。",
            }
        return {
            "kind": "housing_national",
            "city": "全国",
            "metric": metric,
            "key": "house_price_cn",
            "label": f"全国重点城市{kind_word}价格定基指数",
            "unit": "2020年=100",
            "frequency": "monthly",
            "scope_note": "未指定具体城市，默认采用**全国口径**（国家统计局70大中城市代表城市定基指数均值，2020年=100）。",
        }

    # 2. Clothing / apparel price volatility
    if _CLOTHING_RE.search(q):
        return {
            "kind": "clothing",
            "key": "cpi_clothing_yoy",
            "fallback_key": "cotton_cf",
            "label": "中国衣着类CPI同比（全国衣服消费价格变动）",
            "unit": "%",
            "frequency": "monthly",
            "scope_note": "采用国家统计局全国居民消费价格分类指数——衣着类同比涨跌幅（%）。",
        }

    # 3. Government bond yields (CN / US + tenor)
    bond_clean = q.replace("国债期货", "")
    if re.search(r"国债|美债|中债|收益率", bond_clean):
        issuer, _ = planner.parse_issuer(q)
        issuer = issuer or ("US" if "美" in q else "CN")
        tenor = planner.parse_tenor(q) or 10
        table = planner.CN_TENORS if issuer == "CN" else planner.US_TENORS
        bkey = table.get(tenor) or ("ust_10y" if issuer == "US" else "cgb_10y")
        v = BY_KEY[bkey]
        return {"kind": "catalog", "key": bkey, "label": v.name, "unit": v.unit, "frequency": v.frequency}

    # 4. Other catalogue variables
    reg, _ = planner._region(q)
    for v in catalog.CATALOG:
        if v.key in ("house_price_bj", "house_price_cn", "house_price_yoy_cn", "fed_funds_upper"):
            continue
        if any(k.lower() in q.lower() for k in v.keywords) or v.name.lower() in q.lower():
            if v.regional and not reg:
                continue
            return {"kind": "catalog", "key": v.key, "label": v.name, "unit": v.unit,
                    "frequency": v.frequency, "region": reg if v.regional else None}
    return None


def analyze_and_plot_dataframe(
    df: pd.DataFrame,
    *,
    label: str,
    unit: str,
    frequency: str,
    source: str,
    project_root: Path,
    scope_note: str = "",
    horizon: int | None = None,
    run_dir: Path | None = None,
    fig_id: str = "f1",
) -> dict[str, Any]:
    """Run Trend + Periodicity + K-Means + 5-Model Forecast on any tidy [date, value] DataFrame and plot 4 panels."""
    rid, out_dir = _make_run_dir(project_root, run_dir)
    clean = df[["date", "value"]].dropna().copy()
    clean["date"] = pd.to_datetime(clean["date"], errors="coerce").dt.strftime("%Y-%m-%d")
    clean["value"] = pd.to_numeric(clean["value"], errors="coerce")
    clean = clean.dropna().sort_values("date").drop_duplicates("date", keep="last").reset_index(drop=True)

    if len(clean) < 18:
        return {"ok": False, "status": "unavailable", "run_id": rid,
                "markdown": f"### ⚠️ 样本量不足\n\n`{label}` 仅取得 {len(clean)} 期有效数据，至少需 18 期才能完成多模型训练与周期检验。"}

    dates = clean["date"].tolist()
    vals = clean["value"].to_numpy(dtype=float)
    is_rate = unit in ("%", "bp", "百分点")

    tc = daily_ml.analyze_trend_and_cycle(vals, dates, frequency=frequency)
    regime = daily_ml.kmeans_regimes(vals, dates, k=3, is_rate=is_rate)
    fc = daily_ml.run_multimodel_forecast(vals, dates, frequency=frequency, horizon=horizon)

    # Save reproducible sample CSV
    clean.to_csv(out_dir / "series_sample.csv", index=False, encoding="utf-8-sig")

    # 4-Panel Dashboard Chart
    fig_rel = f"/api/hub/{rid}/figure/{fig_id}"
    fig_path = out_dir / "figures" / f"{fig_id}.png"
    with _DAILY_PLOT_LOCK:
        plt = _setup_mpl()
        fig, axes = plt.subplots(2, 2, figsize=(12.4, 8.3))
        dx = pd.to_datetime(dates)

        # Panel 1: History + OLS Trend + Best ML/TS Forecast & 95% CI
        ax1 = axes[0, 0]
        ax1.plot(dx, vals, color="#1f4e79", lw=1.8, label="历史实际值")
        ax1.plot(dx, tc["components"]["ols_trend"], color="#e09f3e", lw=1.4, ls="--",
                 label=f"OLS长期趋势 ({tc['trend_direction']})")
        if fc.get("ok"):
            frows = fc["forecast"]
            fx = pd.to_datetime([dates[-1]] + [r["date"] for r in frows])
            fy = [float(vals[-1])] + [float(r["point"]) for r in frows]
            flo = [float(vals[-1])] + [float(r["ci95_low"]) for r in frows]
            fhi = [float(vals[-1])] + [float(r["ci95_high"]) for r in frows]
            ax1.plot(fx, fy, color="#d1495b", lw=2.1, marker="o", ms=3.8,
                     label=f"最优模型预测 ({fc['best_raw_model']})")
            ax1.fill_between(fx, flo, fhi, color="#d1495b", alpha=0.16, label="95% 预测区间")
        ax1.set_title(f"① 走势回归与未来预测（单位：{unit}）", fontsize=10.5, fontweight="bold", loc="left")
        ax1.set_ylabel(unit)
        ax1.legend(fontsize=7.8, frameon=False)
        _style_ax(ax1)

        # Panel 2: Periodicity / Seasonality Component
        ax2 = axes[0, 1]
        cyc = np.array(tc["components"]["cycle_seasonal"], dtype=float)
        c_cols = ["#d1495b" if c >= 0 else "#2a9d8f" for c in cyc]
        bar_w = 20 if frequency == "monthly" else (60 if frequency == "quarterly" else 2)
        ax2.bar(dx, cyc, width=bar_w, color=c_cols, alpha=0.72, label="去趋势后的周期/季节分量")
        ax2.axhline(0, color="#444", lw=0.8)
        cyc_tag = f"主周期≈{tc['dominant_period']}期" if tc["dominant_period"] else "无显著固定周期"
        ax2.set_title(f"② 周期性与季节波动分解（{cyc_tag}，解释度 {tc['seasonal_strength_pct']}%）",
                      fontsize=10.5, fontweight="bold", loc="left")
        ax2.set_ylabel(f"周期偏离 ({unit})")
        _style_ax(ax2)

        # Panel 3: 5-Model Out-of-Sample RMSE Comparison
        ax3 = axes[1, 0]
        if fc.get("ok"):
            board = fc["leaderboard"]
            m_names = [b["model"] for b in board]
            m_rmses = [b["rmse"] or 0.0 for b in board]
            yp = np.arange(len(m_names))
            b_cols = ["#d1495b" if idx == 0 else "#3b6998" for idx in range(len(m_names))]
            bars = ax3.barh(yp, m_rmses, color=b_cols, height=0.55, alpha=0.88)
            ax3.set_yticks(yp)
            ax3.set_yticklabels([("★ " + nm if i == 0 else nm) for i, nm in enumerate(m_names)])
            ax3.invert_yaxis()
            max_r = max(m_rmses) if max(m_rmses) > 0 else 1.0
            ax3.set_xlim(0, max_r * 1.38)
            for b, row in zip(bars, board):
                v = row["rmse"] or 0.0
                ax3.text(v + max_r * 0.02, b.get_y() + b.get_height() / 2,
                         f"RMSE={v:.4g} | 方向命中 {row['direction_accuracy_pct']:.0f}%",
                         va="center", fontsize=8)
        ax3.set_title("③ 五类模型滚动样本外误差比拼（越短越准，★为自动选优模型）", fontsize=10.5, fontweight="bold", loc="left")
        ax3.set_xlabel(f"样本外 RMSE ({unit})")
        _style_ax(ax3)

        # Panel 4: K-Means Regime Clustering
        ax4 = axes[1, 1]
        if regime.get("ok"):
            pts = regime["points"]
            mom = np.array(pts["momentum"], dtype=float)
            vol = np.array(pts["volatility"], dtype=float)
            lbs = np.array(pts["labels"], dtype=int)
            r_pal = ["#2a9d8f", "#e09f3e", "#d1495b", "#6a4c93"]
            for cl in regime["clusters"]:
                cid = cl["cluster_id"]
                mask = lbs == cid
                ax4.scatter(mom[mask], vol[mask], s=30, alpha=0.68, color=r_pal[cid % len(r_pal)],
                            label=f"{cl['name']} ({cl['share_pct']}%)")
            ax4.scatter([mom[-1]], [vol[-1]], s=170, marker="*", color="#111", zorder=6,
                        label=f"★ 当前状态 ({dates[-1]})")
            ax4.axvline(0, color="#888", ls=":", lw=0.8)
            ax4.legend(fontsize=7.6, frameon=False)
        ax4.set_title("④ K-Means 无监督状态聚类（动量 vs 波动度）", fontsize=10.5, fontweight="bold", loc="left")
        ax4.set_xlabel("近期动量/变化均值")
        ax4.set_ylabel("近期滚动波动度")
        _style_ax(ax4)

        fig.suptitle(f"{label} · 趋势周期、状态聚类与多模型预测（{dates[0]} 至 {dates[-1]}）",
                     fontsize=12.3, fontweight="bold", y=0.99)
        fig.tight_layout(rect=[0, 0, 1, 0.965])
        fig.savefig(fig_path, dpi=125)
        plt.close(fig)

    # Compose clear, plain-language conclusions
    last_val = float(vals[-1])
    prev_val = float(vals[-2])
    first_val = float(vals[0])
    chg_last = last_val - prev_val
    unit_freq = {"daily": "个交易日", "weekly": "周", "monthly": "个月", "quarterly": "个季度", "annual": "年"}.get(frequency, "期")

    bullets = [
        f"- **最新水平与趋势性**：截至 `{dates[-1]}`，**{label}** 最新值为 **{last_val:.4g} {unit}**（较上期 `{chg_last:+.4g}`，样本起点 `{dates[0]}` 为 `{first_val:.4g}`）。"
        f"OLS 稳健趋势回归显示整体呈 **{tc['trend_direction']}**（每期斜率 `{tc['slope_per_period']:+.4g}`，$p={tc['slope_p_value']:.4f}$，$R^2={tc['trend_r2']:.3f}$）"
        + (f"，且{tc['turning_note']}。" if tc["turning_note"] else "。"),
        f"- **周期性与季节性**：{tc['cycle_summary']}。",
    ]
    if regime.get("ok"):
        bullets.append(
            f"- **聚类状态识别（K-Means）**：将历史 {len(vals)} 期划分为 {regime['k']} 类状态后，当前最新一期（`{dates[-1]}`）处于 **「{regime['current_regime']}」**。"
        )
    if fc.get("ok"):
        f0 = fc["forecast"][0]
        fend = fc["forecast"][-1]
        dir_fc = "温和上行" if fend["point"] > last_val + 1e-6 else ("有所回落" if fend["point"] < last_val - 1e-6 else "大体持平")
        bullets.append(
            f"- **多模型比拼与未来预测**：同台对比 **OLS 回归、{fc['arima_spec']} 时序、决策树、随机森林、支持向量机 (SVR)** 后，"
            f"**{fc['best_model']}** 在最近 {fc['test_window_n']} 期滚动样本外测试中最优（RMSE=`{fc['best_rmse']}`）。"
            f"预计未来 {fc['horizon']} {unit_freq}整体**{dir_fc}**：下一期（`{f0['date']}`）预测 **{f0['point']:.4g} {unit}**，"
            f"第 {fc['horizon']} 期（`{fend['date']}`）预测 **{fend['point']:.4g} {unit}**（95% 参考区间 `[{fend['ci95_low']:.4g}, {fend['ci95_high']:.4g}]`）。"
        )

    tbl = []
    if fc.get("ok"):
        tbl.append(f"| 排名 | 模型名称 | 样本外 RMSE ({unit}) | 样本外 MAE | 涨跌方向命中率 | 下一期预测 ({fc['forecast'][0]['date']}) | 第{fc['horizon']}期预测 ({fc['forecast'][-1]['date']}) |")
        tbl.append("|---:|---|---:|---:|---:|---:|---:|")
        for b in fc["leaderboard"]:
            tbl.append(
                f"| {b['rank']} | {b['model']} | {b['rmse']:.4g} | {b['mae']:.4g} | {b['direction_accuracy_pct']:.1f}% | {b['next_1_forecast']:.4g} | {b['horizon_end_forecast']:.4g} |"
            )

    blocks = [f"### 🧭 {label} · 数据回归与多模型预测结论"]
    if scope_note:
        blocks.append(f"> 📌 **口径说明**：{scope_note}")
    blocks.append("\n".join(bullets))
    blocks.append(f"![{label}多模型分析图]({fig_rel})")
    if tbl:
        blocks.append("\n".join(tbl))
    blocks.append(
        f"> 数据来源：{source}（样本量 `n={len(vals)}`，区间 `{dates[0]}` 至 `{dates[-1]}`）。"
        f"预测基于历史统计与机器学习规律外推，宏观政策突发调整或外部冲击可能改变路径。复算存档：`hub_runs/{rid}/`。"
    )

    payload = {
        "ok": True,
        "kind": "series_forecast",
        "status": "complete",
        "run_id": rid,
        "figure": fig_id,
        "figure_url": fig_rel,
        "series": {
            "label": label,
            "unit": unit,
            "frequency": frequency,
            "source": source,
            "n": int(len(vals)),
            "first_date": dates[0],
            "last_date": dates[-1],
            "first_value": _r(first_val, 4),
            "last_value": _r(last_val, 4),
            "change_last": _r(chg_last, 4),
        },
        "trend_cycle": {k: v for k, v in tc.items() if k != "components"},
        "regime": {k: v for k, v in regime.items() if k != "points"},
        "forecast": fc,
        "markdown": "\n\n".join(blocks),
    }
    (out_dir / "daily_result.json").write_text(json.dumps(payload, ensure_ascii=False, indent=2, default=str), encoding="utf-8")
    return payload


def run_series_forecast(
    question_or_key: str,
    project_root: Path,
    *,
    offline: bool = False,
    region: str | None = None,
    horizon: int | None = None,
    today: dt.date | None = None,
    emit=None,
    run_dir: Path | None = None,
    fig_id: str = "f1",
) -> dict[str, Any]:
    """Resolve topic (housing default national, clothing CPI, bond yields, etc.), fetch data, and run 5-model analysis."""
    say = emit or (lambda *_: None)
    eff_off = _effective_offline(offline)
    today = today or dt.date.today()

    spec = resolve_series_topic(question_or_key)
    if spec is None:
        rid, _ = _make_run_dir(project_root, run_dir)
        return {
            "ok": False,
            "status": "needs_input",
            "run_id": rid,
            "markdown": "未识别到具体的数据指标。你可以直接问：`全国房价走势与未来预测`、`上海房价预测`、`衣服价格波动`、`10年期国债收益率预测`、`黄金期货走势预测` 等。",
        }

    # Choose history window wide enough for seasonality + ML out-of-sample split
    years_back = 5 if spec["frequency"] in ("monthly", "quarterly", "annual") else 2
    start = (pd.Timestamp(today) - pd.DateOffset(years=years_back)).strftime("%Y-%m-%d")
    end = today.isoformat()
    scope_note = spec.get("scope_note", "")

    say("fetch", "running", f"拉取 {spec['label']} 历史序列（{start} 至 {end}）")
    df: pd.DataFrame | None = None
    source = ""
    label = spec["label"]
    unit = spec["unit"]
    freq = spec["frequency"]

    if spec["kind"] == "housing_city":
        if not eff_off:
            try:
                df = fetchers.house_price_70city(start, end, city=spec["city"], metric=spec["metric"])
                df = df[(df["date"] >= start) & (df["date"] <= end)]
                source = f"国家统计局70城房价（{spec['city']}）"
            except Exception as exc:
                return {"ok": False, "status": "unavailable", "run_id": _make_run_dir(project_root, run_dir)[0],
                        "markdown": f"### ⚠️ 未能获取 {spec['city']} 房价数据\n\n原因：{exc}"}
        else:
            if spec["city"] == "北京":
                r = fetch_variable("house_price_bj", start, end, project_root=project_root, offline=True)
                if r.ok:
                    df, source, unit = r.frame, r.source, r.unit

    elif spec["kind"] == "housing_national":
        r = fetch_variable("house_price_cn", start, end, project_root=project_root, offline=eff_off)
        if r.ok:
            df, source, unit = r.frame, r.source, r.unit
            if "国房景气" in source:
                label = "全国国房景气指数（全国房地产景气与价格走势代理）"
                unit = "指数"

    elif spec["kind"] == "clothing":
        r = fetch_variable("cpi_clothing_yoy", start, end, project_root=project_root, offline=eff_off)
        if r.ok:
            df, source, unit = r.frame, r.source, r.unit
        elif not eff_off and spec.get("fallback_key"):
            r_fb = fetch_variable(spec["fallback_key"], (pd.Timestamp(today) - pd.DateOffset(years=3)).strftime("%Y-%m-%d"),
                                  end, project_root=project_root, offline=False)
            if r_fb.ok:
                df, source, unit, freq = r_fb.frame, r_fb.source, r_fb.unit, r_fb.frequency
                label = "棉花期货主力收盘价（服装纺织核心原料价格代理）"
                scope_note = "国家统计局月度衣着分类 CPI 接口暂不可达，已自动切换为上游纺织服装核心原料「郑商所棉花主力期货」日线观察价格波动与周期。"

    else:
        reg = region or spec.get("region")
        r = fetch_variable(spec["key"], start, end, region=reg, project_root=project_root, offline=eff_off)
        if r.ok:
            df, source, unit, freq = r.frame, r.source, r.unit, r.frequency
            if reg:
                label = f"{label}（{reg}）"

    if df is None or df.empty:
        rid, _ = _make_run_dir(project_root, run_dir)
        hint = "当前处于**离线模式**，本机暂无该指标快照。请点击顶部 **「🌐 联网取数」** 后重试。" if eff_off else "公开数据接口暂时未返回该区间记录，请检查网络或稍后重试。"
        return {"ok": False, "status": "unavailable", "run_id": rid,
                "markdown": f"### ⚠️ 未获取到 `{label}` 数据\n\n{hint}"}

    say("model", "running", "执行 OLS 趋势回归、周期分解、K-Means 聚类与 5 类模型（OLS/ARMA/决策树/随机森林/SVR）回测预测")
    res = analyze_and_plot_dataframe(
        df,
        label=label,
        unit=unit,
        frequency=freq,
        source=source,
        project_root=project_root,
        scope_note=scope_note,
        horizon=horizon,
        run_dir=run_dir,
        fig_id=fig_id,
    )
    say("done_daily", "done" if res.get("ok") else "warning", f"{label} 多模型分析与图表生成完成")
    return res


def run_sector_diagnosis(
    sector_query: str,
    project_root: Path,
    *,
    offline: bool = False,
    benchmark: str = "000300.SH",
    days: int = 120,
    today: dt.date | None = None,
    emit=None,
    run_dir: Path | None = None,
    fig_id: str = "f1",
) -> dict[str, Any]:
    """Standalone industry/sector vs market outperformance, CAPM Alpha/Beta & 5-model forecast."""
    say = emit or (lambda *_: None)
    eff_off = _effective_offline(offline)
    today = today or dt.date.today()
    rid, out_dir = _make_run_dir(project_root, run_dir)

    spec = resolve_sector_spec(sector_query)
    start = (pd.Timestamp(today) - pd.DateOffset(days=max(200, int(days * 2.2)))).strftime("%Y-%m-%d")
    end = today.isoformat()
    say("fetch", "running", f"获取 {spec['name']} 行业指数、沪深300与上证指数日线")
    sec_df, sec_src = fetch_sector_series(spec["sw_code"] or spec["em_board"] or sector_query, start, end,
                                          offline=eff_off, project_root=project_root)
    if sec_df is None or len(sec_df) < 18:
        hint = "当前为离线模式且无该行业快照，请开启顶部「🌐 联网取数」后查询。" if eff_off else f"未能获取行业板块 `{spec['name']}` 的有效日线（{sec_src}）。"
        return {"ok": False, "status": "unavailable", "run_id": rid, "markdown": f"### ⚠️ 行业指数未就绪\n\n{hint}"}

    b_sina = "sh" + benchmark[:6] if benchmark.endswith(".SH") else "sz" + benchmark[:6]
    b_name = symbols.INDICES.get(benchmark, {}).get("name", "沪深300")
    bench_df, b_src = _fetch_index_ohlcv(b_sina, benchmark, start, end, offline=eff_off, project_root=project_root)
    sh_df, _ = _fetch_index_ohlcv("sh000001", "000001.SH", start, end, offline=eff_off, project_root=project_root)
    if bench_df is None or len(bench_df) < 18:
        return {"ok": False, "status": "unavailable", "run_id": rid, "markdown": f"### ⚠️ 大盘基准 `{b_name}` 数据未就绪"}

    sec_clip = sec_df.tail(days).reset_index(drop=True)
    ev = _evaluate_sector_vs_market(spec["name"], sec_clip, sec_src, b_name, bench_df, sh_df)
    if ev is None:
        return {"ok": False, "status": "unavailable", "run_id": rid, "markdown": "行业与大盘共同交易日不足，无法对比。"}

    s_close = sec_clip.set_index("date")["close"].astype(float)
    b_close = bench_df.set_index("date")["close"].astype(float)
    common = s_close.index.intersection(b_close.index)
    s_norm = s_close.loc[common] / float(s_close.loc[common].iloc[0]) * 100.0
    b_norm = b_close.loc[common] / float(b_close.loc[common].iloc[0]) * 100.0
    sh_norm = None
    if sh_df is not None and not sh_df.empty:
        sh_c = sh_df.set_index("date")["close"].astype(float).reindex(common).dropna()
        if len(sh_c) == len(common):
            sh_norm = sh_c / float(sh_c.iloc[0]) * 100.0

    fc = daily_ml.run_multimodel_forecast(s_close.loc[common].to_numpy(dtype=float), [str(d) for d in common],
                                          frequency="daily", horizon=5)
    regime = daily_ml.kmeans_regimes(s_close.loc[common].to_numpy(dtype=float), [str(d) for d in common], k=3)

    fig_rel = f"/api/hub/{rid}/figure/{fig_id}"
    fig_path = out_dir / "figures" / f"{fig_id}.png"
    with _DAILY_PLOT_LOCK:
        plt = _setup_mpl()
        fig, axes = plt.subplots(2, 2, figsize=(12.2, 8.2))
        dt_x = pd.to_datetime(common)

        ax1 = axes[0, 0]
        ax1.plot(dt_x, s_norm, color="#d1495b", lw=2.1, label=f"{spec['name']} ({ev['ret_window_pct']:+.1f}%)")
        ax1.plot(dt_x, b_norm, color="#1f4e79", lw=1.7, ls="--", label=f"{b_name} ({ev['bench_window_pct']:+.1f}%)")
        if sh_norm is not None and b_name != "上证指数":
            ax1.plot(dt_x, sh_norm, color="#e09f3e", lw=1.4, ls="-.", label=f"上证指数 ({float(sh_norm.iloc[-1]-100):+.1f}%)")
        ax1.axhline(100, color="#888", ls=":", lw=0.8)
        ax1.set_title("① 行业指数 vs 大盘基准归一化走势（基期=100）", fontsize=10.5, fontweight="bold", loc="left")
        ax1.set_ylabel("归一化点位")
        ax1.legend(fontsize=8.2, frameon=False)
        _style_ax(ax1)

        ax2 = axes[0, 1]
        rs = (s_close.loc[common].pct_change() * 100.0).dropna()
        rb = (b_close.loc[common].pct_change() * 100.0).reindex(rs.index).dropna()
        ax2.scatter(rb, rs.reindex(rb.index), color="#1f4e79", alpha=0.52, s=26, edgecolors="none")
        xg = np.linspace(float(rb.min()), float(rb.max()), 50)
        ax2.plot(xg, ev["alpha_daily_pct"] + ev["beta"] * xg, color="#d1495b", lw=2.0,
                 label=f"OLS: α={ev['alpha_daily_pct']:+.3f}%/日 (年化{ev['alpha_ann_pct']:+.1f}%), β={ev['beta']:.2f}")
        ax2.axhline(0, color="#888", ls=":", lw=0.7)
        ax2.axvline(0, color="#888", ls=":", lw=0.7)
        ax2.set_title(f"② 相对{b_name} CAPM 回归（R²={ev['r2']:.2f}, n={ev['n']}）", fontsize=10.5, fontweight="bold", loc="left")
        ax2.set_xlabel(f"{b_name} 日收益率 (%)")
        ax2.set_ylabel(f"{spec['name']} 日收益率 (%)")
        ax2.legend(fontsize=8, frameon=False)
        _style_ax(ax2)

        ax3 = axes[1, 0]
        ex_curve = s_norm - b_norm
        ax3.plot(dt_x, ex_curve, color="#0b7583", lw=1.9, label=f"相对{b_name}累计超额 ({ev['excess_window_pct']:+.2f}%)")
        ax3.fill_between(dt_x, 0, ex_curve, color="#0b7583", alpha=0.14)
        ax3.axhline(0, color="#444", ls="--", lw=0.9)
        ax3.set_title("③ 行业相对大盘累计超额收益曲线（>0 跑赢 / <0 跑输）", fontsize=10.5, fontweight="bold", loc="left")
        ax3.set_ylabel("超额百分点")
        ax3.legend(fontsize=8.2, frameon=False)
        _style_ax(ax3)

        ax4 = axes[1, 1]
        tail_s = s_close.loc[common].tail(45)
        ax4.plot(pd.to_datetime(tail_s.index), tail_s.to_numpy(dtype=float), color="#1f4e79", lw=1.8, label="近期行业指数")
        if fc.get("ok"):
            frows = fc["forecast"]
            fx = pd.to_datetime([tail_s.index[-1]] + [r["date"] for r in frows])
            fy = [float(tail_s.iloc[-1])] + [float(r["point"]) for r in frows]
            flo = [float(tail_s.iloc[-1])] + [float(r["ci95_low"]) for r in frows]
            fhi = [float(tail_s.iloc[-1])] + [float(r["ci95_high"]) for r in frows]
            ax4.plot(fx, fy, color="#d1495b", lw=2.0, ls="--", marker="o", ms=3.5, label=f"最优模型({fc['best_raw_model']}) 5日预测")
            ax4.fill_between(fx, flo, fhi, color="#d1495b", alpha=0.15, label="95% 预测参考带")
        ax4.set_title("④ 近期走势与五模型样本外选优短期预测", fontsize=10.5, fontweight="bold", loc="left")
        ax4.set_ylabel("指数点位")
        ax4.legend(fontsize=7.8, frameon=False)
        _style_ax(ax4)

        fig.suptitle(f"{spec['name']} · 跑赢大盘检验、Alpha/Beta 回归与多模型预测", fontsize=12.5, fontweight="bold", y=0.99)
        fig.tight_layout(rect=[0, 0, 1, 0.965])
        fig.savefig(fig_path, dpi=125)
        plt.close(fig)

    win_today = "**跑赢**" if ev["outperformed_today_vs_bench"] else "**跑输**"
    sh_txt = (
        f"；相对上证指数（`{ev['sh_1d_pct']:+.2f}%`）单日{'跑赢' if ev['outperformed_today_vs_sh'] else '跑输'} **{ev['excess_1d_vs_sh_pct']:+.2f} 个百分点**"
        if ev.get("excess_1d_vs_sh_pct") is not None else ""
    )
    mtd_txt = (
        f"`{ev['mtd_month']}` 本月以来累计 **{ev['mtd_return_pct']:+.2f}%**（同期{b_name} `{ev['mtd_bench_pct']:+.2f}%`，当月超额 **{ev['excess_mtd_pct']:+.2f} 个百分点**）；"
        if ev.get("excess_mtd_pct") is not None else ""
    )
    bullets = [
        f"- **今日是否跑赢大盘**：截至 `{ev['date']}`，**{spec['name']}** 收于 **{ev['close']}** 点，最新单日 **{ev['ret_1d_pct']:+.2f}%**，"
        f"当日{win_today}{b_name}（`{ev['bench_1d_pct']:+.2f}%`）**{ev['excess_1d_vs_bench_pct']:+.2f} 个百分点**{sh_txt}。",
        f"- **当月与区间持续性**：{mtd_txt}近 {ev['n']} 个交易日累计 **{ev['ret_window_pct']:+.2f}%**，相对{b_name}累计超额 **{ev['excess_window_pct']:+.2f} 个百分点**。",
        f"- **行业 Alpha 与 Beta（OLS-HAC 回归）**：相对{b_name}弹性 **$\\beta = {ev['beta']:.2f}$**（$R^2={ev['r2']:.2f}$），"
        f"日均 **$\\alpha = {ev['alpha_daily_pct']:+.3f}\\%$**（年化 **{ev['alpha_ann_pct']:+.2f}%**，$p={ev['alpha_p_value']:.3f}$）。",
    ]
    if fc.get("ok"):
        bullets.append(
            f"- **状态聚类与多模型短期预测**：当前处于 **「{regime.get('current_regime', '常态波动')}」**；"
            f"5 类模型样本外测试最优为 **{fc['best_model']}**（RMSE={fc['best_rmse']}），未来 5 日预测中枢 **{fc['forecast'][-1]['point']}**（95% 区间 `[{fc['forecast'][-1]['ci95_low']}, {fc['forecast'][-1]['ci95_high']}]`）。"
        )

    md = "\n\n".join([
        f"### 📡 {spec['name']} vs 大盘超额收益与回归结论",
        "\n".join(bullets),
        f"![{spec['name']}行业诊断图]({fig_rel})",
        f"> 数据来源：{sec_src}；基准：{b_src}。单日跑赢反映当日强弱，持续性请结合上方区间超额与回归 Alpha 显著性判断。复算存档：`hub_runs/{rid}/`。",
    ])

    payload = {
        "ok": True,
        "kind": "sector_diagnosis",
        "status": "complete",
        "run_id": rid,
        "figure": fig_id,
        "figure_url": fig_rel,
        "sector": ev,
        "capm": {"alpha_daily_pct": ev["alpha_daily_pct"], "alpha_ann_pct": ev["alpha_ann_pct"],
                 "alpha_p_value": ev["alpha_p_value"], "beta": ev["beta"], "r2": ev["r2"], "n": ev["n"]},
        "forecast": fc if fc.get("ok") else None,
        "regime": {k: v for k, v in regime.items() if k != "points"},
        "markdown": md,
    }
    (out_dir / "daily_result.json").write_text(json.dumps(payload, ensure_ascii=False, indent=2, default=str), encoding="utf-8")
    say("done_daily", "done", f"{spec['name']} 行业 vs 大盘对比完成")
    return payload


def run_daily_auto(
    message: str,
    project_root: Path,
    *,
    intent: str,
    parsed: dict | None = None,
    offline: bool = False,
    today: dt.date | None = None,
    emit=None,
) -> dict[str, Any]:
    """Dispatch a daily-mode query to the right visual engine."""
    if intent == "market":
        sec_names = [s["name"] for s in symbols.resolve_sectors_from_text(message)]
        return run_market_overview(project_root, offline=offline, sectors=sec_names or None, today=today, emit=emit)
    if intent == "sector":
        sec_hits = symbols.resolve_sectors_from_text(message)
        target_sec = sec_hits[0]["instrument"] if sec_hits else message
        return run_sector_diagnosis(target_sec, project_root, offline=offline, today=today, emit=emit)
    if intent == "stock":
        return run_stock_diagnosis(message, project_root, offline=offline, today=today, emit=emit)
    return run_series_forecast(message, project_root, offline=offline, today=today, emit=emit)
