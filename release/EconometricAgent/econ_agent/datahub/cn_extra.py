"""SW industry indices, major-city statistics, SSE option implied volatility and
A-share long-short factor proxies. Every series is date/value; nothing is filled.
"""
from __future__ import annotations

import datetime as dt
from concurrent.futures import ThreadPoolExecutor

import pandas as pd

SW_INDUSTRIES = {
    "801010": "农林牧渔", "801030": "基础化工", "801040": "钢铁", "801050": "有色金属", "801080": "电子",
    "801110": "家用电器", "801120": "食品饮料", "801130": "纺织服饰", "801140": "轻工制造", "801150": "医药生物",
    "801160": "公用事业", "801170": "交通运输", "801180": "房地产", "801200": "商贸零售", "801210": "社会服务",
    "801230": "综合", "801710": "建筑材料", "801720": "建筑装饰", "801730": "电力设备", "801740": "国防军工",
    "801750": "计算机", "801760": "传媒", "801770": "通信", "801780": "银行", "801790": "非银金融",
    "801880": "汽车", "801890": "机械设备", "801950": "煤炭", "801960": "石油石化", "801970": "环保",
    "801980": "美容护理",
}

# NBS "main cities" (municipalities are handled as provinces by the planner).
MAIN_CITIES = (
    "石家庄", "太原", "呼和浩特", "沈阳", "大连", "长春", "哈尔滨", "南京", "杭州", "宁波", "合肥", "福州", "厦门",
    "南昌", "济南", "青岛", "郑州", "武汉", "长沙", "广州", "深圳", "南宁", "海口", "成都", "贵阳", "昆明", "拉萨",
    "西安", "兰州", "西宁", "银川", "乌鲁木齐",
)

# Cities people ask about that the free NBS city tables do not cover.
UNCOVERED_CITIES = ("苏州", "无锡", "佛山", "东莞", "泉州", "南通", "常州", "烟台", "唐山", "温州", "襄阳", "宜昌",
                    "洛阳", "芜湖", "珠海", "惠州", "中山", "江门", "汕头", "绍兴", "嘉兴", "徐州", "潍坊", "赣州")


def _ak():
    from .fetchers import _ak as ak
    return ak()


def sw_index(start: str, end: str, code: str) -> pd.DataFrame:
    from .fetchers import _iso, _tidy

    raw = _ak().index_hist_sw(symbol=code, period="day")
    return _tidy(_iso(raw["日期"]), raw["收盘"])


def city_gdp(start: str, end: str, region: str) -> pd.DataFrame:
    from .fetchers import SourceError, _periodic

    raw = _ak().macro_china_nbs_region(kind="主要城市年度数据", path="国民经济核算", indicator=None,
                                       region=region, period=f"{pd.Timestamp(start).year}-")
    hits = [i for i in raw.index if str(i).startswith("地区生产总值") and "亿元" in str(i)]
    if not hits:
        raise SourceError(f"主要城市年度数据没有 {region} 的地区生产总值")
    row = raw.loc[hits[0]]
    return _periodic(list(row.index), list(row.values), region=region)


def _expiry(yymm: str) -> dt.date:
    """SSE ETF options expire on the fourth Wednesday (holiday shifts ignored)."""
    first = dt.date(2000 + int(yymm[:2]), int(yymm[2:]), 1)
    return first + dt.timedelta(days=(2 - first.weekday()) % 7 + 21)


def atm_iv(table: pd.DataFrame, underlying: str, day: str) -> float | None:
    """Near-month (at least 7 days left) at-the-money IV in %: mean of the call and
    put whose |delta| is closest to 0.5, as reported by the exchange."""
    t = table[table["合约交易代码"].astype(str).str.startswith(underlying)].copy()
    t["iv"] = pd.to_numeric(t["隐含波动率"], errors="coerce")
    t["gap"] = (pd.to_numeric(t["Delta"], errors="coerce").abs() - 0.5).abs()
    t = t[(t["iv"] > 0) & t["gap"].notna()]
    code = t["合约交易代码"].astype(str)
    t = t.assign(cp=code.str[6], yymm=code.str[7:11])
    today = dt.date.fromisoformat(day)
    for month in sorted(t["yymm"].unique()):
        if (_expiry(month) - today).days < 7:
            continue
        m = t[(t["yymm"] == month) & (t["gap"] <= 0.25)]
        if set(m["cp"]) >= {"C", "P"}:
            return float(m.loc[m.groupby("cp")["gap"].idxmin(), "iv"].mean() * 100)
    return None


def sse_atm_iv(start: str, end: str, underlying: str) -> pd.DataFrame:
    from .fetchers import SourceError

    ak = _ak()
    cal = ak.index_zh_daily_sina(symbol="sh000300")["date"]
    days = [d for d in pd.to_datetime(cal).dt.strftime("%Y-%m-%d") if start <= d <= end]

    def one(day):
        try:
            v = atm_iv(ak.option_risk_indicator_sse(date=day.replace("-", "")), underlying, day)
        except Exception:  # noqa: BLE001 - a missing day stays missing
            return None
        return None if v is None else (day, v)

    with ThreadPoolExecutor(max_workers=4) as pool:
        rows = [r for r in pool.map(one, days) if r]
    if not rows:
        raise SourceError("上交所期权风险指标没有可用的隐含波动率")
    return pd.DataFrame(rows, columns=["date", "value"])


def spread_nav(long: pd.DataFrame, short: pd.DataFrame) -> pd.DataFrame:
    """NAV (base 100) of daily long-minus-short returns on common dates."""
    m = long.merge(short, on="date", suffixes=("_l", "_s")).sort_values("date")
    r = m["value_l"].pct_change() - m["value_s"].pct_change()
    return pd.DataFrame({"date": m["date"], "value": 100 * (1 + r.fillna(0)).cumprod()}).reset_index(drop=True)


def index_spread(start: str, end: str, long: str, short: str) -> pd.DataFrame:
    from .fetchers import index_daily

    def clip(f):
        return f[(f["date"] >= start) & (f["date"] <= end)]

    return spread_nav(clip(index_daily(start, end, long)), clip(index_daily(start, end, short)))


def momentum_nav(prices: pd.DataFrame, lookback: int = 252, skip: int = 21, quantile: float = 0.2) -> pd.Series:
    """Monthly rebalanced 12-1 momentum, long top / short bottom bucket, equal weight.
    Weights chosen at a month end apply from the next trading day."""
    px = prices.sort_index()
    ret = px.pct_change(fill_method=None)
    signal = px.shift(skip) / px.shift(lookback) - 1
    month = px.index.to_period("M")
    month_end = pd.Series(month, index=px.index).ne(pd.Series(month, index=px.index).shift(-1))
    month_end.iloc[-1] = False  # the last row is never a rebalance: its month may be unfinished
    weights = pd.DataFrame(float("nan"), index=px.index, columns=px.columns)
    for day in px.index[month_end.to_numpy()]:
        s = signal.loc[day].dropna()
        k = int(len(s) * quantile)
        if k < 1:
            continue
        order = s.sort_values()
        w = pd.Series(0.0, index=px.columns)
        w[order.index[-k:]] = 1 / k
        w[order.index[:k]] = -1 / k
        weights.loc[day] = w
    held = weights.ffill().shift(1)
    live = held.notna().all(axis=1)
    daily = (held * ret).sum(axis=1)[live]
    return 100 * (1 + daily).cumprod()


def industry_momentum(start: str, end: str) -> pd.DataFrame:
    from .fetchers import SourceError

    history = (pd.Timestamp(start) - pd.DateOffset(months=15)).strftime("%Y-%m-%d")

    def one(code):
        f = sw_index(history, end, code)
        return code, f.set_index(pd.to_datetime(f["date"]))["value"]

    with ThreadPoolExecutor(max_workers=4) as pool:
        series = dict(pool.map(one, SW_INDUSTRIES))  # any missing industry fails the factor
    px = pd.DataFrame(series)
    nav = momentum_nav(px[(px.index >= history) & (px.index <= end)])
    nav = nav[nav.index >= start]
    if nav.empty:
        raise SourceError("行业动量因子历史不足（需要约 13 个月）")
    return pd.DataFrame({"date": nav.index.strftime("%Y-%m-%d"), "value": nav.to_numpy()})


# ---- iFinD adapters (only used when the current user connected an account) ----

def ifind_index(start: str, end: str, code: str) -> pd.DataFrame:
    from . import ifind
    from .fetchers import SourceError

    session = ifind.current()
    if session is None:
        raise SourceError("未连接 iFinD")
    return session.history(code, start, end)
