"""Source adapters. Each returns a tidy frame: date (ISO), value (float), plus
optional period / region / available_at columns. Adapters never fill gaps.
"""
from __future__ import annotations

import datetime as dt
import io
import re

import pandas as pd

from . import cn_extra, http


class SourceError(Exception):
    pass


def _ak():
    import os
    if os.environ.get("ECON_AGENT_NO_NETWORK"):
        raise SourceError("network disabled by ECON_AGENT_NO_NETWORK")
    try:
        import akshare as ak  # noqa: PLC0415
    except Exception as exc:  # noqa: BLE001
        raise SourceError(f"akshare unavailable: {type(exc).__name__}")
    return ak


def _iso(series) -> pd.Series:
    return pd.to_datetime(series, errors="coerce").dt.strftime("%Y-%m-%d")


def _num(series) -> pd.Series:
    return pd.to_numeric(series, errors="coerce").astype(float)


def _tidy(dates, values, **extra) -> pd.DataFrame:
    out = pd.DataFrame({"date": list(dates), "value": list(_num(pd.Series(list(values))))})
    for k, v in extra.items():
        out[k] = list(v) if not isinstance(v, str) else v
    out = out.dropna(subset=["date", "value"])
    return out.sort_values("date").drop_duplicates("date", keep="last").reset_index(drop=True)


# ---- period label parsing -------------------------------------------------

_MONTH_RE = re.compile(r"(\d{4})\s*年\s*(\d{1,2})\s*月")
_QUARTER_WORD = {"一": 1, "二": 2, "三": 3, "四": 4, "1": 1, "2": 2, "3": 3, "4": 4}
_QUARTER_RE = re.compile(r"(\d{4})\s*年\s*第\s*(?:1\s*-\s*)?([1-4一二三四])\s*季度")
_YEAR_RE = re.compile(r"^(\d{4})\s*年?$")


def period_end(label: str) -> tuple[str, str] | None:
    """Map a Chinese period label to (period, ISO period-end date)."""
    s = str(label).strip()
    m = _QUARTER_RE.search(s)
    if m:
        y, q = int(m.group(1)), _QUARTER_WORD[m.group(2)]
        end = pd.Timestamp(year=y, month=3 * q, day=1) + pd.offsets.MonthEnd(0)
        return f"{y}Q{q}", end.strftime("%Y-%m-%d")
    m = _MONTH_RE.search(s)
    if m:
        y, mo = int(m.group(1)), int(m.group(2))
        end = pd.Timestamp(year=y, month=mo, day=1) + pd.offsets.MonthEnd(0)
        return f"{y}-{mo:02d}", end.strftime("%Y-%m-%d")
    m = re.fullmatch(r"(\d{4})(\d{2})", s)
    if m:
        y, mo = int(m.group(1)), int(m.group(2))
        end = pd.Timestamp(year=y, month=mo, day=1) + pd.offsets.MonthEnd(0)
        return f"{y}-{mo:02d}", end.strftime("%Y-%m-%d")
    m = _YEAR_RE.match(s)
    if m:
        return m.group(1), f"{m.group(1)}-12-31"
    return None


def _periodic(labels, values, **extra) -> pd.DataFrame:
    rows = []
    vals = list(values)
    extras = {k: (list(v) if not isinstance(v, str) else [v] * len(vals)) for k, v in extra.items()}
    for i, lab in enumerate(labels):
        pe = period_end(lab)
        if pe is None:
            continue
        row = {"period": pe[0], "date": pe[1], "value": vals[i]}
        for k, v in extras.items():
            row[k] = v[i]
        rows.append(row)
    if not rows:
        raise SourceError("no parseable period labels")
    out = pd.DataFrame(rows)
    out["value"] = _num(out["value"])
    out = out.dropna(subset=["value"])
    return out.sort_values("date").drop_duplicates("date", keep="last").reset_index(drop=True)


# ---- akshare adapters -----------------------------------------------------

def cgb_curve(start: str, end: str, tenor: str = "10年", curve: str = "中债国债收益率曲线") -> pd.DataFrame:
    """ChinaBond yield curve via akshare; the endpoint caps one call at about a year."""
    ak = _ak()
    parts = []
    s = pd.Timestamp(start)
    e = pd.Timestamp(end)
    while s <= e:
        chunk_end = min(s + pd.Timedelta(days=360), e)
        raw = ak.bond_china_yield(start_date=s.strftime("%Y%m%d"), end_date=chunk_end.strftime("%Y%m%d"))
        if raw is not None and len(raw):
            parts.append(raw[raw["曲线名称"] == curve])
        s = chunk_end + pd.Timedelta(days=1)
    if not parts:
        raise SourceError("empty response")
    raw = pd.concat(parts)
    if tenor not in raw.columns:
        raise SourceError(f"tenor {tenor} not in curve columns {list(raw.columns)}")
    return _tidy(_iso(raw["日期"]), raw[tenor])


def em_cn_us_yield(start: str, end: str, column: str) -> pd.DataFrame:
    raw = _ak().bond_zh_us_yield_em(start_date=start.replace("-", ""))
    if column not in raw.columns:
        raise SourceError(f"column {column} missing")
    return _tidy(_iso(raw["日期"]), raw[column])


def futures_daily(start: str, end: str, symbol: str) -> pd.DataFrame:
    raw = _ak().futures_zh_daily_sina(symbol=symbol)
    return _tidy(_iso(raw["date"]), raw["close"])


def futures_main(start: str, end: str, symbol: str) -> pd.DataFrame:
    raw = _ak().futures_main_sina(symbol=symbol)
    return _tidy(_iso(raw["日期"]), raw["收盘价"])


def cffex_option_daily(start: str, end: str, symbol: str) -> pd.DataFrame:
    raw = _ak().option_cffex_hs300_daily_sina(symbol=symbol)
    return _tidy(_iso(raw["date"]), raw["close"])


def shibor(start: str, end: str, indicator: str = "3月") -> pd.DataFrame:
    raw = _ak().interest_rate_interbank_em(market="上海银行同业拆借市场", symbol="Shibor人民币", indicator=indicator)
    return _tidy(_iso(raw["报告日"]), raw["利率"])


def ifind_edb(start: str, end: str, indicator: str) -> pd.DataFrame:
    """One iFinD EDB indicator. Only reachable when this request carries the user's session."""
    from . import ifind

    session = ifind.current()
    if session is None:
        raise SourceError("未连接 iFinD")
    return session.edb(indicator, start, end)


def lpr(start: str, end: str, column: str = "1年期LPR") -> pd.DataFrame:
    raw = _ak().interest_rate_lpr_em()
    return _tidy(_iso(raw["日期"]), raw[column])


def rrr(start: str, end: str) -> pd.DataFrame:
    raw = _ak().macro_china_reserve_requirement_ratio()
    dates = pd.to_datetime(raw["生效时间"].astype(str).str.replace(r"[年月]", "-", regex=True).str.replace("日", ""),
                           errors="coerce").dt.strftime("%Y-%m-%d")
    return _tidy(dates, raw["大型金融机构-调整后"])


def fx_daily(start: str, end: str, symbol: str = "USDCNH") -> pd.DataFrame:
    raw = _ak().fx_hist_em(symbol=symbol)
    return _tidy(_iso(raw["日期"]), raw["最新价"])


def fx_central_parity(start: str, end: str, currency: str = "美元") -> pd.DataFrame:
    raw = _ak().fx_central_parity_safe()
    return _tidy(_iso(raw["日期"]), _num(raw[currency]) / 100.0)


def stock_valuation(symbol: str) -> pd.DataFrame:
    """Daily 总市值（亿元）and 市净率 history for one A-share, from Baidu valuation (akshare).

    Returns columns date, market_cap_yi, pb. book_equity (亿元) = market_cap_yi / pb.
    The PB series uses the latest reported book value, so it is not strictly point-in-time;
    label it as such wherever it enters a regression.
    """
    ak = _ak()
    out = None
    for ind, name in (("总市值", "market_cap_yi"), ("市净率", "pb")):
        raw = ak.stock_zh_valuation_baidu(symbol=str(symbol).zfill(6), indicator=ind, period="全部")
        df = _tidy(_iso(raw["date"]), _num(raw["value"])).rename(columns={"value": name})
        out = df if out is None else out.merge(df, on="date", how="outer")
    return out.sort_values("date").drop_duplicates("date", keep="last").reset_index(drop=True)


def equity_daily(start: str, end: str, symbol: str) -> pd.DataFrame:
    from ..providers import RequestRow
    from ..providers.akshare_provider import AkshareProvider

    res = AkshareProvider().fetch(RequestRow("x", symbol, "equity", start, end, required=False))
    extra = {c: res.frame[c] for c in ("open", "high", "low", "volume", "amount", "turnover", "amplitude", "pct_chg")
             if c in res.frame.columns}
    return _tidy(res.frame["date"], res.frame["close"], **extra)


def index_daily(start: str, end: str, symbol: str) -> pd.DataFrame:
    ak = _ak()
    fn = getattr(ak, "index_zh_daily_sina", None) or getattr(ak, "stock_zh_index_daily")
    raw = fn(symbol=symbol)
    extra = {c: _num(raw[c]) for c in ("open", "high", "low", "volume", "amount") if c in raw.columns}
    return _tidy(_iso(raw["date"]), raw["close"], **extra)


def ak_monthly(start: str, end: str, func: str, column: str, label: str = "月份",
               filter_col: str | None = None, filter_val: str | None = None, **kw) -> pd.DataFrame:
    raw = getattr(_ak(), func)(**kw)
    if filter_col:
        raw = raw[raw[filter_col].astype(str).str.strip() == filter_val]
    if column not in raw.columns:
        raise SourceError(f"column {column} missing from {func}")
    extra = {}
    if "发布时间" in raw.columns:
        extra["available_at"] = _iso(raw["发布时间"])
    elif "发布日期" in raw.columns:
        extra["available_at"] = _iso(raw["发布日期"])
    return _periodic(raw[label].astype(str), raw[column], **extra)


def ak_dated(start: str, end: str, func: str, column: str, date_col: str,
             release_col: str | None = None, filter_col: str | None = None,
             filter_val: str | None = None, **kw) -> pd.DataFrame:
    raw = getattr(_ak(), func)(**kw)
    if filter_col:
        raw = raw[raw[filter_col].astype(str).str.strip() == filter_val]
    extra = {"available_at": _iso(raw[release_col])} if release_col else {}
    return _tidy(_iso(raw[date_col]), raw[column], **extra)


def nbs(start: str, end: str, kind: str, path: str, indicator: str | None = None,
        region: str | None = None, row_contains: str | None = None) -> pd.DataFrame:
    """National Bureau of Statistics catalogue (national or provincial).

    akshare returns a wide frame: rows are indicators (or regions), columns are
    period labels. We keep one row and turn it into a periodic series.
    """
    years = max(3, pd.Timestamp(end).year - pd.Timestamp(start).year + 1)
    period = f"{pd.Timestamp(start).year}-"
    raw = _ak().macro_china_nbs_region(kind=kind, path=path, indicator=indicator, region=region, period=period) \
        if kind.startswith(("分省", "主要城市")) else \
        _ak().macro_china_nbs_nation(kind=kind, path=path, period=f"LAST{years * (12 if '月' in kind else 4 if '季' in kind else 1)}")
    if raw is None or raw.empty:
        raise SourceError("empty response")
    raw.index = [str(i).strip() for i in raw.index]
    if row_contains:
        hits = [i for i in raw.index if row_contains in i]
        if not hits:
            raise SourceError(f"row {row_contains!r} not in {list(raw.index)[:8]}")
        row = raw.loc[hits[0]]
    else:
        row = raw.iloc[0]
    return _periodic(list(row.index), list(row.values), region=region or "全国")


def nbs_cross_section(kind: str, path: str, indicator: str, period: str = "LAST3") -> pd.DataFrame:
    """All provinces for one indicator: long frame with region, period, value."""
    raw = _ak().macro_china_nbs_region(kind=kind, path=path, indicator=indicator, region=None, period=period)
    rows = []
    for region, rec in raw.iterrows():
        for lab, v in rec.items():
            pe = period_end(lab)
            if pe:
                rows.append({"region": str(region).strip(), "period": pe[0], "date": pe[1], "value": v})
    out = pd.DataFrame(rows)
    out["value"] = _num(out["value"])
    return out.dropna(subset=["value"]).reset_index(drop=True)


# ---- HTTP adapters ---------------------------------------------------------

def fred(start: str, end: str, series: str) -> pd.DataFrame:
    resp = http.get("https://fred.stlouisfed.org/graph/fredgraph.csv",
                    params={"id": series, "cosd": start, "coed": end}, timeout=25, retries=0)
    if resp.status_code != 200:
        raise SourceError(f"HTTP {resp.status_code}")
    raw = pd.read_csv(io.StringIO(resp.text))
    col = [c for c in raw.columns if c.upper() != "DATE" and c.lower() != "observation_date"][0]
    return _tidy(_iso(raw.iloc[:, 0]), raw[col])


def world_bank(start: str, end: str, indicator: str, country: str = "CHN") -> pd.DataFrame:
    resp = http.get(f"https://api.worldbank.org/v2/country/{country}/indicator/{indicator}",
                    params={"format": "json", "per_page": 200,
                            "date": f"{pd.Timestamp(start).year}:{pd.Timestamp(end).year}"}, timeout=30)
    data = resp.json()
    if not isinstance(data, list) or len(data) < 2 or not data[1]:
        raise SourceError("empty response")
    return _periodic([r["date"] for r in data[1]], [r["value"] for r in data[1]], region=country)


def house_price_70city(
    start: str,
    end: str,
    city: str = "全国",
    metric: str = "新建商品住宅价格指数-定基",
) -> pd.DataFrame:
    """NBS 70-city residential price index (nationwide basket mean by default, or a specific city)."""
    ak = _ak()
    if city and city != "全国":
        pair_second = "上海" if city == "北京" else "北京"
        raw = ak.macro_china_new_house_price(city_first=city, city_second=pair_second)
        if raw is None or raw.empty:
            raise SourceError(f"no 70-city house price data for {city}")
        sub = raw[raw["城市"].astype(str).str.strip() == city]
        if sub.empty:
            raise SourceError(f"city {city!r} not in NBS 70-city list")
        if metric not in sub.columns:
            raise SourceError(f"column {metric!r} missing")
        return _tidy(_iso(sub["日期"]), sub[metric], region=city)

    # Nationwide representative NBS Tier-1/2/3 basket (12 major cities across 6 regions)
    pairs = [
        ("北京", "上海"),
        ("广州", "深圳"),
        ("成都", "武汉"),
        ("杭州", "南京"),
        ("重庆", "西安"),
        ("天津", "长沙"),
    ]
    frames = []
    for c1, c2 in pairs:
        try:
            part = ak.macro_china_new_house_price(city_first=c1, city_second=c2)
            if part is not None and not part.empty and metric in part.columns:
                frames.append(part[["日期", "城市", metric]])
        except Exception:
            continue
    if not frames:
        raise SourceError("unable to fetch NBS 70-city house price basket")
    all_df = pd.concat(frames, ignore_index=True).drop_duplicates(subset=["日期", "城市"])
    all_df["dt"] = _iso(all_df["日期"])
    all_df["val"] = _num(all_df[metric])
    all_df = all_df.dropna(subset=["dt", "val"])
    # Require at least half of fetched cities in a month so partial release dates do not distort mean
    max_cities = int(all_df.groupby("dt")["城市"].nunique().max() or 1)
    min_cities = max(1, max_cities // 2)
    grp = all_df.groupby("dt").agg(val=("val", "mean"), n_cities=("城市", "nunique")).reset_index()
    grp = grp[grp["n_cities"] >= min_cities]
    if grp.empty:
        raise SourceError("insufficient city coverage in house price basket")
    return _tidy(grp["dt"], grp["val"], region="全国")


def real_estate_climate(start: str, end: str) -> pd.DataFrame:
    """NBS National Real Estate Climate Index (国房景气指数)."""
    raw = _ak().macro_china_real_estate()
    if raw is None or raw.empty:
        raise SourceError("empty real estate climate response")
    return _tidy(_iso(raw["日期"]), raw["最新值"], region="全国")


def nbs_cpi_category(start: str, end: str, category_keyword: str = "衣着", as_yoy_pct: bool = True) -> pd.DataFrame:
    """NBS monthly CPI sub-category YoY% (converted from 上年同月=100 index to YoY % change)."""
    last_err: Exception | None = None
    candidate_paths = (
        "价格指数 > 居民消费价格分类指数(上年同月=100)",
        "价格 > 居民消费价格分类指数(上年同月=100)",
        "价格指数 > 居民消费价格分类指数(2016-) > 居民消费价格分类指数(上年同月=100)",
    )
    for p in candidate_paths:
        try:
            df = nbs(start, end, kind="月度数据", path=p, row_contains=category_keyword)
            if df is not None and not df.empty:
                out = df.copy()
                if as_yoy_pct:
                    # NBS publishes 上年同月=100; convert strictly to YoY % = index - 100
                    med = float(out["value"].median())
                    if 60.0 <= med <= 150.0:
                        out["value"] = (out["value"] - 100.0).round(4)
                return out
        except Exception as exc:  # noqa: BLE001
            last_err = exc
            continue
    raise SourceError(f"NBS CPI category {category_keyword!r} unavailable: {last_err}")


REGISTRY = {f.__name__: f for f in (
    cgb_curve, em_cn_us_yield, futures_daily, futures_main, cffex_option_daily, shibor, lpr, rrr,
    fx_daily, fx_central_parity, equity_daily, index_daily, ak_monthly, ak_dated, nbs, fred, world_bank,
    house_price_70city, real_estate_climate, nbs_cpi_category,
    cn_extra.sw_index, cn_extra.city_gdp, cn_extra.sse_atm_iv, cn_extra.index_spread,
    cn_extra.industry_momentum, cn_extra.ifind_index, ifind_edb,
)}


def today() -> str:
    return dt.date.today().isoformat()
