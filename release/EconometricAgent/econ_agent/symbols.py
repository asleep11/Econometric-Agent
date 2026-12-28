"""A-share instrument resolver, broad/industry indices, and peer-group directory."""
from __future__ import annotations

import json
import os
from pathlib import Path
import re

_ASHARE_MAP: dict[str, str] | None = None
_ASHARE_PAIRS: list[tuple[int, str, str]] | None = None
_AMBIGUOUS_BARE_STOCK_NAMES = frozenset({"机器人", "中国软件", "中国医药"})


def _load_ashare_names() -> dict[str, str]:
    """Return {6-digit code: official Chinese name} for 5500+ A-share equities."""
    global _ASHARE_MAP
    if _ASHARE_MAP is not None:
        return _ASHARE_MAP
    path = Path(__file__).resolve().parent / "datahub" / "a_share_names.json"
    try:
        raw = json.loads(path.read_text(encoding="utf-8"))
        _ASHARE_MAP = {str(k).strip(): str(v).strip() for k, v in raw.items() if len(str(k).strip()) == 6 and str(v).strip()}
    except Exception:  # noqa: BLE001
        _ASHARE_MAP = {}
    return _ASHARE_MAP


def _ashare_name_pairs() -> list[tuple[int, str, str]]:
    global _ASHARE_PAIRS
    if _ASHARE_PAIRS is not None:
        return _ASHARE_PAIRS
    pairs = [(len(name), name, code) for code, name in _load_ashare_names().items() if len(name) >= 3]
    pairs.sort(key=lambda x: (-x[0], x[2]))
    _ASHARE_PAIRS = pairs
    return _ASHARE_PAIRS


def find_ashare_mentions(text: str, *, max_hits: int = 5) -> list[tuple[str, str]]:
    """Find A-share equities mentioned by Chinese name in `text`, returning [(canonical_symbol, name), ...]."""
    t = str(text or "")
    if not t.strip():
        return []
    tl = t.lower()
    results: list[tuple[str, str]] = []
    seen_codes: set[str] = set()
    matched_spans: list[tuple[int, int]] = []

    # 1. Curated STOCKS aliases first
    alias_pairs = [(len(a), a, code, meta["name"]) for code, meta in STOCKS.items() for a in [meta["name"], *meta["aliases"]]]
    for _, alias, code, official in sorted(alias_pairs, key=lambda x: -x[0]):
        idx = tl.find(alias.lower())
        if idx < 0 or code[:6] in seen_codes:
            continue
        span = (idx, idx + len(alias))
        if any(not (span[1] <= s0 or span[0] >= s1) for s0, s1 in matched_spans):
            continue
        seen_codes.add(code[:6])
        matched_spans.append(span)
        results.append((code, official))
        if len(results) >= max_hits:
            return results

    # 2. Full 5500+ A-share official names
    for _, name, code6 in _ashare_name_pairs():
        if code6 in seen_codes:
            continue
        if name in _AMBIGUOUS_BARE_STOCK_NAMES and not re.search(rf"{re.escape(name)}\s*(?:股票|个股|股份)", t):
            continue
        idx = tl.find(name.lower())
        if idx < 0:
            continue
        span = (idx, idx + len(name))
        if any(not (span[1] <= s0 or span[0] >= s1) for s0, s1 in matched_spans):
            continue
        seen_codes.add(code6)
        matched_spans.append(span)
        results.append((normalize_symbol(code6, default_asset_class="equity"), name))
        if len(results) >= max_hits:
            break
    return results

INDICES: dict[str, dict] = {
    "000300.SH": {"name": "沪深300", "aliases": ["沪深300", "hs300", "csi300", "宽基指数", "000300.SH", "000300"], "asset_class": "index"},
    "000001.SH": {"name": "上证指数", "aliases": ["上证指数", "上证综指", "沪指", "000001.SH"], "asset_class": "index"},
    "399001.SZ": {"name": "深证成指", "aliases": ["深证成指", "深成指", "399001.SZ", "399001"], "asset_class": "index"},
    "399006.SZ": {"name": "创业板指", "aliases": ["创业板指", "创业板", "399006.SZ", "399006"], "asset_class": "index"},
    "000905.SH": {"name": "中证500", "aliases": ["中证500", "csi500", "000905.SH", "000905"], "asset_class": "index"},
    "000852.SH": {"name": "中证1000", "aliases": ["中证1000", "csi1000", "000852.SH", "000852"], "asset_class": "index"},
    "000688.SH": {"name": "科创50", "aliases": ["科创50", "000688.SH", "000688"], "asset_class": "index"},
}

INDUSTRY_INDICES: dict[str, dict] = {
    "801770.SW": {"name": "申万通信", "em_board": "通信设备", "aliases": ["申万通信", "通信行业", "通信板块", "通信", "光模块", "通信设备", "通信服务", "电信", "5G"], "sector": "communication"},
    "801080.SW": {"name": "申万电子", "em_board": "半导体", "aliases": ["申万电子", "电子行业", "电子板块", "电子", "半导体", "芯片", "消费电子", "光学光电子"], "sector": "electronics"},
    "801750.SW": {"name": "申万计算机", "em_board": "软件开发", "aliases": ["申万计算机", "计算机行业", "计算机板块", "计算机", "软件", "软件开发", "人工智能", "AI", "算力", "信创"], "sector": "computer"},
    "801760.SW": {"name": "申万传媒", "em_board": "文化传媒", "aliases": ["申万传媒", "传媒行业", "传媒板块", "传媒", "文化传媒", "游戏", "影视"], "sector": "media"},
    "801730.SW": {"name": "申万电力设备", "em_board": "电池", "aliases": ["申万电力设备", "电力设备", "新能源", "新能源行业", "光伏", "光伏设备", "锂电", "电池", "风电", "储能"], "sector": "power_equip"},
    "801780.SW": {"name": "申万银行", "em_board": "银行", "aliases": ["申万银行", "银行行业", "银行板块", "银行"], "sector": "bank"},
    "801790.SW": {"name": "申万非银金融", "em_board": "证券", "aliases": ["申万非银", "非银金融", "券商", "券商板块", "证券", "保险"], "sector": "nonbank"},
    "801120.SW": {"name": "申万食品饮料", "em_board": "酿酒行业", "aliases": ["申万食品饮料", "食品饮料", "白酒", "白酒板块", "酿酒", "酿酒行业"], "sector": "food_bev"},
    "801150.SW": {"name": "申万医药生物", "em_board": "化学制药", "aliases": ["申万医药", "医药生物", "医药行业", "医药板块", "医药", "医疗", "中药", "创新药", "医疗器械"], "sector": "pharma"},
    "801880.SW": {"name": "申万汽车", "em_board": "汽车整车", "aliases": ["申万汽车", "汽车行业", "汽车板块", "汽车", "新能源车", "汽车整车", "汽车零部件"], "sector": "auto"},
    "801180.SW": {"name": "申万房地产", "em_board": "房地产开发", "aliases": ["申万房地产", "房地产行业", "地产板块", "房地产", "地产", "房地产开发"], "sector": "real_estate"},
    "801890.SW": {"name": "申万机械设备", "em_board": "专用设备", "aliases": ["申万机械", "机械设备", "机械行业", "工程机械", "通用设备", "专用设备", "机器人"], "sector": "machinery"},
    "801740.SW": {"name": "申万国防军工", "em_board": "航天航空", "aliases": ["申万军工", "国防军工", "军工行业", "军工板块", "军工", "航天航空", "船舶"], "sector": "defense"},
    "801110.SW": {"name": "申万家用电器", "em_board": "家电行业", "aliases": ["申万家电", "家用电器", "家电行业", "家电板块", "家电"], "sector": "appliance"},
    "801130.SW": {"name": "申万纺织服饰", "em_board": "纺织服装", "aliases": ["申万纺织服饰", "纺织服饰", "纺织服装", "服装行业", "服装板块"], "sector": "textile"},
    "801950.SW": {"name": "申万煤炭", "em_board": "煤炭行业", "aliases": ["申万煤炭", "煤炭行业", "煤炭板块", "煤炭"], "sector": "coal"},
    "801960.SW": {"name": "申万石油石化", "em_board": "石油行业", "aliases": ["申万石油石化", "石油石化", "石油行业", "石化", "油气"], "sector": "oil"},
    "801050.SW": {"name": "申万有色金属", "em_board": "有色金属", "aliases": ["申万有色", "有色金属", "有色行业", "有色板块", "有色", "贵金属", "小金属", "稀土"], "sector": "metals"},
    "801040.SW": {"name": "申万钢铁", "em_board": "钢铁行业", "aliases": ["申万钢铁", "钢铁行业", "钢铁板块", "钢铁"], "sector": "steel"},
    "801030.SW": {"name": "申万基础化工", "em_board": "化学制品", "aliases": ["申万化工", "基础化工", "化工行业", "化工板块", "化学制品"], "sector": "chemical"},
    "801160.SW": {"name": "申万公用事业", "em_board": "电力行业", "aliases": ["申万公用事业", "公用事业", "电力行业", "电力板块", "火电", "水电", "核电", "燃气"], "sector": "utilities"},
    "801170.SW": {"name": "申万交通运输", "em_board": "航运港口", "aliases": ["申万交运", "交通运输", "交运行业", "航运", "航运港口", "物流", "航空机场"], "sector": "transport"},
    "801720.SW": {"name": "申万建筑装饰", "em_board": "工程建设", "aliases": ["申万建筑", "建筑装饰", "建筑行业", "基建", "工程建设"], "sector": "construction"},
    "801710.SW": {"name": "申万建筑材料", "em_board": "水泥建材", "aliases": ["申万建材", "建筑材料", "建材行业", "水泥", "水泥建材"], "sector": "building_mat"},
    "801010.SW": {"name": "申万农林牧渔", "em_board": "农牧饲渔", "aliases": ["申万农业", "农林牧渔", "农业板块", "养殖", "农牧饲渔"], "sector": "agri"},
    "801140.SW": {"name": "申万轻工制造", "em_board": "造纸印刷", "aliases": ["申万轻工", "轻工制造", "造纸", "家居用品"], "sector": "light_mfg"},
    "801200.SW": {"name": "申万商贸零售", "em_board": "商业百货", "aliases": ["申万零售", "商贸零售", "零售板块", "商业百货"], "sector": "retail"},
    "801210.SW": {"name": "申万社会服务", "em_board": "旅游酒店", "aliases": ["申万社服", "社会服务", "旅游", "旅游酒店", "酒店餐饮"], "sector": "services"},
    "801970.SW": {"name": "申万环保", "em_board": "环保行业", "aliases": ["申万环保", "环保行业", "环保板块", "环保"], "sector": "env"},
    "801980.SW": {"name": "申万美容护理", "em_board": "美容护理", "aliases": ["申万美容护理", "美容护理", "医美", "化妆品"], "sector": "beauty"},
    "801230.SW": {"name": "申万综合", "em_board": "综合行业", "aliases": ["申万综合", "综合行业"], "sector": "conglomerate"},
}


def resolve_sectors_from_text(text: str) -> list[dict]:
    """Extract all Shenwan / EastMoney industry sectors mentioned in user text."""
    t = str(text or "")
    tl = t.lower()
    found: list[dict] = []
    seen: set[str] = set()
    # Sort aliases longest-first to avoid partial collisions
    pairs = []
    for code, meta in INDUSTRY_INDICES.items():
        for a in meta["aliases"]:
            pairs.append((len(a), a, code, meta))
    for _, alias, code, meta in sorted(pairs, key=lambda x: -x[0]):
        if code in seen:
            continue
        if alias.lower() in tl:
            # Avoid matching bare 'AI' inside unrelated English words
            if alias.upper() == "AI" and not re.search(r"(?<![A-Za-z])AI(?![A-Za-z])", t, re.I):
                continue
            seen.add(code)
            found.append({
                "instrument": code,
                "name": meta["name"],
                "em_board": meta.get("em_board", ""),
                "matched_alias": alias,
            })
    return found

STOCKS: dict[str, dict] = {
    # 光模块 / 通信
    "300308.SZ": {"name": "中际旭创", "aliases": ["中际旭创", "旭创"], "industry": "801770.SW", "industry_name": "申万通信", "sector": "optical"},
    "300502.SZ": {"name": "新易盛", "aliases": ["新易盛"], "industry": "801770.SW", "industry_name": "申万通信", "sector": "optical"},
    "300394.SZ": {"name": "天孚通信", "aliases": ["天孚通信", "天孚"], "industry": "801770.SW", "industry_name": "申万通信", "sector": "optical"},
    "002281.SZ": {"name": "光迅科技", "aliases": ["光迅科技", "光迅"], "industry": "801770.SW", "industry_name": "申万通信", "sector": "optical"},
    "603083.SH": {"name": "剑桥科技", "aliases": ["剑桥科技"], "industry": "801770.SW", "industry_name": "申万通信", "sector": "optical"},
    "000063.SZ": {"name": "中兴通讯", "aliases": ["中兴通讯", "中兴"], "industry": "801770.SW", "industry_name": "申万通信", "sector": "telecom_equip"},
    # 电子 / 算力
    "601138.SH": {"name": "工业富联", "aliases": ["工业富联", "富联"], "industry": "801080.SW", "industry_name": "申万电子", "sector": "ai_hw"},
    "688256.SH": {"name": "寒武纪", "aliases": ["寒武纪", "寒武纪-U"], "industry": "801080.SW", "industry_name": "申万电子", "sector": "ai_chip"},
    "688981.SH": {"name": "中芯国际", "aliases": ["中芯国际", "中芯"], "industry": "801080.SW", "industry_name": "申万电子", "sector": "ai_chip"},
    "002371.SZ": {"name": "北方华创", "aliases": ["北方华创"], "industry": "801080.SW", "industry_name": "申万电子", "sector": "ai_chip"},
    "002475.SZ": {"name": "立讯精密", "aliases": ["立讯精密", "立讯"], "industry": "801080.SW", "industry_name": "申万电子", "sector": "consumer_elec"},
    "000977.SZ": {"name": "浪潮信息", "aliases": ["浪潮信息", "浪潮"], "industry": "801750.SW", "industry_name": "申万计算机", "sector": "ai_hw"},
    # 食品饮料 / 消费
    "600519.SH": {"name": "贵州茅台", "aliases": ["贵州茅台", "茅台"], "industry": "801120.SW", "industry_name": "申万食品饮料", "sector": "baijiu"},
    "000858.SZ": {"name": "五粮液", "aliases": ["五粮液"], "industry": "801120.SW", "industry_name": "申万食品饮料", "sector": "baijiu"},
    "000568.SZ": {"name": "泸州老窖", "aliases": ["泸州老窖"], "industry": "801120.SW", "industry_name": "申万食品饮料", "sector": "baijiu"},
    "600809.SH": {"name": "山西汾酒", "aliases": ["山西汾酒", "汾酒"], "industry": "801120.SW", "industry_name": "申万食品饮料", "sector": "baijiu"},
    # 新能源 / 汽车
    "300750.SZ": {"name": "宁德时代", "aliases": ["宁德时代", "宁王"], "industry": "801730.SW", "industry_name": "申万电力设备", "sector": "battery"},
    "002594.SZ": {"name": "比亚迪", "aliases": ["比亚迪", "BYD"], "industry": "801880.SW", "industry_name": "申万汽车", "sector": "ev"},
    "300014.SZ": {"name": "亿纬锂能", "aliases": ["亿纬锂能"], "industry": "801730.SW", "industry_name": "申万电力设备", "sector": "battery"},
    "601012.SH": {"name": "隆基绿能", "aliases": ["隆基绿能", "隆基"], "industry": "801730.SW", "industry_name": "申万电力设备", "sector": "solar"},
    "600438.SH": {"name": "通威股份", "aliases": ["通威股份", "通威"], "industry": "801730.SW", "industry_name": "申万电力设备", "sector": "solar"},
    # 金融
    "000001.SZ": {"name": "平安银行", "aliases": ["平安银行"], "industry": "801780.SW", "industry_name": "申万银行", "sector": "bank"},
    "600036.SH": {"name": "招商银行", "aliases": ["招商银行", "招行"], "industry": "801780.SW", "industry_name": "申万银行", "sector": "bank"},
    "601398.SH": {"name": "工商银行", "aliases": ["工商银行", "工行"], "industry": "801780.SW", "industry_name": "申万银行", "sector": "bank"},
    "601318.SH": {"name": "中国平安", "aliases": ["中国平安", "平安"], "industry": "801790.SW", "industry_name": "申万非银金融", "sector": "nonbank"},
    "300059.SZ": {"name": "东方财富", "aliases": ["东方财富", "东财"], "industry": "801790.SW", "industry_name": "申万非银金融", "sector": "nonbank"},
    # 医药 / 计算机
    "600276.SH": {"name": "恒瑞医药", "aliases": ["恒瑞医药", "恒瑞"], "industry": "801150.SW", "industry_name": "申万医药生物", "sector": "pharma"},
    "300760.SZ": {"name": "迈瑞医疗", "aliases": ["迈瑞医疗", "迈瑞"], "industry": "801150.SW", "industry_name": "申万医药生物", "sector": "pharma"},
    "603259.SH": {"name": "药明康德", "aliases": ["药明康德", "药明"], "industry": "801150.SW", "industry_name": "申万医药生物", "sector": "pharma"},
    "002230.SZ": {"name": "科大讯飞", "aliases": ["科大讯飞", "讯飞"], "industry": "801750.SW", "industry_name": "申万计算机", "sector": "ai_soft"},
    "688111.SH": {"name": "金山办公", "aliases": ["金山办公"], "industry": "801750.SW", "industry_name": "申万计算机", "sector": "ai_soft"},
    # 房地产
    "000002.SZ": {"name": "万科A", "aliases": ["万科A", "万科"], "industry": "801180.SW", "industry_name": "申万房地产", "sector": "real_estate"},
    "600048.SH": {"name": "保利发展", "aliases": ["保利发展", "保利"], "industry": "801180.SW", "industry_name": "申万房地产", "sector": "real_estate"},
}

_TICKER_RE = re.compile(r"(?<![0-9A-Za-z])(\d{6})(?:\.(SZ|SH|SS|SW|BJ))?(?![0-9A-Za-z])", re.IGNORECASE)
_PREF_RE = re.compile(r"(?<![0-9A-Za-z])(sh|sz)(\d{6})(?![0-9A-Za-z])", re.IGNORECASE)


def normalize_symbol(raw: str, *, default_asset_class: str = "equity") -> str:
    """Normalize 6-digit codes or prefixed symbols into canonical `XXXXXX.EX` form."""
    s = str(raw or "").strip().upper()
    if not s:
        return ""
    m_pref = _PREF_RE.fullmatch(s)
    if m_pref:
        ex, code = m_pref.group(1).upper(), m_pref.group(2)
        return f"{code}.{ex}"
    m = _TICKER_RE.fullmatch(s)
    if not m:
        return s
    code, ex = m.group(1), (m.group(2) or "").upper()
    if ex == "SS":
        ex = "SH"
    if ex:
        return f"{code}.{ex}"
    if default_asset_class == "index":
        if code.startswith("801"):
            return f"{code}.SW"
        if code.startswith("399"):
            return f"{code}.SZ"
        return f"{code}.SH"
    if code.startswith(("60", "68", "90")):
        return f"{code}.SH"
    if code.startswith(("43", "83", "87", "92")):
        return f"{code}.BJ"
    return f"{code}.SZ"


def get_peers(instrument: str, *, exclude_self: bool = True, max_peers: int = 4) -> list[dict]:
    """Return sector peer stocks for an equity, strictly excluding the target itself."""
    sym = normalize_symbol(instrument, default_asset_class="equity")
    info = STOCKS.get(sym)
    if not info:
        return []
    sector = info.get("sector")
    ind = info.get("industry")
    peers: list[dict] = []
    # Prefer exact sector peers first, then same industry
    for code, meta in STOCKS.items():
        if exclude_self and code == sym:
            continue
        if meta.get("sector") == sector:
            peers.append({"instrument": code, "name": meta["name"], "sector": meta["sector"]})
    if not peers and ind:
        for code, meta in STOCKS.items():
            if exclude_self and code == sym:
                continue
            if meta.get("industry") == ind:
                peers.append({"instrument": code, "name": meta["name"], "sector": meta["sector"]})
    return peers[:max_peers]


def lookup_equity(symbol_or_name: str, *, allow_online: bool = False) -> dict | None:
    """Look up a single equity/index by canonical symbol, bare code, or Chinese alias."""
    raw = str(symbol_or_name or "").strip()
    if not raw:
        return None
    norm = normalize_symbol(raw)
    if norm in STOCKS:
        meta = STOCKS[norm]
        return {
            "instrument": norm,
            "name": meta["name"],
            "asset_class": "equity",
            "industry": meta["industry"],
            "industry_name": meta["industry_name"],
            "peers": get_peers(norm),
            "known": True,
        }
    if norm in INDICES:
        return {"instrument": norm, "name": INDICES[norm]["name"], "asset_class": "index",
                "industry": None, "industry_name": None, "peers": [], "known": True}
    if norm in INDUSTRY_INDICES:
        return {"instrument": norm, "name": INDUSTRY_INDICES[norm]["name"], "asset_class": "index",
                "industry": norm, "industry_name": INDUSTRY_INDICES[norm]["name"], "peers": [], "known": True}
    low = raw.lower()
    for code, meta in STOCKS.items():
        if low == meta["name"].lower() or any(low == a.lower() for a in meta["aliases"]):
            return {
                "instrument": code, "name": meta["name"], "asset_class": "equity",
                "industry": meta["industry"], "industry_name": meta["industry_name"],
                "peers": get_peers(code), "known": True,
            }
    ashare = _load_ashare_names()
    m_code = re.fullmatch(r"(\d{6})(?:\.(SZ|SH|SS|BJ))?", raw, re.IGNORECASE)
    if m_code and m_code.group(1) in ashare:
        c6 = m_code.group(1)
        return {
            "instrument": norm,
            "name": ashare[c6],
            "asset_class": "equity",
            "industry": None,
            "industry_name": None,
            "peers": [],
            "known": True,
        }
    for c6, nm in ashare.items():
        if low == nm.lower():
            return {
                "instrument": normalize_symbol(c6, default_asset_class="equity"),
                "name": nm,
                "asset_class": "equity",
                "industry": None,
                "industry_name": None,
                "peers": [],
                "known": True,
            }
    if allow_online and re.fullmatch(r"\d{6}(\.(SZ|SH|SS|BJ))?", raw, re.IGNORECASE):
        code6 = re.match(r"(\d{6})", raw).group(1)
        try:
            import akshare as ak  # type: ignore

            df = ak.stock_individual_info_em(symbol=code6)
            if df is not None and len(df) > 0:
                kv = dict(zip(df["item"], df["value"]))
                return {
                    "instrument": normalize_symbol(code6),
                    "name": str(kv.get("股票简称") or code6),
                    "asset_class": "equity",
                    "industry": None,
                    "industry_name": str(kv.get("行业") or ""),
                    "peers": [],
                    "known": True,
                }
        except Exception:  # noqa: BLE001
            pass
    if re.fullmatch(r"\d{6}(\.(SZ|SH|SS|BJ))?", raw, re.IGNORECASE):
        return {
            "instrument": norm, "name": norm, "asset_class": "equity",
            "industry": None, "industry_name": None, "peers": [], "known": False,
        }
    return None


def resolve_from_text(text: str) -> dict:
    """Extract explicitly mentioned stock, market benchmark, and industry benchmark from text.

    Returns `None` for any slot not explicitly stated so callers can safely inherit
    parameters from the active case instead of silently overriding them.
    """
    t = str(text or "")
    tl = t.lower()

    # Mask date tokens so digits inside dates (e.g. 20261218) never look like tickers
    masked_t = re.sub(r"20\d{2}[-/年]\d{1,2}[-/月]\d{1,2}日?", " ", t)

    stock = None
    # Match longest alias first so "平安银行" beats "平安"
    alias_pairs = []
    for code, meta in STOCKS.items():
        for a in meta["aliases"]:
            alias_pairs.append((len(a), a, code, meta))
    for _, alias, code, meta in sorted(alias_pairs, key=lambda x: -x[0]):
        if alias.lower() in tl:
            stock = {
                "instrument": code, "name": meta["name"], "asset_class": "equity",
                "industry": meta["industry"], "industry_name": meta["industry_name"],
                "peers": get_peers(code), "known": True,
            }
            break

    # Fall back to explicit 6-digit ticker code (works even adjacent to Chinese chars)
    if stock is None:
        for m in _PREF_RE.finditer(masked_t):
            cand = normalize_symbol(m.group(0))
            if cand in INDICES or cand in INDUSTRY_INDICES:
                continue
            stock = lookup_equity(cand)
            if stock and stock["asset_class"] == "equity":
                break
    if stock is None:
        for m in _TICKER_RE.finditer(masked_t):
            start_i, end_i = m.span()
            before = masked_t[start_i - 1] if start_i > 0 else ""
            after = masked_t[end_i] if end_i < len(masked_t) else ""
            if before in ("-", "/") or after in ("-", "/"):
                continue
            code = m.group(1)
            ex = (m.group(2) or "").upper()
            cand = normalize_symbol(m.group(0))
            if cand in INDICES or cand in INDUSTRY_INDICES or code in ("000300", "399001", "399006", "000905", "000852", "000688"):
                continue
            if code == "000001" and ("上证" in t or "沪指" in t):
                continue
            stock = lookup_equity(cand if ex else code)
            if stock and stock["asset_class"] == "equity":
                break

    # Fall back to full 5500+ A-share Chinese official stock names
    if stock is None:
        mentions = find_ashare_mentions(masked_t, max_hits=1)
        if mentions:
            inst, nm = mentions[0]
            stock = lookup_equity(inst) or {
                "instrument": inst, "name": nm, "asset_class": "equity",
                "industry": None, "industry_name": None, "peers": [], "known": True,
            }

    # Market benchmark: ONLY set when explicitly mentioned in prompt text
    market = None
    for code, meta in INDICES.items():
        if any(a.lower() in tl for a in meta["aliases"]):
            market = {"instrument": code, "name": meta["name"]}
            break

    # Industry benchmark: ONLY set when explicitly mentioned in prompt text
    industry = None
    for code, meta in INDUSTRY_INDICES.items():
        if any(a in t for a in [meta["name"], code]):
            industry = {"instrument": code, "name": meta["name"]}
            break

    return {"stock": stock, "market": market, "industry": industry}
