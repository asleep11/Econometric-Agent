"""Variable catalogue: what the hub can fetch, from where, in what order.

Each variable lists sources in priority order. A source is (fetcher, params).
Region-specific variables carry `regional=True`; the resolver fills `region`.
Every source here was checked live on 2026-12-21 unless marked `unverified`.
"""
from __future__ import annotations

from dataclasses import dataclass, field

from .cn_extra import SW_INDUSTRIES


@dataclass(frozen=True)
class Source:
    fetcher: str
    params: dict
    label: str
    unverified: bool = False


@dataclass(frozen=True)
class Variable:
    key: str
    name: str
    category: str          # rates / bond / macro / regional / fx / futures / option / equity / policy_rate
    frequency: str         # daily / monthly / quarterly / annual / event
    unit: str
    keywords: tuple[str, ...]
    sources: tuple[Source, ...]
    regional: bool = False
    note: str = ""
    tags: tuple[str, ...] = field(default_factory=tuple)
    max_days: int = 0      # >0: source is queried one day at a time; only the recent window is fetched


def _cgb(tenor: str, em_col: str | None) -> tuple[Source, ...]:
    out = [Source("cgb_curve", {"tenor": tenor}, "中债国债收益率曲线（akshare bond_china_yield）")]
    if em_col:
        out.append(Source("em_cn_us_yield", {"column": em_col}, "东方财富中美国债收益率（akshare bond_zh_us_yield_em）"))
    return tuple(out)


V = Variable
S = Source

CATALOG: tuple[Variable, ...] = (
    # ---- China government bonds
    V("cgb_1y", "中国1年期国债收益率", "bond", "daily", "%", ("1年期国债", "一年期国债"), _cgb("1年", None)),
    V("cgb_2y", "中国2年期国债收益率", "bond", "daily", "%", ("2年期国债", "两年期国债", "二年期国债"), _cgb("3年", "中国国债收益率2年")[1:]),
    V("cgb_3y", "中国3年期国债收益率", "bond", "daily", "%", ("3年期国债", "三年期国债"), _cgb("3年", None)),
    V("cgb_5y", "中国5年期国债收益率", "bond", "daily", "%", ("5年期国债", "五年期国债"), _cgb("5年", "中国国债收益率5年")),
    V("cgb_10y", "中国10年期国债收益率", "bond", "daily", "%", ("10年期国债", "十年期国债", "10年国债", "长端国债", "中国国债", "国债收益率", "中债"), _cgb("10年", "中国国债收益率10年")),
    V("cgb_30y", "中国30年期国债收益率", "bond", "daily", "%", ("30年期国债", "三十年期国债", "超长期国债"), _cgb("30年", "中国国债收益率30年")),
    V("cdb_aaa_10y", "中债商业银行普通债(AAA)10年收益率", "bond", "daily", "%", ("银行债", "金融债", "信用利差"),
      (S("cgb_curve", {"tenor": "10年", "curve": "中债商业银行普通债收益率曲线(AAA)"}, "中债商业银行普通债曲线"),)),
    # ---- US rates
    V("ust_2y", "美国2年期国债收益率", "bond", "daily", "%", ("美国2年", "2年期美债", "美债2年"),
      (S("em_cn_us_yield", {"column": "美国国债收益率2年"}, "东方财富中美国债收益率"), S("fred", {"series": "DGS2"}, "FRED DGS2"))),
    V("ust_10y", "美国10年期国债收益率", "bond", "daily", "%", ("美债", "美国国债", "美国10年", "10年期美债", "中美利差"),
      (S("em_cn_us_yield", {"column": "美国国债收益率10年"}, "东方财富中美国债收益率"), S("fred", {"series": "DGS10"}, "FRED DGS10"))),
    V("fed_funds_upper", "美联储联邦基金目标利率上限", "policy_rate", "event", "%", ("美联储", "联储", "FOMC", "联邦基金"),
      (S("ak_dated", {"func": "macro_usa_fed_funds_target_upper_em", "column": "现值", "date_col": "发布日期"}, "东方财富美联储利率决议（北京时间发布日）"),
       S("fred", {"series": "DFEDTARU"}, "FRED DFEDTARU"))),
    # ---- China money market and policy rates
    V("shibor_on", "Shibor隔夜", "rates", "daily", "%", ("隔夜", "Shibor隔夜"), (S("shibor", {"indicator": "隔夜"}, "Shibor（akshare interest_rate_interbank_em）"),)),
    V("shibor_3m", "Shibor 3个月", "rates", "daily", "%", ("Shibor", "shibor", "同业拆借", "货币市场利率", "资金利率"), (S("shibor", {"indicator": "3月"}, "Shibor（akshare interest_rate_interbank_em）"),)),
    V("lpr_1y", "1年期LPR", "policy_rate", "monthly", "%", ("LPR", "贷款市场报价利率", "降息", "利率"), (S("lpr", {"column": "1年期LPR"}, "东方财富LPR"),)),
    V("lpr_5y", "5年期以上LPR", "policy_rate", "monthly", "%", ("5年期LPR", "房贷利率", "按揭"), (S("lpr", {"column": "5年期以上LPR"}, "东方财富LPR"),)),
    V("rrr_large", "大型金融机构存款准备金率", "policy_rate", "event", "%", ("降准", "存款准备金", "准备金率"), (S("rrr", {}, "东方财富存款准备金率调整"),)),
    # ---- China macro
    V("cn_gdp_yoy", "中国GDP累计同比", "macro", "quarterly", "%", ("GDP", "国内生产总值", "经济增长", "经济增速"),
      (S("ak_monthly", {"func": "macro_china_gdp", "column": "国内生产总值-同比增长", "label": "季度"}, "国家统计局GDP（akshare macro_china_gdp）"),
       S("world_bank", {"indicator": "NY.GDP.MKTP.KD.ZG", "country": "CHN"}, "世界银行年度GDP增速")),
      note="季度标签为年初至今累计口径"),
    V("cn_cpi_yoy", "中国CPI同比", "macro", "monthly", "%", ("CPI", "通胀", "消费价格", "物价"),
      (S("ak_monthly", {"func": "macro_china_cpi", "column": "全国-同比增长"}, "国家统计局CPI（akshare macro_china_cpi）"),)),
    V("cn_ppi_yoy", "中国PPI同比", "macro", "monthly", "%", ("PPI", "工业品价格", "出厂价格"),
      (S("ak_monthly", {"func": "macro_china_ppi", "column": "当月同比增长"}, "国家统计局PPI（akshare macro_china_ppi）"),)),
    V("cn_pmi", "中国制造业PMI", "macro", "monthly", "指数", ("PMI", "采购经理", "景气"),
      (S("ak_monthly", {"func": "macro_china_pmi", "column": "制造业-指数"}, "国家统计局PMI（akshare macro_china_pmi）"),)),
    V("cn_iva_yoy", "中国规上工业增加值同比", "macro", "monthly", "%", ("工业增加值", "工业生产", "生产"),
      (S("ak_monthly", {"func": "macro_china_industrial_value_added", "column": "同比增长"}, "国家统计局工业增加值"),)),
    V("cn_retail_yoy", "中国社会消费品零售总额同比", "macro", "monthly", "%", ("社零", "社会消费品零售", "消费"),
      (S("ak_monthly", {"func": "macro_china_consumer_goods_retail", "column": "同比增长"}, "国家统计局社零"),)),
    V("cn_fai_yoy", "中国固定资产投资当月同比", "macro", "monthly", "%", ("固定资产投资", "固投", "投资增速"),
      (S("ak_monthly", {"func": "macro_china_fixed_asset_investment", "column": "同比增长"}, "国家统计局固定资产投资"),)),
    V("cn_unemployment", "全国城镇调查失业率", "macro", "monthly", "%", ("失业率", "就业"),
      (S("ak_monthly", {"func": "macro_china_urban_unemployment", "column": "value", "label": "date", "filter_col": "item", "filter_val": "全国城镇调查失业率"}, "国家统计局失业率"),)),
    V("cn_m2_yoy", "中国M2同比", "macro", "monthly", "%", ("M2", "货币供应", "广义货币"),
      (S("ak_monthly", {"func": "macro_china_money_supply_em", "column": "货币和准货币(M2)-同比增长"}, "人民银行货币供应量"),)),
    V("cn_m1_yoy", "中国M1同比", "macro", "monthly", "%", ("M1", "狭义货币"),
      (S("ak_monthly", {"func": "macro_china_money_supply_em", "column": "货币(M1)-同比增长"}, "人民银行货币供应量"),)),
    V("cn_new_loans", "中国新增人民币贷款（当月）", "macro", "monthly", "亿元", ("新增贷款", "信贷", "人民币贷款"),
      (S("ak_monthly", {"func": "macro_china_new_financial_credit", "column": "当月"}, "人民银行新增贷款"),)),
    V("house_price_bj", "北京新建商品住宅价格指数同比", "macro", "monthly", "上年同月=100", ("北京房价", "北京住宅价格"),
      (S("ak_dated", {"func": "macro_china_new_house_price", "column": "新建商品住宅价格指数-同比", "date_col": "日期", "filter_col": "城市", "filter_val": "北京"}, "国家统计局70城房价（北京）"),)),
    V("house_price_cn", "全国重点城市新建商品住宅价格定基指数", "macro", "monthly", "2020年=100", ("全国房价", "中国房价", "房价走势", "商品房价格"),
      (S("house_price_70city", {"city": "全国", "metric": "新建商品住宅价格指数-定基"}, "国家统计局70城房价全国代表城市均值（2020=100）"),
       S("real_estate_climate", {}, "国家统计局全国国房景气指数"))),
    V("house_price_yoy_cn", "全国重点城市新建商品住宅价格同比指数", "macro", "monthly", "上年同月=100", ("全国房价同比", "房价同比"),
      (S("house_price_70city", {"city": "全国", "metric": "新建商品住宅价格指数-同比"}, "国家统计局70城新建住宅同比指数全国均值"),)),
    V("real_estate_climate", "全国国房景气指数", "macro", "monthly", "指数", ("国房景气", "房地产景气", "地产景气"),
      (S("real_estate_climate", {}, "国家统计局国房景气指数"),)),
    V("cpi_clothing_yoy", "中国衣着类CPI同比（衣服价格）", "macro", "monthly", "%", ("衣服价格", "衣着价格", "服装价格", "衣着CPI", "衣服涨价", "服装CPI", "衣着"),
      (S("nbs_cpi_category", {"category_keyword": "衣着", "as_yoy_pct": True}, "国家统计局居民消费价格分类指数（衣着同比%）"),)),
    V("cpi_food_yoy", "中国食品烟酒CPI同比", "macro", "monthly", "%", ("食品价格", "食品CPI", "菜价", "食品烟酒"),
      (S("nbs_cpi_category", {"category_keyword": "食品", "as_yoy_pct": True}, "国家统计局居民消费价格分类指数（食品同比%）"),)),
    V("cpi_residence_yoy", "中国居住类CPI同比（房租水电）", "macro", "monthly", "%", ("居住CPI", "房租价格", "居住价格"),
      (S("nbs_cpi_category", {"category_keyword": "居住", "as_yoy_pct": True}, "国家统计局居民消费价格分类指数（居住同比%）"),)),
    V("us_cpi_yoy", "美国CPI同比", "macro", "monthly", "%", ("美国CPI", "美国通胀"),
      (S("ak_dated", {"func": "macro_usa_cpi_yoy", "column": "现值", "date_col": "时间", "release_col": "发布日期"}, "东方财富美国CPI"),),
      note="v0.7.2 起移除 FRED CPIAUCSL 回退：该序列是指数水平，不是同比百分比"),
    # ---- FX
    V("usdcnh", "美元兑离岸人民币", "fx", "daily", "CNH per USD", ("汇率", "人民币", "离岸人民币", "USDCNH"), (S("fx_daily", {"symbol": "USDCNH"}, "东方财富外汇日线"),)),
    V("usdcny_mid", "美元兑人民币中间价", "fx", "daily", "CNY per USD", ("中间价",), (S("fx_central_parity", {"currency": "美元"}, "外汇局人民币汇率中间价"),)),
    # ---- futures / derivatives
    V("t_futures", "10年期国债期货主力连续", "futures", "daily", "元", ("国债期货", "T主力", "10年期国债期货"), (S("futures_main", {"symbol": "T0"}, "新浪期货主力连续"),)),
    V("tl_futures", "30年期国债期货主力连续", "futures", "daily", "元", ("30年期国债期货", "TL"), (S("futures_main", {"symbol": "TL0"}, "新浪期货主力连续"),)),
    V("rebar", "螺纹钢期货主力", "futures", "daily", "元/吨", ("螺纹", "钢材", "黑色"), (S("futures_daily", {"symbol": "RB0"}, "新浪期货日线"),)),
    V("copper", "沪铜期货主力", "futures", "daily", "元/吨", ("铜", "有色"), (S("futures_daily", {"symbol": "CU0"}, "新浪期货日线"),)),
    V("crude_sc", "上海原油期货主力", "futures", "daily", "元/桶", ("原油", "油价"), (S("futures_daily", {"symbol": "SC0"}, "新浪期货日线"),)),
    V("gold_au", "沪金期货主力", "futures", "daily", "元/克", ("黄金", "金价"), (S("futures_daily", {"symbol": "AU0"}, "新浪期货日线"),)),
    V("iron_ore", "铁矿石期货主力", "futures", "daily", "元/吨", ("铁矿",), (S("futures_daily", {"symbol": "I0"}, "新浪期货日线"),)),
    V("pta", "PTA期货主力（化纤原料）", "futures", "daily", "元/吨", ("PTA", "化工品", "化工", "化纤"), (S("futures_daily", {"symbol": "TA0"}, "新浪期货日线"),)),
    V("cotton_cf", "棉花期货主力（纺织服装原料）", "futures", "daily", "元/吨", ("棉花", "棉价", "纺织原料"), (S("futures_daily", {"symbol": "CF0"}, "新浪期货日线"),)),
    V("csi300", "沪深300指数", "equity", "daily", "点", ("沪深300", "大盘", "A股", "股市"), (S("index_daily", {"symbol": "sh000300"}, "新浪指数日线"),)),
    # ---- regional (NBS provincial catalogue). `region` filled by resolver.
    V("region_gdp", "地区生产总值（累计）", "regional", "quarterly", "亿元", ("GDP", "地区生产总值", "经济总量"),
      (S("nbs", {"kind": "分省季度数据", "path": "国民经济核算 > 地区生产总值", "row_contains": "累计值(亿元)"}, "国家统计局分省季度数据"),), regional=True),
    V("region_gdp_index", "地区生产总值指数（累计，上年同期=100）", "regional", "quarterly", "上年同期=100", ("经济增长", "增速", "GDP增速", "经济增速"),
      (S("nbs", {"kind": "分省季度数据", "path": "国民经济核算 > 地区生产总值", "row_contains": "指数"}, "国家统计局分省季度数据"),), regional=True),
    V("region_iva_yoy", "地区规上工业增加值同比", "regional", "monthly", "%", ("工业增加值", "工业生产", "生产"),
      (S("nbs", {"kind": "分省月度数据", "path": "工业 > 工业增加值增长速度", "row_contains": "同比"}, "国家统计局分省月度数据"),), regional=True),
    V("region_population", "年末常住人口", "regional", "annual", "万人", ("人口", "常住人口"),
      (S("nbs", {"kind": "分省年度数据", "path": "人口 > 总人口", "row_contains": "年末常住人口"}, "国家统计局分省年度数据"),), regional=True),
    V("region_fiscal_rev", "地方一般公共预算收入", "regional", "annual", "亿元", ("财政收入", "财政", "预算收入"),
      (S("nbs", {"kind": "分省年度数据", "path": "财政 > 地方财政收入", "row_contains": "一般公共预算收入"}, "国家统计局分省年度数据"),), regional=True),
    V("region_fai_yoy", "地区固定资产投资（不含农户）增速", "regional", "monthly", "%", ("固定资产投资", "投资"),
      (S("nbs", {"kind": "分省月度数据", "path": "固定资产投资(不含农户) > 固定资产投资增速情况", "row_contains": "增长"}, "国家统计局分省月度数据"),), regional=True),
)


def _sw(code: str, name: str) -> Variable:
    return V(f"sw_{code}", f"申万{name}行业指数", "equity", "daily", "点",
             (f"申万{name}", f"{name}行业指数", f"{name}指数"),
             (S("ifind_index", {"code": f"{code}.SL"}, "同花顺 iFinD 历史行情", unverified=True),
              S("sw_index", {"code": code}, "申万宏源行业指数（akshare index_hist_sw）")))


def _iv(key: str, code: str, label: str, words: tuple[str, ...]) -> Variable:
    return V(key, f"{label}期权平值隐含波动率", "option", "daily", "%", words,
             (S("sse_atm_iv", {"underlying": code}, "上交所期权风险指标（近月平值认购认沽均值）"),), max_days=90)


CATALOG += tuple(_sw(c, n) for c, n in SW_INDUSTRIES.items()) + (
    _iv("iv_50etf", "510050", "上证50ETF", ("50ETF隐含波动率", "50ETF期权", "上证50隐含波动率")),
    _iv("iv_300etf", "510300", "沪深300ETF", ("300ETF隐含波动率", "300ETF期权", "期权隐含波动率", "隐含波动率", "隐波")),
    _iv("iv_500etf", "510500", "中证500ETF", ("500ETF隐含波动率", "500ETF期权", "中证500隐含波动率")),
    V("factor_smb", "A股规模因子代理（中证1000减沪深300，净值）", "equity", "daily", "点",
      ("规模因子", "市值因子", "SMB", "大小盘因子"),
      (S("index_spread", {"long": "sh000852", "short": "sh000300"}, "指数收益差（中证1000-沪深300）"),),
      note="指数代理，非按个股分组构造的 Fama-French 因子"),
    V("factor_hml", "A股价值因子代理（国证价值减国证成长，净值）", "equity", "daily", "点",
      ("价值因子", "HML", "价值成长因子"),
      (S("index_spread", {"long": "sz399371", "short": "sz399370"}, "指数收益差（国证价值-国证成长）"),),
      note="指数代理，非按个股分组构造的 Fama-French 因子"),
    V("factor_indmom", "A股行业动量多空因子（申万一级，净值）", "equity", "daily", "点",
      ("行业动量", "动量因子"), (S("industry_momentum", {}, "申万一级行业 12-1 月动量多空（月度调仓，不含交易成本）"),)),
    V("city_gdp", "城市地区生产总值", "regional", "annual", "亿元", (),
      (S("city_gdp", {}, "国家统计局主要城市年度数据"),), regional=True),
)

BY_KEY = {v.key: v for v in CATALOG}

PROVINCES = (
    "北京市", "天津市", "河北省", "山西省", "内蒙古自治区", "辽宁省", "吉林省", "黑龙江省", "上海市", "江苏省",
    "浙江省", "安徽省", "福建省", "江西省", "山东省", "河南省", "湖北省", "湖南省", "广东省", "广西壮族自治区",
    "海南省", "重庆市", "四川省", "贵州省", "云南省", "西藏自治区", "陕西省", "甘肃省", "青海省", "宁夏回族自治区",
    "新疆维吾尔自治区",
)


def short_name(full: str) -> str:
    for suffix in ("壮族自治区", "回族自治区", "维吾尔自治区", "自治区", "省", "市"):
        if full.endswith(suffix):
            return full[: -len(suffix)]
    return full


def search(text: str = "", category: str | None = None) -> list[Variable]:
    t = text.strip().lower()
    out = []
    for v in CATALOG:
        if category and v.category != category:
            continue
        hay = " ".join((v.key, v.name, v.category, *v.keywords)).lower()
        if not t or t in hay:
            out.append(v)
    return out
