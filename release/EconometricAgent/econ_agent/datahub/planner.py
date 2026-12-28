"""Turn a question (plus the previous turn's confirmed conditions) into one plan.

v0.7.2: parsing is slot based. Each turn yields slots (task, asset, issuer,
tenor, policy subject, claimed action, year, month, indicators, region...).
Slots from this turn override inherited ones; the plan is then built only from
the merged slots, so the variables, event and window always agree with what
the user asked. A model proposal may fill slots the text leaves empty, and only
with catalogue IDs and known enum values. No network call happens here.
"""
from __future__ import annotations

import datetime as dt
import re
from dataclasses import asdict, dataclass, field

import pandas as pd

from .catalog import BY_KEY, CATALOG, PROVINCES, short_name
from .cn_extra import MAIN_CITIES, UNCOVERED_CITIES

CN_NUM = {"一": 1, "二": 2, "两": 2, "三": 3, "四": 4, "五": 5, "六": 6, "七": 7, "八": 8, "九": 9, "十": 10,
          "十一": 11, "十二": 12, "三十": 30}

LOCAL_CITIES = ("广州", "深圳", "珠海", "佛山", "东莞", "惠州", "汕头", "中山", "江门", "成都", "杭州", "南京",
                "武汉", "西安", "苏州", "重庆", "天津", "上海", "北京")

# National series with no provincial counterpart; kept when a region is named, and labelled as national.
NATIONAL_ONLY = {"cn_m2_yoy", "cn_m1_yoy", "cn_new_loans", "cn_pmi", "cn_unemployment"}

CN_TENORS = {1: "cgb_1y", 2: "cgb_2y", 3: "cgb_3y", 5: "cgb_5y", 10: "cgb_10y", 30: "cgb_30y"}
US_TENORS = {2: "ust_2y", 10: "ust_10y"}
BOND_IDS = {v: ("CN", k) for k, v in CN_TENORS.items()} | {v: ("US", k) for k, v in US_TENORS.items()}

TASKS = ("lookup", "event_analysis", "event_check", "explain", "scenario", "relation", "documents")
EXEC_TASKS = {"lookup", "event_analysis", "event_check", "relation", "documents"}
SUBJECT_CN = {"fed": "美联储", "lpr": "LPR", "rrr": "存款准备金率"}
CLAIM_CN = {"cut": "降息", "hike": "加息", "hold": "维持不变"}
ISSUER_CN = {"CN": "中国", "US": "美国"}

SLOT_KEYS = ("task", "asset", "issuer", "tenor", "subject", "claimed", "year", "month", "latest",
             "scenario_bp", "indicators", "region", "locality", "documents", "doc_query", "pair", "edb")

# iFinD EDB indicator IDs. The prefix form is always accepted; a bare ID only when the
# question says it comes from iFinD, so a 6-digit number is never read as an indicator.
EDB_PREFIX_RE = re.compile(r"ifind_edb\s*[:：]\s*([A-Za-z]?\d{6,12})", re.I)
EDB_BARE_RE = re.compile(r"(?<![A-Za-z0-9])([A-Za-z]\d{8,12})(?![0-9])")
EDB_SOURCE_RE = re.compile(r"iFinD|EDB|同花顺", re.I)
MAX_EDB = 4


def parse_edb(q: str) -> list[str]:
    """iFinD EDB indicator IDs the user supplied. Never invents one."""
    ids = EDB_PREFIX_RE.findall(q)
    if EDB_SOURCE_RE.search(q):
        ids += EDB_BARE_RE.findall(q)
    out: list[str] = []
    for i in ids:
        i = i[0].upper() + i[1:] if i[0].isalpha() else i
        if i not in out:
            out.append(i)
    return out[:MAX_EDB]



@dataclass
class Plan:
    question: str
    variables: list[str]
    region: str | None = None          # full province name for NBS, e.g. 广东省
    locality: str | None = None        # short name for document portals, e.g. 广东 / 广州
    start: str = ""                    # fetch window
    end: str = ""
    event: dict | None = None          # {"subject", "year", "month", "claimed", "latest"}
    documents: bool = False
    doc_query: str = ""
    notes: list[str] = field(default_factory=list)
    # v0.7.2
    task: str = "lookup"
    operation: str = "new"             # new / supplement / replace / compare
    issuer: str | None = None
    tenor_years: int | None = None
    required_variables: list[str] = field(default_factory=list)
    optional_variables: list[str] = field(default_factory=list)
    study_start: str = ""              # what the user asked about; may be narrower than start..end
    study_end: str = ""
    missing: list[str] = field(default_factory=list)
    input_error: str | None = None
    verification: str = "none"         # none / pending (claimed action not yet checked)
    scenario: dict | None = None
    slots: dict = field(default_factory=dict)
    # iFinD EDB indicator IDs the user supplied. Not catalogue keys; fetched per request.
    edb: list[str] = field(default_factory=list)

    def to_dict(self) -> dict:
        return asdict(self)

    @property
    def executable(self) -> bool:
        return not self.input_error and not self.missing and self.task in EXEC_TASKS and bool(
            self.variables or self.event or self.documents or self.edb)


# ---- slot parsers -----------------------------------------------------------

_MW = r"(十[一二]|\d{1,2}|[一二三四五六七八九十])"


def _n(t: str) -> int | None:
    return int(t) if t.isdigit() else CN_NUM.get(t)


def parse_date(q: str) -> tuple[int | None, int | None, str | None]:
    """Return (year, month, error). Accepts 2024年12月, 2024 12月, 2024-12, 12月."""
    full = re.search(r"(?<!\d)((?:19|20)\d{2})[-/年](\d{1,2})[-/月](\d{1,2})日?(?!\d)", q)
    if full:
        try:
            dt.date(int(full.group(1)), int(full.group(2)), int(full.group(3)))
        except ValueError:
            return None, None, f"无效日期：{full.group(0)} 不是合法的日历日期，请检查年月日后重试。"
    m = re.search(r"(?<!\d)((?:19|20)\d{2})\s*(?:年|[-/.]|\s)\s*" + _MW + r"\s*月", q)
    if m:
        y, mo = int(m.group(1)), _n(m.group(2))
    else:
        m = re.search(r"(?<!\d)((?:19|20)\d{2})[-/.](\d{1,2})(?!\d)", q)
        if m:
            y, mo = int(m.group(1)), int(m.group(2))
        else:
            ym = re.search(r"(?<!\d)((?:19|20)\d{2})\s*年(?!期)", q)
            mm = re.search(r"(?<![\d年.\-/十])" + _MW + r"\s*月(?!份?\d)", q)
            y = int(ym.group(1)) if ym else None
            mo = _n(mm.group(1)) if mm else None
    if mo is not None and not 1 <= mo <= 12:
        return None, None, f"「{(str(y) + '年') if y else ''}{mo}月」不是有效月份（应为 1–12 月），请修正后重试。"
    return y, mo, None


def parse_tenor(q: str) -> int | None:
    m = re.search(r"(?<!\d)(\d{1,2}|三十|十|五|三|二|两|一)\s*年(?:期|的?国债|的?美债|的?中债|收益率)", q)
    return _n(m.group(1)) if m else None


def parse_issuer(q: str) -> tuple[str | None, bool]:
    """(issuer, pair). pair=True when both China and US bonds are asked for."""
    us = re.search(r"美债|美国(?:\d{1,2}|[一二三五十]+)?\s*年?期?\s*(?:国债|债券|的国债|收益率)|treasur", q, re.I)
    cn = re.search(r"中国|中债|我国|国内|境内|人民币国债", q)
    if re.search(r"中美", q) and re.search(r"利差|国债|收益率", q):
        return "CN", True
    if us and not cn:
        return "US", False
    if cn:
        return "CN", bool(us)
    if len(q) <= 14 and re.search(r"美国", q):  # short follow-up: "那美国呢？"
        return "US", False
    return None, False


def parse_subject(q: str) -> tuple[str | None, str | None]:
    """(subject, note)."""
    if re.search(r"美联储|联储|FOMC|\bFed\b|联邦基金", q, re.I):
        return "fed", None
    if re.search(r"美元(?:降息|加息|利率|政策利率)|美国(?:降息|加息)", q):
        return "fed", "“美元降息/加息”按美联储调整联邦基金目标利率理解。"
    if re.search(r"降准|存款准备金", q):
        return "rrr", None
    if re.search(r"(?:LPR|贷款市场报价利率).{0,6}(?:调整|调|下调|上调|下降|下行|变|降|升)|(?:调整|下调|上调|降低).{0,4}(?:LPR|贷款市场报价利率)"
                 r"|LPR.{0,6}(?:了吗|是否|吗)", q, re.I):
        return "lpr", None
    if re.search(r"(?:央行|人民银行|人行).{0,4}(?:降息|加息)", q):
        return "lpr", "“央行降息”按 1 年期 LPR 调整核实。"
    return None, None


def parse_claimed(q: str) -> str | None:
    if re.search(r"不降息|没有?降息|未降息|暂停降息|停止降息|不加息|没有?加息|未加息|暂停加息|停止加息|按兵不动|"
                 r"维持(?:利率|不变|原状)|利率不变|保持不变", q):
        return "hold"
    if re.search(r"降息|减息|下调.{0,4}利率|降\s*\d+\s*(?:个)?(?:基点|bp)|\bcut\b", q, re.I):
        return "cut"
    if re.search(r"加息|升息|上调.{0,4}利率|加\s*\d+\s*(?:个)?(?:基点|bp)|\bhike\b", q, re.I):
        return "hike"
    return None


def parse_scenario(q: str) -> tuple[bool, float | None]:
    hyp = bool(re.search(r"假如|假设|倘若|若是|要是|设想|情景分析|如果(?!改|换)", q))
    bp = None
    m = re.search(r"(\d+(?:\.\d+)?)\s*(?:个)?\s*(?:基点|bp|BP|bps)", q)
    if m:
        bp = float(m.group(1))
    else:
        m = re.search(r"(\d+(?:\.\d+)?)\s*个?百分点", q)
        if m:
            bp = float(m.group(1)) * 100
    return hyp, bp


def _region(q: str) -> tuple[str | None, str | None]:
    for full in PROVINCES:
        s = short_name(full)
        if full in q or (s and s in q and s not in ("中国",)):
            return full, s
    for c in LOCAL_CITIES:
        if c in q:
            return None, c
    return None, None


EXPLAIN_RE = r"为什么|为何|什么原因|原因是|是什么原因|什么是|如何理解|怎么理解|原理|机制是|什么意思|为啥"
RELATION_RE = r"关系|相关|有关系|有关联|关联|联动|相关性"
EFFECT_RE = r"影响|反应|冲击|变化|怎么走|走势|传导|带动|导致|效应|会.{0,4}(?:涨|跌|上|下)"
DOC_RE = (r"文件|通知|意见|规划|条例|办法|发文|红头|政府工作报告|十五五|政策(?:文件|清单)|"
          r"出台.{0,6}政策|政策.{0,4}(?:有哪些|检索|查|汇总)|(?:最近|近期|最新).{0,8}政策")
REPLACE_RE = r"换成|换为|改成|改为|改看|换个|改用|那.{0,14}呢|如果改|如果换|再看看?"
COMPARE_RE = r"对比|比较|相比|比一比"


def _indicators(q: str, *, regional: bool, is_us: bool) -> tuple[list[str], list[str]]:
    """Non-bond catalogue variables named in the text, plus notes about gaps."""
    chosen, notes = [], []
    qq = q.replace("国债期货", "#期货#")
    low = qq.lower()
    for v in CATALOG:
        if v.category == "bond" or v.key in ("fed_funds_upper", "house_price_bj", "house_price_cn", "house_price_yoy_cn"):
            continue
        if v.regional != regional and v.category in ("regional", "macro") and not (regional and v.key in NATIONAL_ONLY):
            continue
        if v.key in ("lpr_1y", "lpr_5y"):
            if not re.search(r"LPR|贷款市场报价利率", q, re.I):
                if v.key == "lpr_5y" and re.search(r"房贷利率|按揭", q):
                    chosen.append(v.key)
                continue
            five = re.search(r"5\s*年期?(?:以上)?\s*LPR|五年期?(?:以上)?\s*LPR|5年期以上", q, re.I)
            if (v.key == "lpr_5y") == bool(five):
                chosen.append(v.key)
            continue
        if any(k.lower() in low for k in v.keywords):
            if v.key.startswith("us_") and not is_us:
                continue
            if v.category == "macro" and v.key.startswith("cn_") and is_us and "中国" not in q:
                continue
            if v.key == "t_futures" and "#期货#" not in qq and "国债期货" not in q:
                continue
            chosen.append(v.key)
    if "#期货#" in qq and "t_futures" not in chosen:
        chosen.append("t_futures")
    if re.search(r"房价|住宅价格|商品房价格", q):
        if "北京" in q:
            chosen.append("house_price_bj")
        else:
            notes.append("house_price_national")
    return list(dict.fromkeys(chosen)), notes


def parse_slots(q: str, today: dt.date) -> tuple[dict, list[str], str | None]:
    """Slots stated in this message only. Returns (slots, notes, input_error)."""
    s: dict = {}
    notes: list[str] = []
    year, month, err = parse_date(q)
    if err:
        return {}, [], err
    if year:
        s["year"] = year
    if month:
        s["month"] = month
    if re.search(r"最近一次|最新一次|上一次|上次|最近的?决议|最新的?决议|昨天|昨晚|前天|今天|本周", q):
        s["latest"] = True
    subject, note = parse_subject(q)
    if subject:
        s["subject"] = subject
        if note:
            notes.append(note)
    claimed = parse_claimed(q)
    if claimed:
        s["claimed"] = claimed
    hyp, bp = parse_scenario(q)
    if bp is not None:
        s["scenario_bp"] = bp
    tenor = parse_tenor(q)
    if tenor:
        s["tenor"] = tenor
    issuer, pair = parse_issuer(q)
    if issuer:
        s["issuer"] = issuer
    if pair:
        s["pair"] = True
    bond_text = re.sub(r"国债期货", "", q)
    if re.search(r"国债|债券|债市|中债|美债|收益率曲线|利差|treasur", bond_text, re.I):
        s["asset"] = "bond"
    region, locality = _region(q)
    regional = region is not None and not re.search(r"全国|中国(?!.{0,2}国债)", q.replace(region or "", ""))
    is_us = bool(re.search(r"美国|美债|美联储|FOMC|联储", q, re.I))
    inds, gaps = _indicators(q, regional=regional, is_us=is_us)
    if subject:  # the policy rate itself is evidence for the event, not a separate target
        own = {"rrr": "rrr_large", "lpr": "lpr_1y"}.get(subject)
        inds = [k for k in inds if k != own]
    if regional and not inds and re.search(r"经济|发展|增长|形势", q):
        inds = ["region_gdp", "region_gdp_index"]
    city = next((c for c in MAIN_CITIES if c in q), None)
    if city and region is None and re.search(r"GDP|生产总值|经济总量", q, re.I):
        inds = ["city_gdp"] + [k for k in inds if k not in ("cn_gdp_yoy", "city_gdp")]
        regional, region, locality = True, city, city
        notes = [n for n in notes if city not in n]
    other = next((c for c in UNCOVERED_CITIES if c in q), None)
    if other and re.search(r"GDP|生产总值|经济总量|财政收入|常住人口", q, re.I):
        inds = [k for k in inds if not k.startswith(("cn_", "region_"))]
        gaps = gaps + [f"city:{other}"]
        notes = [n for n in notes if other not in n]
    if any(k.startswith("factor_") for k in inds) and "沪深300" not in q:
        inds = [k for k in inds if k != "csi300"]
    if any(k.startswith("iv_") for k in inds):
        inds = [k for k in inds if k != "csi300"]
    if inds:
        s["indicators"] = inds
    if gaps:
        s["gaps"] = gaps
    edb = parse_edb(q)
    if edb:
        s["edb"] = edb
    if regional:
        s["region"] = region
    if locality:
        s["locality"] = locality
    if region and not regional:
        notes.append(f"提到{locality}，但问题看起来是全国口径，取全国数据。")
    nat = [BY_KEY[k].name for k in inds if regional and k in NATIONAL_ONLY]
    if nat:
        notes.append("、".join(nat) + " 没有分省数据，使用全国口径。")
    if re.search(DOC_RE, q):
        s["documents"] = True
        dq = re.sub(r"(请|帮我|查找|检索|搜索|获取|最近|近期|有哪些|有什么|相关|的|中央|地方|国务院|人民政府|政府|"
                    r"文件|政策|关于|出台|发布|印发|吗|？|\?|。|，|,)", " ", q)
        if locality:
            dq = dq.replace(locality, " ")
        dq = re.sub(r"(?:19|20)\d{2}\s*年|\d{1,2}\s*月", " ", dq)
        s["doc_query"] = " ".join(dq.split())[:30]
    # task
    has_date = bool(year or month)
    if hyp:
        s["task"] = "scenario"
    elif re.search(EXPLAIN_RE, q) and not has_date:
        s["task"] = "explain"
    elif re.search(RELATION_RE, q) and not subject and len(inds) + (1 if s.get("asset") else 0) + len(gaps) >= 1:
        s["task"] = "relation"
    elif subject and (s.get("asset") or inds or re.search(EFFECT_RE, q)):
        s["task"] = "event_analysis"
    elif subject:
        s["task"] = "event_check"
    elif s.get("documents") and not inds and not s.get("asset"):
        s["task"] = "documents"
    elif s.get("asset") or inds or any(g.startswith("city:") for g in gaps):
        s["task"] = "lookup"
    return s, notes, None


# ---- context merge -----------------------------------------------------------

_TARGET = ("asset", "indicators", "pair", "gaps", "edb")


def detect_operation(q: str, cur: dict, ctx: dict | None) -> str:
    if not ctx:
        return "new"
    topical = any(k in cur for k in ("asset", "indicators", "subject", "documents", "edb")) or cur.get("task") in (
        "explain", "scenario", "relation")
    has_slot = any(k in cur for k in ("year", "month", "tenor", "issuer", "claimed", "latest", "region", "scenario_bp"))
    if re.search(REPLACE_RE, q) and (has_slot or topical):
        return "replace"
    if re.search(COMPARE_RE, q) and (has_slot or topical) and len(q) <= 30:
        return "compare"
    if not topical and has_slot and (ctx.get("missing") or len(q) <= 24):
        return "supplement"
    return "new"


def merge(ctx: dict | None, cur: dict, op: str) -> dict:
    if op == "new" or not ctx:
        return dict(cur)
    out = {k: v for k, v in ctx.items() if k in SLOT_KEYS or k == "gaps"}
    if any(k in cur for k in ("asset", "indicators")):
        for k in _TARGET:
            out.pop(k, None)
    if op == "compare" and "tenor" in cur and ctx.get("tenor"):
        out["compare_tenors"] = sorted({ctx["tenor"], cur["tenor"]})
    for k, v in cur.items():
        if k == "task" and op in ("supplement",):
            continue  # a bare supplement never changes what the user wants to do
        out[k] = v
    if ("year" in cur or "month" in cur) and "latest" not in cur:
        out.pop("latest", None)
    if "year" in cur and "month" not in cur and op == "replace":
        pass  # keep inherited month: "换成2024年呢" keeps December
    return out


# ---- plan construction -------------------------------------------------------

def _proposal_slots(proposal: dict | None, notes: list[str]) -> dict:
    """Validate a model proposal into slots. Unknown values are dropped with a note."""
    if not proposal:
        return {}
    s: dict = {}
    for k in proposal.get("target_ids") or []:
        if k in BOND_IDS:
            iss, ten = BOND_IDS[k]
            s.setdefault("asset", "bond")
            s.setdefault("issuer", iss)
            s.setdefault("tenor", ten)
        elif k in BY_KEY and k != "fed_funds_upper":
            s.setdefault("indicators", []).append(k)
        elif k not in ("fed_funds_upper", "fed_decision"):
            notes.append(f"模型提出的指标「{str(k)[:24]}」不在数据目录中，已忽略。")
    if proposal.get("issuer") in ("CN", "US"):
        s["issuer"] = proposal["issuer"]
    t = proposal.get("tenor_years")
    if isinstance(t, (int, float)) and int(t) in (1, 2, 3, 5, 7, 10, 30):
        s["tenor"] = int(t)
    if proposal.get("subject") in SUBJECT_CN:
        s["subject"] = proposal["subject"]
    if proposal.get("claimed") in CLAIM_CN:
        s["claimed"] = proposal["claimed"]
    y, m = proposal.get("year"), proposal.get("month")
    if isinstance(y, int) and 1990 <= y <= 2100:
        s["year"] = y
    if isinstance(m, int) and 1 <= m <= 12:
        s["month"] = m
    if proposal.get("task") in TASKS:
        s["task"] = proposal["task"]
    return s


def _month_end(y: int, m: int) -> pd.Timestamp:
    return pd.Timestamp(year=y, month=m, day=1) + pd.offsets.MonthEnd(0)


def make_plan(question: str, *, today: dt.date | None = None, proposal_keys: list[str] | None = None,
              context: dict | None = None, proposal: dict | None = None) -> Plan:
    q = question.strip()
    today = today or dt.date.today()
    cur, notes, err = parse_slots(q, today)
    if err:
        return Plan(q, [], input_error=err, task="invalid", slots=dict(context or {}))
    # Model proposal fills only what the text left empty.
    if proposal_keys and not proposal:
        proposal = {"target_ids": list(proposal_keys)}
    prop = _proposal_slots(proposal, notes)
    for k, v in prop.items():
        if k == "indicators" and "indicators" not in cur and "asset" not in cur:
            cur["indicators"] = v
        elif k == "task" and "task" in cur:
            continue
        elif k not in cur and k != "indicators":
            if k in ("asset", "issuer", "tenor") and "indicators" in cur and "asset" not in cur:
                continue
            cur[k] = v
    if "task" not in cur and (cur.get("asset") or cur.get("indicators") or cur.get("edb")):
        cur["task"] = "event_analysis" if cur.get("subject") else "lookup"
    op = detect_operation(q, cur, context)
    s = merge(context, cur, op)
    if "task" not in s:
        if s.get("subject"):
            s["task"] = "event_analysis" if (s.get("asset") or s.get("indicators") or s.get("edb")) else "event_check"
        elif s.get("asset") or s.get("indicators") or s.get("edb"):
            s["task"] = "lookup"
        elif s.get("documents"):
            s["task"] = "documents"
        else:
            s["task"] = "lookup"
    if s["task"] == "event_check" and (s.get("asset") or s.get("indicators") or s.get("edb")):
        s["task"] = "event_analysis"
    return build(q, s, op, notes, today)


def build(q: str, s: dict, op: str, notes: list[str], today: dt.date) -> Plan:
    task = s["task"]
    missing: list[str] = []
    year, month = s.get("year"), s.get("month")
    if month and not year:
        year = today.year if month <= today.month else today.year - 1
        notes.append(f"未写年份，按最近的 {month} 月（{year} 年）理解。")
    subject = s.get("subject")
    claimed = s.get("claimed")

    # Bond target from issuer + tenor
    required: list[str] = []
    issuer, tenor = s.get("issuer"), s.get("tenor")
    if s.get("asset") == "bond":
        if issuer is None:
            if subject == "fed" or re.search(r"美元|美国|美债", q):
                missing.append("债券发行国：中国国债还是美国国债")
            else:
                issuer = "CN"
                notes.append("未写国家，按中国国债理解。")
        if tenor is None and issuer:
            tenor = 10
            notes.append("未写期限，按 10 年期理解。")
        tenors = s.get("compare_tenors") or ([tenor] if tenor else [])
        for iss in ([issuer] if issuer else []) + (["US"] if s.get("pair") and issuer == "CN" else []):
            table = CN_TENORS if iss == "CN" else US_TENORS
            for t in tenors:
                if t in table:
                    required.append(table[t])
                else:
                    avail = "、".join(f"{k} 年" for k in table)
                    missing.append(f"数据目录暂无{ISSUER_CN[iss]} {t} 年期国债收益率（可选 {avail}）")
    for k in s.get("indicators") or []:
        if k in BY_KEY and (not BY_KEY[k].regional or s.get("region")):
            required.append(k)
    for g in s.get("gaps") or []:
        if g == "house_price_national":
            missing.append("全国房价指数：数据目录只有北京新建商品住宅价格指数，北京不能代表全国。"
                           "可以改用北京（或注明城市），或上传全国口径数据")
    for g in s.get("gaps") or []:
        if g.startswith("city:"):
            missing.append(f"{g[5:]}的地市级数据：免费源没有覆盖。请连接 iFinD 并提供对应的 EDB 指标 ID，或上传数据")
    required = list(dict.fromkeys(required))

    optional: list[str] = []
    event = None
    scenario = None
    if task == "scenario":
        direction = claimed if claimed in ("cut", "hike") else None
        scenario = {"subject": subject or "fed", "direction": direction, "bp": s.get("scenario_bp")}
        if s.get("asset") == "bond" and not required and issuer is None and not missing:
            pass
    elif subject:
        event = {"subject": subject, "year": year, "month": month, "claimed": claimed}
        if s.get("latest") or (not year and not month):
            if s.get("latest"):
                event["latest"] = True
            elif task == "event_analysis":
                missing.append("研究年月（例如 2026年12月），或说明看最近一次决议")
            else:
                event["latest"] = True
        elif year and not month:
            missing.append(f"{year} 年的哪个月")
        optional.append({"fed": "fed_funds_upper", "lpr": "lpr_1y", "rrr": "rrr_large"}[subject])
        optional = [k for k in optional if k not in required]
    if task == "event_analysis" and not required and not s.get("edb") and not missing:
        missing.append("要观察的变量（例如中国10年期国债收益率）")
    if task == "relation" and len(required) + len(s.get("edb") or []) + len(s.get("gaps") or []) < 2 and not missing:
        missing.append("第二个变量：要和哪个指标比较")

    # Windows: study = what was asked; fetch = study plus the history the analysis needs.
    if year and month:
        study_start = f"{year}-{month:02d}-01"
        study_end = min(_month_end(year, month), pd.Timestamp(today)).strftime("%Y-%m-%d")
        centre = pd.Timestamp(year=year, month=month, day=15)
        start = (centre - pd.DateOffset(months=14)).strftime("%Y-%m-%d")
        end = min(_month_end(year, month) + pd.Timedelta(days=20), pd.Timestamp(today)).strftime("%Y-%m-%d")
    elif year:
        study_start, study_end = f"{year}-01-01", min(pd.Timestamp(f"{year}-12-31"), pd.Timestamp(today)).strftime("%Y-%m-%d")
        start, end = f"{year - 1}-01-01", study_end
    elif event and event.get("latest"):
        study_start = (pd.Timestamp(today) - pd.DateOffset(months=3)).strftime("%Y-%m-%d")
        study_end = today.isoformat()
        start, end = (pd.Timestamp(today) - pd.DateOffset(months=15)).strftime("%Y-%m-%d"), today.isoformat()
    else:
        study_start = (pd.Timestamp(today) - pd.DateOffset(years=3)).strftime("%Y-%m-%d")
        study_end = today.isoformat()
        start, end = study_start, study_end
    variables = list(dict.fromkeys(required + optional))
    if any(BY_KEY[k].frequency == "annual" for k in variables):
        start = min(start, (pd.Timestamp(end) - pd.DateOffset(years=6)).strftime("%Y-%m-%d"))
    if any(BY_KEY[k].frequency == "quarterly" for k in variables):
        start = min(start, (pd.Timestamp(end) - pd.DateOffset(years=3)).strftime("%Y-%m-%d"))
    if start > end:
        start = end
    if year and month and dt.date(year, month, 1) > today:
        notes.append(f"{year}年{month}月尚未到来，只能做情景分析。")

    plan = Plan(
        question=q, variables=variables, region=s.get("region"), locality=s.get("locality"),
        start=start, end=end, event=event, documents=bool(s.get("documents")), doc_query=s.get("doc_query", ""),
        notes=list(dict.fromkeys(notes)), task=task, operation=op, issuer=issuer, tenor_years=tenor,
        required_variables=required, optional_variables=optional, study_start=study_start, study_end=study_end,
        missing=missing, verification="pending" if (event and claimed) else "none", scenario=scenario,
        edb=list(s.get("edb") or []),
    )
    slots = {k: v for k, v in s.items() if k in SLOT_KEYS or k == "gaps"}
    if issuer:
        slots["issuer"] = issuer
    if tenor and s.get("asset") == "bond":
        slots["tenor"] = tenor
    if year:
        slots["year"] = year
    slots["missing"] = list(missing)
    plan.slots = slots
    return plan


def describe(plan: Plan) -> str:
    """One-line summary of what the plan will do, for the progress stage."""
    if plan.task == "explain":
        return "原理解释"
    parts = []
    names = [BY_KEY[k].name + (f"（{plan.region}）" if BY_KEY[k].regional and plan.region else "")
             for k in plan.required_variables]
    names += [f"iFinD EDB {i}" for i in plan.edb]
    if names:
        parts.append("研究对象：" + "、".join(names))
    if plan.event:
        e = plan.event
        when = "最近一次" if e.get("latest") else (f"{e['year']}年{e['month']}月" if e.get("month") else
                                                   (f"{e['year']}年" if e.get("year") else ""))
        claim = f"{CLAIM_CN[e['claimed']]}（待核实）" if e.get("claimed") else "决议"
        parts.append("事件：" + " ".join(x for x in (SUBJECT_CN[e["subject"]], when, claim) if x))
    if plan.scenario:
        sc = plan.scenario
        parts.append("假设情景：" + SUBJECT_CN.get(sc["subject"], "") + (CLAIM_CN.get(sc["direction"] or "", "调整"))
                     + (f" {sc['bp']:g} 个基点" if sc.get("bp") else ""))
    if plan.documents:
        parts.append("检索政府文件" + (f"（{plan.locality}）" if plan.locality else ""))
    dated = bool(plan.slots.get("year") or plan.slots.get("month") or (plan.event or {}).get("latest"))
    if plan.study_start and plan.task in EXEC_TASKS and (plan.required_variables or plan.edb) \
            and (dated or not plan.event) and not plan.missing:
        parts.append(f"研究区间 {plan.study_start} 至 {plan.study_end}")
    return " · ".join(parts) or {"explain": "原理解释", "scenario": "假设情景"}.get(plan.task, "研究问题")
