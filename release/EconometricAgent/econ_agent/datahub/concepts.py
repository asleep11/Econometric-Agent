"""Vague wording -> catalogue variables, and policy tools the catalogue does not carry.

Two jobs only:
1. map an abstract word the user wrote ("流动性") to variables the hub can fetch,
   together with the assumption that mapping makes;
2. name a policy instrument that has no series at all ("再贷款"), so the answer
   can state the gap instead of silently substituting something else.

Nothing here fetches data or states market facts. Used by the research agent's
`search_series` (as a fallback when nothing matches directly) and by the local
vague-question module.
"""
from __future__ import annotations

import re

from .catalog import BY_KEY

# Ordered specific -> general. A concept whose match overlaps an earlier one is skipped,
# so "宏观流动性" is not also read as "银行间流动性".
CONCEPTS: tuple[dict, ...] = (
    {
        "pattern": r"宏观流动性|广义流动性|流动性总量|货币供应|货币量|流动性规模",
        "keys": ("cn_m2_yoy", "cn_m1_yoy"),
        "label": "宏观流动性",
        "why": "宏观流动性通常用货币供应量同比衡量。",
        "caveat": "月度数据，反映不了日度的资金面松紧。",
    },
    {
        "pattern": r"流动性|资金面|资金松紧|资金利率|货币市场|银行间|资金成本|资金价格",
        "keys": ("shibor_on", "shibor_3m"),
        "label": "银行间流动性",
        "why": "银行间隔夜利率对资金面最敏感，3 个月利率反映较长期的资金成本。",
        "caveat": "这是口径假设。若指的是宏观流动性（货币供应、信贷），应改用 M2 或新增人民币贷款。",
    },
    {
        "pattern": r"信贷|贷款投放|新增贷款|社会融资",
        "keys": ("cn_new_loans",),
        "label": "信贷投放",
        "why": "用当月新增人民币贷款衡量。",
        "caveat": "只有新增贷款的总量，没有结构（普惠、科创等分项）。",
    },
    {
        "pattern": r"通胀|物价|价格水平",
        "keys": ("cn_cpi_yoy", "cn_ppi_yoy"),
        "label": "物价水平",
        "why": "CPI 同比衡量消费端价格，PPI 同比衡量工业品出厂价格。",
        "caveat": "两个口径不能混用；CPI 是居民消费价格，不含资产价格。",
    },
    {
        "pattern": r"经济增长|经济增速|经济景气",
        "keys": ("cn_gdp_yoy", "cn_pmi"),
        "label": "经济增长",
        "why": "GDP 累计同比衡量增速，制造业 PMI 衡量景气度。",
        "caveat": "GDP 是季度累计口径，PMI 是月度扩散指数，两者不能直接比较。",
    },
    {
        "pattern": r"汇率|人民币贬值|人民币升值",
        "keys": ("usdcnh", "usdcny_mid"),
        "label": "人民币汇率",
        "why": "离岸汇率反映市场供求，中间价反映官方定价。",
        "caveat": "离岸与在岸、市场价与中间价口径不同。",
    },
    {
        "pattern": r"就业|失业",
        "keys": ("cn_unemployment",),
        "label": "就业",
        "why": "用全国城镇调查失业率衡量。",
        "caveat": "只有全国城镇口径，没有分省或分行业数据。",
    },
)

# Policy instruments with no balance or usage series in the catalogue. The event
# verifier only covers FOMC decisions, LPR and the reserve requirement ratio.
POLICY_TERMS: tuple[tuple[str, str], ...] = (
    ("股票回购增持再贷款", "结构性货币政策工具"),
    ("回购增持再贷款", "结构性货币政策工具"),
    ("再贷款", "结构性货币政策工具"),
    ("买断式逆回购", "公开市场操作"),
    ("逆回购", "公开市场操作"),
    ("公开市场操作", "公开市场操作"),
    ("国债买卖", "公开市场操作"),
    ("中期借贷便利", "中期借贷便利"),
    ("MLF", "中期借贷便利"),
    ("常备借贷便利", "常备借贷便利"),
    ("SLF", "常备借贷便利"),
    ("抵押补充贷款", "抵押补充贷款"),
    ("PSL", "抵押补充贷款"),
    ("互换便利", "互换便利"),
    ("SFISF", "互换便利"),
    ("特别国债", "财政工具"),
    ("政策性金融工具", "财政工具"),
    ("碳减排支持工具", "结构性货币政策工具"),
    ("普惠小微贷款支持工具", "结构性货币政策工具"),
    ("存款利率", "利率工具"),
    ("窗口指导", "行政性工具"),
)

VERIFIABLE = "美联储决议、LPR 调整和存款准备金率"


def ifind_connected() -> bool:
    """True when this request carries the caller's own iFinD session."""
    from . import ifind

    return ifind.current() is not None


def match(text: str) -> list[dict]:
    """Concept entries whose pattern matches `text`, most specific first, without overlaps."""
    taken: list[tuple[int, int]] = []
    out = []
    for c in CONCEPTS:
        spans = [m.span() for m in re.finditer(c["pattern"], text or "")]
        spans = [s for s in spans if not any(s[0] < e and b < s[1] for b, e in taken)]
        if spans:
            taken += spans
            out.append(c)
    return out


def policy_terms(text: str) -> list[str]:
    """Policy instruments named in `text` that the catalogue has no series for."""
    q = text or ""
    hits = [(len(p), p, kind) for p, kind in POLICY_TERMS if re.search(re.escape(p), q, re.I)]
    hits.sort(reverse=True)
    out: list[str] = []
    for _, p, _ in hits:
        if not any(p in x for x in out):
            out.append(p)
    return out


def describe(keys) -> list[dict]:
    """Catalogue entries for concept keys, skipping any key that no longer exists."""
    return [BY_KEY[k] for k in keys if k in BY_KEY]
