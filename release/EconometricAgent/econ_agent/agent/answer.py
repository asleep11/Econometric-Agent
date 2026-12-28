"""Answers that do not need data: mechanism explanations and hypothetical scenarios.

These are fixed, reviewed texts. They state no numbers about real markets, so
there is nothing to verify against data. A model may add commentary elsewhere,
but these paragraphs are what the user sees first.
"""
from __future__ import annotations

import re

from ..datahub.planner import CLAIM_CN, Plan

_EXPLAIN = [
    (r"降息.{0,12}(债券|债).{0,6}(价格)?.{0,4}(跌|下跌|反而跌)|降息.{0,10}收益率.{0,4}(上升|上行|反而涨|涨)",
     "降息后债券价格下跌并不矛盾，常见原因有三个。\n\n"
     "1. **市场已经提前定价。** 债券价格反映的是对未来利率的预期。如果市场预期降 50 个基点，央行只降了 25 个基点，"
     "或者表态说之后不再降，对市场来说就是“比预期更鹰派”。这时长端收益率可能上升，债券价格随之下跌。\n"
     "2. **长端收益率不只由政策利率决定。** 10 年期收益率包含对未来经济增长、通胀和期限溢价的判断。"
     "降息如果让市场相信经济会好转、通胀会回升，长端收益率反而可能上行。\n"
     "3. **短端和长端反应不同。** 政策利率主要影响短期限，所以常见的情况是短端下行、长端不动甚至上行，收益率曲线变陡。\n\n"
     "债券价格与收益率反向变动：收益率从 2.00% 升到 2.05%，叫作上升 5 个基点，对应的债券价格下跌。"
     "要判断某次降息属于哪种情况，需要具体的日期、国家和期限，再对比决议前市场的预期。"),
    (r"美联储.{0,12}(影响|传导).{0,8}(中国|中债|人民币)|美元.{0,6}(降息|加息).{0,10}(中国|中债)",
     "美联储决议主要通过三条渠道影响中国国债收益率：中美利差和资本流动、人民币汇率压力，"
     "以及人民银行跟随或背离的政策空间。中国国债市场以国内投资者为主，国内的货币政策、经济数据和供求关系通常更重要，"
     "所以单次美联储决议后的中债变动往往较小，方向也不稳定。"),
    (r"收益率.{0,6}(和|与|跟).{0,4}价格|价格.{0,6}(和|与|跟).{0,4}收益率|为什么.{0,8}收益率.{0,6}(反向|相反)",
     "债券的票息和到期还款是固定的。市场收益率上升时，新发行的债券票息更高，已有债券只能降价出售，"
     "买方的到期收益率才能和市场持平。所以收益率与价格反向变动。久期越长，同样的收益率变化引起的价格变化越大。"),
]

_FALLBACK = ("这是机制或概念问题，不需要先补日期或代码。本地解释库还没有覆盖这个问题。"
             "选用已配置的模型后再问一次，可以得到解释；如果想分析具体事件，请说明国家、日期和要观察的变量。")


def explain(question: str, mode: str = "daily") -> str:
    for pattern, text in _EXPLAIN:
        if re.search(pattern, question):
            out = text
            break
    else:
        out = _FALLBACK
    if mode != "daily" and out is not _FALLBACK:
        out += ("\n\n**深入一步** 用事件研究区分预期内和预期外的部分：用联邦基金期货或 OIS 隐含利率测得决议中的意外部分，"
                "再看收益率在窄窗口内的反应。日度数据的窗口里混有其他消息，结论要谨慎。")
    if mode == "expert" and out is not _FALLBACK:
        out += ("\n\n**识别要点** 估计对象是单位意外冲击下收益率的变化。需要多次决议的样本，"
                "控制同一窗口内的国内数据发布和政策操作，并检查时区对齐（美东 14:00 发布对应北京时间次日凌晨）。")
    return out


def scenario(plan: Plan, mode: str = "daily") -> str:
    sc = plan.scenario or {}
    direction = sc.get("direction")
    bp = sc.get("bp")
    move = (CLAIM_CN.get(direction, "调整") if direction else "调整") + (f" {bp:g} 个基点" if bp else "")
    target = "中国国债收益率"
    if plan.issuer == "US":
        target = "美国国债收益率"
    if plan.tenor_years:
        target = target.replace("国债", f"{plan.tenor_years} 年期国债")
    L = [f"**这是假设情景，不是已经发生的决议。** 以下是“美联储{move}”时{target}可能的走向，只讨论条件和方向，不给数值预测。"]
    if direction == "cut":
        L.append("- 如果降息在市场预期之内，消息公布时收益率往往变化不大，因为价格已经提前反映。\n"
                 "- 如果降息幅度超出预期，中美利差收窄、人民币压力减轻，人民银行的宽松空间变大，中国国债收益率有下行倾向。\n"
                 "- 如果降息被解读为美国经济明显转弱，全球避险情绪上升，也会压低收益率。\n"
                 "- 反向因素：如果国内同期公布强劲数据、财政发债增加或央行收紧流动性，国内因素可能盖过外部影响。")
    elif direction == "hike":
        L.append("- 加息超出预期时，中美利差扩大、人民币承压，人民银行降息空间受限，中国国债收益率可能上行或下行放缓。\n"
                 "- 如果加息在预期之内，影响通常有限。\n"
                 "- 国内经济偏弱、宽松预期强时，国内因素可能主导，收益率仍可能下行。")
    else:
        L.append("- 结论取决于调整方向和是否超出市场预期，请说明假设的方向和幅度。")
    L.append("要对照历史，可以问一个已经发生的决议，例如「2024年12月美联储降息后中国10年期国债收益率怎么变」，"
             "联网模式会核实决议并计算前后变化。")
    if mode == "expert":
        L.append("**方法** 情景推演需要事先给定冲击大小和传导弹性，弹性可以从历史意外冲击的事件研究或 VAR 中估计。"
                 "本系统目前没有估计这个弹性，所以不给点预测。")
    return "\n\n".join(L)
