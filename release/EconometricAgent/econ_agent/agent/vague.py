"""Local understanding of a vague research question, for the built-in engine.

The rule planner answers questions whose wording names a catalogue variable, a bond
tenor or one of three verifiable policy events. Everything else ("探究股东增持再贷款
对于流动性的影响") used to fall through to a four-line template that asked the user to
supply a research object, a goal and a date range.

This module handles exactly that fall-through, the way the research agent would:
it looks the wording up in the same catalogue search the agent's `search_series`
uses, maps an abstract word to the variables that can stand for it, names the
policy instruments the catalogue cannot measure, and states what the question
still needs. It fetches nothing and states no market facts, so there is nothing
here to verify against data.
"""
from __future__ import annotations

import re

from ..datahub import concepts
from ..datahub.planner import EFFECT_RE, EXPLAIN_RE, RELATION_RE

TASK_WORDS = (
    (RELATION_RE, "两个变量之间的关系", "关系类问题"),
    (EFFECT_RE, "一个因素对另一个变量的影响", "影响类问题"),
)


# Domains whose own guidance in `intake.guide` is generic enough that a concrete
# statement of the data gap is more useful. "other" is the four-line template;
# "policy" asks the user to name the policy even when they already did. Every other
# domain (regional, documents, bond, finance, commodity, stock, paper, file, concept)
# has guidance specific to it and is left alone.
VAGUE_KINDS = ("other", "policy")

# Mirrors the condition under which `intake.guide` offers the panel upload for a policy
# question. That guidance fits, so a question it covers keeps it even if it also
# mentions an abstract word or a policy tool.
PANEL_RE = r"分批|分期|交错|试点|面板|双重差分|DID|staggered"


def is_vague(plan, kind: str) -> bool:
    """True when the rule planner found nothing to do and only generic guidance would be shown.

    A plan that already names variables, an event, documents, a scenario or a gap is
    answered by the existing paths, so it is not vague.
    """
    if kind not in VAGUE_KINDS:
        return False
    if plan is None:
        return True
    return not (plan.variables or plan.event or plan.documents or plan.scenario or plan.missing
                or plan.input_error or plan.edb)


def _search(question: str) -> list[dict]:
    """The agent's own catalogue search, so both paths see the same candidates."""
    from .tools import search_catalog

    return search_catalog(question)["matches"]


def _rows(matches: list[dict]) -> list[str]:
    lines = ["| 序列 | 频率 | 单位 | 依据 |", "|---|---|---|---|"]
    for m in matches:
        via = m.get("matched_via") or "问题中直接提到"
        lines.append(f"| {m['name']}（`{m['id']}`） | {m['frequency']} | {m['unit']} | {via} |")
    return lines


def understand(question: str, *, kind: str, plan, mode: str = "daily") -> str | None:
    """A specific answer for a vague question, or None when the template should stay."""
    q = str(question or "").strip()
    if not q or re.search(EXPLAIN_RE, q):
        return None
    if not is_vague(plan, kind):
        return None
    if kind == "policy" and re.search(PANEL_RE, q, re.I):
        return None  # the staggered-adoption guidance and its upload button fit this question

    goal, goal_kind = next(((g, k) for p, g, k in TASK_WORDS if re.search(p, q)),
                           ("研究对象的变化", "待明确的研究问题"))
    mapped = concepts.match(q)
    terms = concepts.policy_terms(q)
    if not mapped and not terms:
        return None  # nothing to say beyond the template

    matches = _search(q)
    lines = [f"**已理解** 这是一个{goal_kind}，想看{goal}。本地引擎无法为这个措辞自动取数，"
             "但可以先说清楚哪些数据拿得到、哪些拿不到。"]

    if matches:
        lines += ["", "**目录里可以取到的序列**", *_rows(matches)]
        for c in mapped:
            lines.append(f"- 「{c['label']}」的口径假设：{c['why']}{c['caveat']}")
    else:
        lines += ["", "**目录里没有可以直接对应这个措辞的序列。**"]

    if terms:
        joined = "、".join(terms)
        ifind_on = concepts.ifind_connected()
        lines += ["", "**数据缺口**",
                  f"- 免费数据目录没有{joined}的规模、余额或使用数据，无法直接度量这个政策工具本身，"
                  "也就无法把它的强度和结果变量放在同一张表里。",
                  f"- 事件核实目前只覆盖{concepts.VERIFIABLE}，不包含这个工具。",
                  "- iFinD 可以按 EDB 指标 ID 取数。是否收录该工具，本程序没有核实过，"
                  "需要你在 iFinD 终端查到 ID 后提供；我不会编造 ID。",
                  "- 本地引擎只能取免费目录里的序列，不支持任意 EDB 指标 ID。"
                  + ("已连接 iFinD：选用支持工具调用的模型后，可用 get_series 的 ifind_edb:<ID> 取数。"
                     if ifind_on else "连接 iFinD 并选用支持工具调用的模型后，可用 get_series 的 ifind_edb:<ID> 取数。")]

    lines += ["", "**要继续，需要你决定一件事**"]
    if len(mapped) > 1:
        lines.append("- 口径：上表里有不止一种衡量方式，选哪一种会改变结论，请指定其中一种。")
    if terms:
        lines.append("- 政策变量：提供 iFinD 的 EDB 指标 ID（形如 `G009035746`）并改用研究代理取数，"
                     "或上传包含该工具使用量的面板数据；两者都没有时，只能用政策生效时点做事件研究。")
    if not re.search(r"(?:19|20)\d{2}", q):
        lines.append("- 时间范围：问题里没有年份。")

    if mode != "daily":
        lines += ["", "**分析思路** 先用上述序列做描述性比较（水平、变化、窗口前后差），"
                  "再判断能否支撑更进一步的估计。单次前后的变化只是描述，不构成因果证据。"]
    if mode == "expert":
        lines += ["", "**识别与复核** 影响类问题需要先定义反事实：若该政策没有出台，结果变量会怎样变化。"
                  "没有政策强度的连续变量时，只能用生效时点做事件研究或双重差分，"
                  "并需要平行趋势、无预期、无溢出和同期无其他政策干扰。"]
    return "\n".join(lines)
