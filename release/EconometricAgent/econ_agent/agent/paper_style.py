"""Render an expert-mode answer in Chinese-journal (《金融研究》-style) paper form.

The model still writes provenance tags ([工具结果: r14], [bib:key], handles like s6) so
that the checks can run; this module turns the finished text into a paper: citations
become 作者（年份）, tool/handle tags move to 附录 B, English field names become symbols
(Illiq, Spread^CS …), and legacy numeric section headers are renumbered 一、二、…
"""
from __future__ import annotations

import re

VAR_SYMBOLS = {
    "amihud_illiq": "Illiq",
    "cs_spread": "Spread^CS",
    "ar_spread": "Spread^AR",
    "turnover": "Turn",
    "realized_vol": "Vol",
    "size_ln_mv": "Size",
    "bm_ratio": "BM",
    "zero_return_days": "Zeros",
    "volume_ratio": "Vratio",
    "first_treat": "E_i",
    "amount_cap_yi": "Loan",
    "market_cap": "MV",
    "book_equity": "BE",
}
TOOL_NAMES = {
    "propose_design": "识别设计评估",
    "event_window": "事件窗口检验",
    "event_study": "事件研究",
    "construct_variables": "变量构造",
    "policy_facts": "政策事实卡",
    "policy_loans": "获贷公告表",
    "estimate_structural": "结构估计",
    "dose_ratio": "剂量构造",
}
_CN8 = "一二三四五六七八"
_CN_HEAD = re.compile(r"^\s*(?:#{1,4}\s*)?\**\s*(摘要|内容提要|一\s*、|二\s*、|三\s*、|四\s*、|五\s*、|六\s*、|七\s*、)")
_MD_TOP_HEAD = re.compile(r"^\s*#{1,2}(?!#)\s*\**\s*(?![0-7]\s*[\.、)]|[（(][一二三四五六七八九十\d]+[）)])(.+?)\s*\**\s*$")
_UNNUMBERED_TOPICS: tuple[tuple[int, tuple[str, ...]], ...] = (
    (0, ("摘要", "内容提要")),
    (1, ("引言", "导言", "问题的提出")),
    (2, ("制度背景", "文献综述", "文献与研究缺口", "理论机制", "研究假说")),
    (3, ("研究设计", "识别策略", "样本与变量")),
    (4, ("实证结果", "估计结果", "实证分析")),
    (5, ("稳健性", "证伪检验")),
    (6, ("进一步分析", "异质性分析", "机制检验", "拓展分析")),
    (7, ("结论",)),
)
SECTION_NAMES = ["摘要", "一、引言", "二、制度背景、文献综述与研究假说", "三、研究设计",
                 "四、实证结果", "五、稳健性检验", "六、进一步分析", "七、结论与政策启示"]


def _heading_slot(line: str) -> int | None:
    m = _CN_HEAD.match(line)
    if m:
        tok = m.group(1)
        return 0 if tok in ("摘要", "内容提要") else _CN8.index(tok[0]) + 1
    hm = _MD_TOP_HEAD.match(line)
    if hm:
        title = hm.group(1).strip()
        # Ignore paper main `# Title` lines (typically long titles), only match concise section headers
        if len(title) <= 24 and "参考文献" not in title and "附录" not in title:
            for slot, keywords in _UNNUMBERED_TOPICS:
                if any(title.startswith(kw) or kw in title for kw in keywords):
                    return slot
    return None


def _cn_sections(text: str) -> set[int]:
    found: set[int] = set()
    for line in (text or "").splitlines():
        slot = _heading_slot(line)
        if slot is not None:
            found.add(slot)
    return found


def _authors(key: str) -> tuple[str, str, str] | None:
    """Return (first-author surname, year, '作者（年份）') for a bibliography key."""
    try:
        from . import study

        for b in study.bibliography().get("bibliography", []):
            if b.get("key") == key:
                names = [n.strip() for n in str(b.get("authors", "")).split(",") if n.strip()]
                if not names:
                    return None
                who = names[0] if len(names) == 1 else (names[0] + " 和 " + names[1] if len(names) == 2 else names[0] + " 等")
                year = str(b.get("year"))
                return names[0].split()[0], year, f"{who}（{year}）"
    except Exception:  # noqa: BLE001 - citation rendering must never break an answer
        return None
    return None


_BIB_RE = re.compile(r"`?\[bib:([^\]]+?)(?:\[待核验[^\]]*\])?\]`?")


def render_bib(text: str) -> str:
    """[bib:Hillert-Maug-Obernberger-2016] -> Hillert 等（2016）.

    If the author name is already written just before the tag (the model often writes
    "Hillert 等 [bib:...]"), only the year is appended so the name is not duplicated.
    If both author surname and year are already present (e.g. in a bibliography line
    like "Amihud (2002), JFM [bib:Amihud-2002]"), the tag is removed cleanly.
    Also renders bare known bibliography keys written without [bib:...] brackets.
    """
    src = text or ""
    # Strip raw "refs=Key-2016, Key-1995" leaked from mechanism-library.yaml prompt
    src = re.sub(r"\brefs=[A-Za-z0-9_'\-]+(?:\s*,\s*[A-Za-z0-9_'\-]+)*\s*", "", src)

    def rep(m: re.Match) -> str:
        info = _authors(m.group(1).strip())
        if not info:
            return m.group(0)
        surname, year, full = info
        before = src[max(0, m.start() - 120):m.start()]
        if surname and surname in before:
            if year and year in before:
                return ""
            return f"（{year}）"
        return full

    out = _BIB_RE.sub(rep, src)
    # Render bare known bib keys like "Hillert-Maug-Obernberger-2016" or "Rambachan–Roth-2023"
    def rep_bare(m: re.Match) -> str:
        raw_key = re.sub(r"[–—]", "-", m.group(0))
        info = _authors(raw_key)
        return info[2] if info else m.group(0)

    out = re.sub(r"(?<![A-Za-z0-9_])[A-Z][A-Za-z'\-–—]+[-–—](?:18|19|20)\d{2}\b", rep_bare, out)
    out = re.sub(r"[ \t]+（(\d{4})）", r"（\1）", out)
    out = re.sub(r"（(\d{4})）（\d{4}）", r"（\1）", out)
    # "Hillert-Maug-Obernberger 等 Hillert 等（2016）" -> "Hillert-Maug-Obernberger 等（2016）"
    out = re.sub(r"([A-Z][\w'\-]+) 等 [A-Z][\w'\-]+ 等（(\d{4})）", r"\1 等（\2）", out)
    # "Miller 与 McConnell Miller 和 McConnell（1995）" -> "Miller 与 McConnell（1995）"
    out = re.sub(r"([A-Z][\w'\-]+) ([A-Z][\w'\-]+) 和 ([A-Z][\w'\-]+)（(\d{4})）", r"\1（\4）", out)
    out = re.sub(r"[ \t]+\n", "\n", out)
    return out


_TAG_RE = re.compile(r"\s*\[工具结果[:：]\s*([^\]]+)\]")


def strip_tool_tags(text: str) -> tuple[str, list[str]]:
    tags: list[str] = []

    def rep(m: re.Match) -> str:
        tags.append(m.group(1).strip())
        return ""

    out = _TAG_RE.sub(rep, text or "")
    return re.sub(r"[ \t]+\n", "\n", out), tags


def _replace_line(line: str) -> str:
    for k, v in VAR_SYMBOLS.items():
        line = re.sub(rf"(?<![A-Za-z0-9_]){re.escape(k)}(?![A-Za-z0-9_])", v, line)
    for k, v in TOOL_NAMES.items():
        line = re.sub(rf"(?<![A-Za-z0-9_]){re.escape(k)}(?![A-Za-z0-9_])", v, line)
    line = re.sub(r"[（(]\s*s\d+\s*[）)]", "", line)
    return line


def replace_field_names(text: str) -> str:
    """Swap field/tool identifiers for paper symbols in prose; leave tables and code blocks alone."""
    out, fence = [], False
    for line in (text or "").splitlines():
        if line.strip().startswith("```"):
            fence = not fence
            out.append(line)
            continue
        if fence or line.lstrip().startswith("|"):
            out.append(line)
        else:
            out.append(_replace_line(line))
    return "\n".join(out)


_SEC_NUM = re.compile(r"^(\s*#{1,3}\s*|\s*)([0-7])\s*[\.、]\s*(?=\S)")


def renumber_sections(text: str) -> str:
    """Legacy 0–7 headers -> 一、…八、 (only when the text has no Chinese headers yet)."""
    if _cn_sections(text):
        return text
    out = []
    for line in (text or "").splitlines():
        m = _SEC_NUM.match(line)
        if m:
            line = _SEC_NUM.sub(lambda mm: f"{mm.group(1)}{_CN8[int(mm.group(2))]}、", line, count=1)
        out.append(line)
    return "\n".join(out)


def appendix_b(tags: list[str], run_id: str = "") -> str:
    ids = "、".join(dict.fromkeys(tags)) or "—"
    where = f"hub_runs/{run_id}/" if run_id else "hub_runs/<run_id>/"
    return ("\n\n## 附录 B 复算说明\n\n"
            f"本文数值均由本地研究环境计算并复核（结果编号：{ids}）。变量构造与检验记录见 `{where}`，"
            "进入对应 `analysis_*` 目录执行 `python replay.py` 可复算；字段与工具的原始名称见该目录下的记录。")


def paperize(text: str, run_id: str = "") -> str:
    """Full paper rendering pass applied to a finished expert answer."""
    t = render_bib(text or "")
    t, tags = strip_tool_tags(t)
    t = replace_field_names(t)
    t = renumber_sections(t)
    if tags and "附录 B" not in t:
        t = t.rstrip() + appendix_b(tags, run_id)
    return t
