"""v0.10 research agent: the model plans and calls tools, the program checks.

Loop: system prompt + conversation summary + question -> model -> tool calls ->
deterministic tool results -> model ... -> final answer. The final answer is
checked so every number in it appears in some tool result; if not, the model is
asked once to fix it; remove unsupported claims if correction fails.
"""

from __future__ import annotations

import asyncio
from . import study
import datetime as dt
import json
import os
import re
import uuid
from pathlib import Path

from .llm_client import ModelConfig
from .tool_llm import call_model
from .tools import Toolbox

MAX_STEPS = 14
MAX_RESULT_CHARS = 6000

SYSTEM = """你是一名资深的金融计量研究员，在一个有数据和计量工具的研究环境里回答用户的问题。今天是 {today}。

工作方式
1. 先弄清用户真正想知道什么：描述、预测、归因还是因果；研究对象、时间、比较对象各是什么。问题模糊时，自己做出合理、可说明的假设并继续，不要把问题推回给用户。只有缺少的信息会根本改变研究对象、且无法合理假设时，才在最终回答里提一个简短的问题。
2. 用户的说法可能有误（例如说“降息”但实际是加息）。涉及具体事件，先用工具核实再分析，并在回答中指出差异。
3. 对“影响”“冲击”“传导”类问题，单次事件前后的变化只是描述。能做多事件估计时就做：用 build_fomc_shock 构造冲击，再用 event_study 或 local_projection 估计；关系类问题用 regress / correlate / var_irf。说明识别假设与局限。
4. 需要什么数据就去找：先 search_series，再 get_series。目录里没有的，如实说明，并给出能做的替代方案。不要编造数据或接口。
5. 指数和A股日线用 get_series。用户明确指定 OpenBB 时传 provider="openbb"，失败后说明原因，不得自行换源。默认用 auto，说明实际来源、复权口径和有效日期。仅有价格和回归时不得声称完成策略回测。
6. 纯概念或机制问题，可以直接用你的专业知识回答，不必调用工具；但不要给出关于真实市场的具体数字，除非来自工具。

数字规则（必须遵守）
- 回答中关于数据、估计、日期、事件的每一个数字，都必须来自本次工具返回的结果，原样引用或按结果四舍五入。不得心算新数字，不得引用记忆里的数据。
- 利率变化用基点（bp）表述；说明单位、样本区间、样本量和来源。
- 区分统计显著与经济意义；不显著就说不显著。相关不等于因果。

回答格式
- 用中文 Markdown。第一段直接回答用户的问题。随后给证据（表格或要点）、方法与假设、局限。
- 引用图片用 ![说明](figure:编号)，编号来自工具返回的 figure 字段。
- {mode_rule}
- 不要列出“请补充……”之类的模板清单；不要复述工具调用过程。
"""

MODE_RULES = {
    "daily": (
        "日常模式（对比深度研究）：结果要直观、清晰、数据支撑充分，结论简明好懂（第一段直接给一句话总结，再列 3–5 个核心数据要点，说明单位、样本量与数据口径，少堆砌学术术语；若工具生成了图表则引用 ![图表说明](figure:编号)，纯数值计算或理论推导无图时不必插图；若题干要求特定输出结构如 JSON/CSV 列名/小数位数须完整提供）。"
        "遇到“今天股市/盘面如何”优先调用 market_overview（若用户同时问某个行业如通信/半导体是否跑赢大盘，直接传 sectors=['通信'] 一次完成大盘全景+行业超额收益与Beta/Alpha对比）；"
        "单独问某个行业板块（如“通信行业跑赢大盘了吗”“半导体板块走势”）优先调用 sector_alpha_diagnosis（或用 search_series/get_series 读取 index:801xxx.SW / sector:板块名）；"
        "遇到个股日常询问优先调用 stock_alpha_diagnosis（输出所属行业走势对比、相对大盘的Alpha与Beta回归结果）；"
        "遇到房价（未指明地区默认按全国口径）、衣服价格波动（衣着CPI）、国债收益率或其他宏观/商品趋势与预测问题，优先调用 smart_forecast_analyze"
        "（输出趋势性、周期性/季节性判断、K-Means状态聚类，以及OLS/ARMA/决策树/随机森林/支持向量机SVR样本外最优模型的未来预测与参考区间）。"
    ),
    "deep": "深度研究模式：在结论之外说明传导机制、替代解释和稳健性。",
    "expert": (
        "学术专家模式（金融计量论文体）：按中文学术期刊（《金融研究》体例）组织回答，正文用中文序号，禁止 0–7 数字编号与英文字段名："
        "**题目**（不超过 20 字）；**摘要**（200–300 字：问题、数据、方法、发现、含义，不出现工具名与句柄）；**关键词**（3–5 个）。"
        "一、引言（研究故事与背景总览：核心故事线、为什么值得研究、为什么会发生、历史镜像与异同、本文做法与主要发现）；"
        "涉及具体政策的时间线、额度、利率必须先调用 `policy_facts`，正文日期与参数用脚注或「表 1 政策沿革」注明 `pf_*`/`st_*` id；历史镜像只取提示中【历史镜像】条目；未收录写 `[待核验]`。"
        "二、制度背景、文献综述与研究假说（（一）制度背景：表 1 政策沿革；（二）研究假说：按【机制库】至少 4 条 H1…Hk，含 ≥1 条符号相反的反向渠道、≥1 条机械效应与异质性预测；"
        "文献写「作者（年份）」并附 `[bib:key]`，只能引用提示中【文献 key】）。"
        "三、研究设计（（一）样本与数据；（二）变量定义：表 2 四列「符号｜变量名称｜度量方法｜数据来源」，正文与表格只用符号 Illiq、Spread^CS、Spread^AR、Turn、Vol、Size、BM、Dose，字段名只在表 2 出现一次；"
        "（三）模型设定：公式、下标说明、聚类层级）；变量优先调用 `construct_variables` 构造 amihud_illiq / cs_spread / ar_spread / zero_return_days / turnover / realized_vol / size_ln_mv / bm_ratio；"
        "个股用 `stock:XXXXXX.SH` 或 `ifind:<code>`（两者都带 amount/turnover/market_cap/pb）；判断流动性方向只用价差或价格冲击类变量，量比与成交量是活跃度不是流动性。"
        "四、实证结果（（一）描述统计（二）基准回归（三）机制检验（四）异质性）；末尾附设计卡 JSON（estimand/level/treatment_date_kind/comparison/outcome/scale_check/dose），"
        "并调用 `propose_design`（传 level/scale_check/dose），原样报告 ready_to_estimate、缺失变量与 warnings；"
        "滚动均值或重叠窗口的前后比较一律用 `event_window`（window=滚动窗口长度，可加 benchmark），报告 t_nw、p_block、effective_n，不得用 run_python 手写 Welch t；未跑数据则给 If–Then 决策树。"
        "实证结果须配图：图 1 事件研究系数图（`event_study` 返回 figure）、图 2 处理组—对照组事件窗口图（`event_window` 带 benchmark）、图 3 窗口稳健性图（`event_window` 传 alt_windows=[10,20,40] 返回 robustness_figure）；"
        "正文用 `![图 1 事件研究系数](figure:fN)` 引用并在图下写图注（样本、窗口、推断方法）；"
        "图是硬性要求：只要本轮取到了任何日度序列（哪怕只是单只股票或一个指数），就必须跑 `event_study` 与 `event_window` 出 图 1/2/3，不得以“面板未就绪”“尚未批量取数”“本节尚未运行回归”为由跳过；"
        "确实没有日度序列时才可写未执行；没有图就不要声称做了回归。"
        "五、稳健性检验（Referee 2 最致命的 2–3 个质疑 + 安慰剂/敏感性 + 6 项内生性自检；报告 alt_windows 各窗口的 diff、t_nw、p_block 并引用稳健性图）。"
        "六、进一步分析（机制拆解或异质性，可用 `search_journals` 补充文献锚点）。"
        "七、结论与政策启示（局限与反共识提醒；若 ready_to_estimate=false，写“当前设计不能识别方向”而非“方向不支持”）。"
        "参考文献（按作者姓氏排序，只列正文引用过的）。"
        "附录 A 变量构造与数据来源；附录 B 复算说明（句柄、result_id、工具名只出现在这里，正文不得出现）。"
        "数字溯源铁律：严禁心算新数字；正文数字后用 `[工具结果: <句柄或 analysis 名>]`、`[文件原文: <pf_* 或文档 id>]` 或 `[待核验]` 标注，标签里的 id 必须真实存在于本轮工具结果（渲染时工具结果标签会自动收进附录 B）。"
        "最后一行必须是 `结论等级: A|B|C|D（等级名）—— 一句话理由`（A 因果 / B 关联 / C 描述 / D 暂停）；没有 ready_to_estimate=true 的设计时最高只能 C。"
    ),
}


def _compact(obj, limit=MAX_RESULT_CHARS) -> str:
    if isinstance(obj, dict):
        obj = {k: v for k, v in obj.items() if not str(k).startswith("_")}
    s = json.dumps(obj, ensure_ascii=False, default=str)
    if len(s) <= limit:
        return s
    if isinstance(obj, dict) and "path" in obj:
        o = dict(obj)
        o["path"] = o["path"][:: max(1, len(o["path"]) // 12)]
        o["note_truncated"] = "路径已抽样显示"
        s = json.dumps(o, ensure_ascii=False, default=str)
    return s[:limit] + "…（已截断）"


_NUM_RE = re.compile(r"(?<![A-Za-z0-9.])[-−+]?\d+(?:\.\d+)?(?![0-9])")


def unverified_numbers(text: str, known: set[str], question: str, extra: set[str] = frozenset()) -> list[str]:
    """Numbers in the answer that no tool produced (ignores list markers, years in the question, small integers)."""
    body = re.sub(r"!\[[^\]]*\]\(figure:[^)]+\)", "", text)
    # [bib:Key-2016] is a citation, not a data number: drop it (and a nested [待核验] if any) before scanning
    body = re.sub(r"\[bib:[^\]]*\[待核验[^\]]*\]\]", "", body)
    body = re.sub(r"\[bib:[^\]]*\]", "", body)
    # Academic citation years in parentheses, e.g. (2002), （2016）, (2008–2009), bare bib keys (Author-2016), and raw refs=Key-YYYY
    body = re.sub(r"\brefs=[A-Za-z0-9_'\-]+(?:\s*,\s*[A-Za-z0-9_'\-]+)*", "", body)
    body = re.sub(r"\b[A-Za-z][A-Za-z'\-–—]+[-–—](?:18|19|20)\d{2}\b", "", body)
    body = re.sub(r"[（(]\s*(?:19|20)\d{2}(?:\s*[-–—~]\s*(?:19|20)\d{2})?\s*[）)]", "", body)
    # Strip publication years inside the 参考文献 section (markdown heading or bold heading)
    def _strip_bib_years(m: re.Match) -> str:
        return re.sub(r"\b(?:18|19|20)\d{2}\b", "", m.group(0))
    body = re.sub(r"(?ms)^(?:#{1,4}\s*|\*\*\s*)参考文献\b.*?(?=^(?:#{1,4}\s|\*\*\s*附录)|\Z)", _strip_bib_years, body)
    # Remove structural numbering only at the start of an actual Markdown heading.
    body = re.sub(r"(?m)^([ ]{0,3}#{1,6} +)\d+(?:\.\d+)+[ \t]+(?=[^%％\d\s])", r"\1", body)
    body = re.sub(r"(?<=\d),(?=\d{3}(?:\D|$))", "", body)
    body = re.sub(r"(?<!\d)(\d{4})-(\d{2})-(\d{2})(?!\d)", r"\1 \2 \3", body)
    body = re.sub(r"\]\([^)]*\)", "]", body)
    # Numbers explicitly marked as [待核验] / [待核验: ...] are already surfaced honestly.
    body = re.sub(r"[-−+]?\d+(?:\.\d+)?\s*(?:%|％|bp|个基点|亿元|万亿元|万元|元|倍|年|月|日)?\s*\[待核验[^\]]*\]", "[待核验]", body)
    q_norm = question.replace("−", "-")
    q_nums = set(re.findall(r"\d+(?:\.\d+)?", q_norm)) | {
        tok.lstrip("+") for tok in re.findall(r"[-+]?\d+(?:\.\d+)?", q_norm)
    }
    # Strip scientific-notation numbers whose float value matches a known tool number
    known_floats = []
    for k in known if re.search(r"\d[eE][+-]?\d", body) else ():
        try:
            kf = float(k)
            if kf == kf:
                known_floats.append(kf)
        except ValueError:
            pass

    def _strip_verified_sci(m: re.Match) -> str:
        tok = m.group(0).replace("−", "-")
        try:
            val = float(tok)
        except ValueError:
            return m.group(0)
        tol = max(abs(val) * 1e-2, 1e-12)
        if any(abs(kf - val) <= tol for kf in known_floats):
            return " "
        return m.group(0)

    if known_floats:
        body = re.sub(r"(?<![A-Za-z0-9.])[-−+]?\d+(?:\.\d+)?[eE][-+]?\d+\b", _strip_verified_sci, body)
    # conventions, not data: confidence levels, significance thresholds, "per 1bp", "100 bp = 1 pp"
    body = re.sub(r"(?:90|95|99)\s*%\s*(?:置信|的置信|CI|confidence)", "置信", body, flags=re.I)
    body = re.sub(r"(?:p|P)\s*[<＜]\s*0?\.(?:01|05|1)\b", "p<阈值", body)
    body = re.sub(r"(?:0?\.(?:01|05|10?))\s*(?:的)?(?:显著性)?水平", "显著性水平", body)
    body = re.sub(r"(?<![0-9.])\+?1\s*(?:bp|个基点)", "单位冲击", body, flags=re.I)
    body = re.sub(r"100\s*(?:bp|个基点)\s*=\s*1\s*个?百分点", "", body, flags=re.I)
    bad = []
    for m in _NUM_RE.finditer(body):
        raw = m.group(0).replace("−", "-").lstrip("+")
        line_start = body.rfind("\n", 0, m.start()) + 1
        prefix = body[line_start : m.start()].strip()
        if prefix in ("", "-", "*") and body[m.end() : m.end() + 1] in (".", "、", ")") and len(raw) <= 2:
            continue  # numbered list marker
        if (
            raw in known
            or raw in extra
            or (
                raw in q_nums
                and not re.match(r"\s*(?:%|％|bp|基点|个基点|个百分点|倍)", body[m.end() :], re.I)
            )
        ):
            continue
        if re.fullmatch(r"0\d{5}", raw):
            bad.append(raw)
            continue
        try:
            v = float(raw)
        except ValueError:
            continue
        if (
            v.is_integer()
            and 0 <= v <= 12
            and not re.search(r"收益率|回撤|系数|夏普", prefix[-6:])
            and not re.match(r"\s*(?:%|％|bp|基点|个基点|个百分点|倍)", body[m.end() :], re.I)
        ):
            continue  # counts, horizons, months, list positions
        if raw.isdigit() and 1990 <= int(raw) <= 2100:
            if raw in known:
                continue
        # tolerate one more rounding step: 0.0891 -> 0.09, 1.5368 -> 1.54
        if "." in raw:
            nd = len(raw.split(".")[1])
            if any(_close(k, raw, nd) for k in known if "." in k and len(k.split(".")[1]) > nd):
                continue
        bad.append(m.group(0))
    return list(dict.fromkeys(bad))


def _local_followup(log: list[dict], remaining: int) -> str:
    """Redirect an exploratory loop without assuming that execution means completion."""
    if not log or log[-1]["tool"] not in {"inspect_local_data", "run_local_python"}:
        return ""
    scripts = [row for row in log if row["tool"] == "run_local_python"]
    if not scripts and sum(e["tool"] == "inspect_local_data" for e in log) >= 2:
        return (
            "数据目录已经挂载。DATA_DIR 是预定义 Path 变量，不是文件夹名或环境变量。"
            "直接用 load_table('表名', columns=[...], filters=[...]) 读表。文件写到当前目录。"
            "若使用 CSMAR，日行情用 TRD_Dalyr，月收益和市值用 TRD_Mnth，月末状态用 TRD_ST_Monthly，"
            "财务科目从 FS_Combas、FS_Comins 取，公告日查 IAR_Rept。仅使用目录中存在的表。"
            "不要搜索目录或逐个核查异常个股。现在直接编写一份完整的 run_local_python 脚本，"
            "从读表到全部统计量、导出和打印。若指定文件名不同，按字段含义利用等价表并说明替代。"
        )
    if not scripts:
        return ""
    last = scripts[-1]
    args = last["arguments"]
    code = str(args.get("code", ""))
    prev = scripts[-2]["arguments"] if len(scripts) > 1 else {}
    duplicate = (code.strip() and code.strip() == str(prev.get("code", "")).strip()) or (
        args.get("objective") and args["objective"] == prev.get("objective"))
    if (re.search(r"listdir|\.glob\(|\.rglob\(|\.iterdir\(|getcwd|os\.walk|os\.environ", code)
            and not re.search(r"load_table|read_parquet|read_csv", code)) or "禁止读取" in str(last.get("error")):
        return (
            "停止查找路径。直接使用内置的 load_table('表名')，不需要导入或设置目录。"
            "例如读 CSMAR 月表用 m = load_table('TRD_Mnth', columns=['Stkcd','Trdmnt','Mretwd'])。"
            "按题目选择相应表和列，补齐计算、导出和打印。"
        )
    if not last["ok"]:
        return "修复报错后重算。merge_asof 的时间键要转成相同的日期或数值类型，双方各自按时间键全局升序，证券代码作 by 键。" if "merge_asof" in code else ""
    if duplicate or len(scripts) in (3, 6, 9) or remaining <= 2:
        return (
            f"本轮还剩 {remaining} 步。停止探表和追查个别异常值。优先完成用户要求的核心结果。"
            "若主统计量还没有输出，下一步必须在一次完整计算中输出主要估计、检验、样本量与所需文件。"
            "已有结果齐全就立即给出最终回答。未解决的次要疑点作为局限说明，禁止编造。"
        )
    return ""


def _verified_fragments(text: str, known: set[str], question: str) -> str:
    """Keep verified table rows and complete fenced blocks in their original order."""
    kept = []
    fence = []
    for line in text.splitlines():
        if fence or line.lstrip().startswith(("```", "~~~")):
            fence.append(line)
            if len(fence) > 1 and line.strip() == fence[0].lstrip()[:3]:
                block = "\n".join(fence)
                if not unverified_numbers(block, known, question):
                    kept.append(block)
                fence = []
        elif "|" in line or line.lstrip().startswith("#"):
            if not unverified_numbers(line, known, question):
                kept.append(line)
        else:
            kept.append("".join(s for s in re.split(r"(?<=[。！？])", line)
                                if not unverified_numbers(s, known, question)))
    return "\n".join(kept).strip()


def _close(k: str, raw: str, nd: int) -> bool:
    try:
        fk = float(k)
        if f"{round(fk, nd):.{nd}f}" == raw:
            return True
        fr = float(raw)
        return abs(fk - fr) <= 0.500001 * (10 ** (-nd))
    except ValueError:
        return False


_TAG_TOOL = re.compile(r"\[工具结果[:：]\s*([^\]]+)\]")
_TAG_DOC = re.compile(r"\[文件原文[:：]\s*([^\]]+)\]")
_TAG_BIB = re.compile(r"\[bib:([^\]]+)\]")
_GRADE_RE = re.compile(r"结论等级[:：]\s*([ABCD])")
_SECTION_LINE = re.compile(r"^\s*(#{1,4}\s*)?(\*\*)?\s*([0-7])\s*[\.、)]\s*(.*)$")
_SECTION_TITLES = {
    0: ("研究故事", "背景", "总览"), 1: ("研究问题", "估计量", "目标"),
    2: ("机制", "假说", "经济"), 3: ("变量", "数据"), 4: ("识别", "方法"),
    5: ("结果", "诊断"), 6: ("稳健", "证伪", "挑战"), 7: ("局限", "反共识", "提醒"),
}


def missing_sections(text: str) -> list[int]:
    """Which of the 8 paper slots are absent (0 摘要, 1–7 = 一、…七、).

    Accepts either the Chinese journal headings or the legacy 0–7 numeric headers
    (a numeric header counts when it is a Markdown heading, bold, or its title matches
    the known topic — so plain numbered lists are not mistaken for sections).
    """
    from .paper_style import SECTION_NAMES, _cn_sections

    cn = _cn_sections(text)
    if cn:
        return [i for i in range(8) if i not in cn]
    found: set[int] = set()
    for line in (text or "").splitlines():
        m = _SECTION_LINE.match(line)
        if not m:
            continue
        n, rest = int(m.group(3)), m.group(4)
        if m.group(1) or m.group(2) or any(k in rest for k in _SECTION_TITLES[n]):
            found.add(n)
    return [i for i in range(8) if i not in found]


def _bib_keys() -> set[str]:
    try:
        from . import study

        bib = study.bibliography()
    except Exception:  # noqa: BLE001 - citation check must never break an answer
        return set()
    return {str(b.get("key")) for b in bib.get("bibliography", []) if b.get("key")}


def _valid_tool_ids(tool_log: list[dict], results: dict) -> set[str]:
    ids: set[str] = {str(e.get("tool")) for e in (tool_log or []) if e.get("tool")}
    for rid, r in (results or {}).items():
        if not isinstance(r, dict) or not r.get("ok"):
            continue
        ids.add(str(rid))
        if r.get("analysis"):
            ids.add(str(r["analysis"]))
        if r.get("handle"):
            ids.add(str(r["handle"]))
        for row in r.get("constructed") or []:
            if isinstance(row, dict) and row.get("handle"):
                ids.add(str(row["handle"]))
        blob = json.dumps(r, ensure_ascii=False, default=str)
        ids.update(re.findall(r"\bs\d+\b", blob))
    return ids


def _valid_doc_ids(results: dict, extra: set[str] | None = None) -> set[str]:
    from ..datahub import policy_facts as pf

    ids: set[str] = set(pf.known_ids()) | set(extra or ())
    try:
        from . import study

        for m in study.bibliography().get("historical_mirrors", []):
            if isinstance(m, dict):
                if m.get("id"):
                    ids.add(str(m["id"]))
                if m.get("source"):
                    ids.add(str(m["source"]))
    except Exception:  # noqa: BLE001
        pass
    for r in (results or {}).values():
        if not isinstance(r, dict) or not r.get("ok"):
            continue
        for d in r.get("documents") or []:
            for k in ("url", "title", "doc_number", "date"):
                if isinstance(d, dict) and d.get(k):
                    ids.add(str(d[k]))
        if r.get("url"):
            ids.add(str(r["url"]))
        if r.get("title"):
            ids.add(str(r["title"]))
    return ids


def evidence_check(text: str, tool_log: list[dict], results: dict,
                   extra_doc_ids: set[str] | None = None) -> dict:
    """Resolve `[工具结果: id]` / `[文件原文: id]` tags against this run's records.

    Returns {"bad_tool": [...], "bad_doc": [...], "answer": text}. Bad tags are rewritten
    to `[待核验: ...]` in place so the claim stays visible but is no longer presented as sourced.
    """
    valid_tool = _valid_tool_ids(tool_log, results)
    valid_doc = _valid_doc_ids(results, extra_doc_ids)
    bad_tool, bad_doc = [], []

    def split_ids(s: str) -> list[str]:
        return [t for t in re.split(r"[、,，;；\s]+", s.strip()) if t]

    def fix_tool(m: re.Match) -> str:
        toks = split_ids(m.group(1))
        missing = [t for t in toks if t not in valid_tool]
        if not toks or missing:
            bad_tool.append(m.group(0))
            return f"[待核验: 工具结果 {m.group(1).strip()} 不在本轮记录]"
        return m.group(0)

    def fix_doc(m: re.Match) -> str:
        toks = split_ids(m.group(1))
        ok = [t for t in toks if t in valid_doc or any(len(t) >= 2 and t in d for d in valid_doc)]
        if not toks or len(ok) != len(toks):
            bad_doc.append(m.group(0))
            return f"[待核验: 文件原文 {m.group(1).strip()} 未在本轮检索到]"
        return m.group(0)

    out = _TAG_TOOL.sub(fix_tool, text or "")
    out = _TAG_DOC.sub(fix_doc, out)
    bad_bib: list[str] = []
    keys = _bib_keys()

    def fix_bib(m: re.Match) -> str:
        key = re.sub(r"\[待核验.*$", "", m.group(1)).strip()
        if keys and key not in keys:
            bad_bib.append(m.group(0))
            return f"[待核验: 文献 key {key} 不在文献库]"
        return m.group(0)

    out = _TAG_BIB.sub(fix_bib, out)
    return {"bad_tool": bad_tool, "bad_doc": bad_doc, "bad_bib": bad_bib, "answer": out}


def grade_of(text: str) -> str | None:
    m = _GRADE_RE.search(text or "")
    return m.group(1) if m else None


def ensure_grade(text: str, mode: str, missing: list[int] | None = None) -> tuple[str, bool]:
    """Expert mode must end with a `结论等级: X` line. If missing, append a C-level default."""
    if mode != "expert" or grade_of(text):
        return text, bool(grade_of(text))
    if missing:
        from .paper_style import SECTION_NAMES

        why = "回答缺少" + "、".join(SECTION_NAMES[i] for i in missing) + "，未完成论文体骨架"
    else:
        why = "回答未给出结论等级"
    tail = f"\n\n结论等级: C（描述）—— {why}，按描述性结论处理；未给出 ready_to_estimate=true 的设计。"
    return text.rstrip() + tail, False


def fallback_answer(tb: Toolbox, question: str, reason: str) -> str:
    L = ["部分数字没有可靠依据，已省略相关判断。根据工具的计算结果，目前可以确认以下信息。"]
    for e in tb.log:
        r = tb.results.get(e["id"], {})
        if not r.get("ok"):
            continue
        if e["tool"] in ("event_study",):
            L.append(f"**事件研究：{r['outcome']}**（{r['events_used']} 个事件）")
            L.append(
                "| 期限 | β | 95% 置信区间 | p 值 | n |\n|---|---:|---|---:|---:|"
                + "".join(
                    f"\n| +{h['h']} | {h.get('beta')} | {h.get('ci95')} | {h.get('p_value')} | {h['n']} |"
                    for h in r["horizons"]
                )
            )
        elif e["tool"] == "local_projection":
            L.append(
                f"**局部投影：{r['shock']} → {r['outcome']}**，单位 {r['response_unit']}，显著期限 {r['significant_horizons']}"
            )
            if r.get("figure"):
                L.append(f"![局部投影](figure:{r['figure']})")
        elif e["tool"] == "fomc_decisions":
            for d in r["decisions"][-5:]:
                L.append(
                    f"- 美联储 {d['meeting_et']}：上限 {d['prev_upper']}% → {d['upper']}%（{d['change_bp']} bp，{d['direction']}）"
                )
        elif e["tool"] == "get_series":
            L.append(
                f"- {r['name']}：{r['first_date']} {r.get('first')} → {r['last_date']} {r.get('last')} {r['unit']}（{r['source']}）"
            )
        elif e["tool"] == "regress":
            L.append(
                f"对{r['y']}的回归使用了 {r['n']} 个观测，拟合优度为 {r['r2']}。这项估计本身不能说明因果关系。"
            )
        elif e["tool"] == "correlate" and r.get("pairs"):
            pair = r["pairs"][0]
            L.append(f"{pair['a']}与{pair['b']}的样本相关系数为 {pair['r']}，不能单凭这个数判断预测能力。")
        elif e["tool"] == "market_overview":
            idx0 = (r.get("indices") or [{}])[0]
            L.append(f"**今日股市全景**：{idx0.get('name', '指数')}最新收盘 {idx0.get('close')}（单日 {idx0.get('ret_1d_pct')}%，20日年化波动率 {idx0.get('vol_20d_ann_pct')}%）。")
            if r.get("figure"):
                L.append(f"![股市全景](figure:{r['figure']})")
        elif e["tool"] == "stock_alpha_diagnosis":
            st, cp = r.get("stock") or {}, r.get("capm") or {}
            L.append(f"**{st.get('name')} ({st.get('instrument')}) 回归诊断**：区间涨跌 {st.get('window_return_pct')}%，相对大盘 Beta={cp.get('beta')}，年化 Alpha={cp.get('alpha_ann_pct')}%。")
            if r.get("figure"):
                L.append(f"![个股诊断](figure:{r['figure']})")
        elif e["tool"] == "sector_alpha_diagnosis":
            sc, cp = r.get("sector") or {}, r.get("capm") or {}
            L.append(f"**{sc.get('name')} 行业对比大盘**：单日 {sc.get('ret_1d_pct')}%（单日超额 {sc.get('excess_1d_vs_bench_pct')}%），区间超额 {sc.get('excess_window_pct')}%，Beta={cp.get('beta')}，年化 Alpha={cp.get('alpha_ann_pct')}%。")
            if r.get("figure"):
                L.append(f"![行业诊断](figure:{r['figure']})")
        elif e["tool"] == "smart_forecast_analyze":
            sr, tc, fc = r.get("series") or {}, r.get("trend_cycle") or {}, r.get("forecast") or {}
            L.append(f"**{sr.get('label')}**：最新 {sr.get('last_value')} {sr.get('unit')}（{sr.get('last_date')}），{tc.get('trend_direction')}，样本外最优模型为 {fc.get('best_model')}。")
            if r.get("figure"):
                L.append(f"![多模型预测](figure:{r['figure']})")
        elif e["tool"] == "run_local_python":
            txt = str(r.get("stdout") or "").strip()
            if r.get("result") is not None:
                txt = (txt + "\n" + json.dumps(r["result"], ensure_ascii=False, default=str)).strip()
            if txt:
                L.append(f"```text\n{txt[:2500]}\n```")
        elif e["tool"] == "run_python" and r.get("metrics"):
            L.append(f"计算指标：`{json.dumps(r['metrics'], ensure_ascii=False, default=str)[:1200]}`")
    if len(L) == 1:
        return "这次没有足够的可核对数据支持定量结论。已省略未核实的数字。"
    L = L[:5]
    return "\n\n".join(L)


class ResearchAgent:
    def __init__(
        self,
        cfg: ModelConfig,
        project_root: Path,
        *,
        offline: bool,
        mode: str = "daily",
        today: dt.date | None = None,
        emit=None,
        max_steps: int = MAX_STEPS,
        data_dir: Path | str | None = None,
        runs_root: Path | str | None = None,
        answer_tokens: int | None = None,
        enable_caliber_guard: bool = True,
    ):
        self.cfg = cfg
        self.root = Path(project_root)
        self.mode = mode if mode in MODE_RULES else "daily"
        # expert answers follow an 8-section skeleton; 2400 tokens truncates them mid-section 4
        self.answer_tokens = int(answer_tokens) if answer_tokens else (6000 if self.mode == "expert" else 2400)
        self.today = today or dt.date.today()
        self.run_id = "agent_" + dt.datetime.now().strftime("%Y%m%d_%H%M%S") + "_" + uuid.uuid4().hex[:6]
        base_runs = Path(runs_root) if runs_root is not None else (self.root / "hub_runs")
        self.run_dir = base_runs / self.run_id
        self.tb = Toolbox(self.root, self.run_dir, offline=offline, today=self.today, data_dir=data_dir,
                          enable_caliber_guard=enable_caliber_guard)
        self.enable_caliber_guard = enable_caliber_guard
        self.emit = emit or (lambda *a: None)
        self.max_steps = max_steps
        self.transcript: list[dict] = []
        self.llm_state: dict = {}
        self.usage: dict[str, int] = {
            "prompt_tokens": 0,
            "completion_tokens": 0,
            "prompt_cache_hit_tokens": 0,
            "prompt_cache_miss_tokens": 0,
            "llm_calls": 0,
        }

    async def _call_llm(self, msgs: list[dict], tools: list[dict], *, max_tokens: int | None = None) -> dict:
        mt = self.answer_tokens if max_tokens is None else int(max_tokens)
        reply = await call_model(self.cfg, msgs, tools, state=self.llm_state, max_tokens=mt)
        u = reply.get("usage") or {}
        if isinstance(u, dict):
            self.usage["prompt_tokens"] += int(u.get("prompt_tokens") or u.get("input_tokens") or 0)
            self.usage["completion_tokens"] += int(u.get("completion_tokens") or u.get("output_tokens") or 0)
            self.usage["prompt_cache_hit_tokens"] += int(u.get("prompt_cache_hit_tokens") or 0)
            self.usage["prompt_cache_miss_tokens"] += int(u.get("prompt_cache_miss_tokens") or 0)
        self.usage["llm_calls"] += 1
        return reply

    def _system(self) -> str:
        base = SYSTEM.format(today=self.today.isoformat(), mode_rule=MODE_RULES[self.mode])
        if self.tb.offline:
            base += (
                "\n当前为离线模式：仅实时联网行情不可用；本地工具（`inspect_local_data`、`run_local_python`、"
                "`run_python`、`policy_facts`、`policy_loans`、`propose_design`、`search_series`、"
                "`get_series` 本地快照如中证500 `index:sh000905`、`construct_variables`、`event_study`、`event_window`）"
                "均完全可用，仍必须优先调用它们完成数据核验与计算，遇到需要联网的品种再如实说明。"
            )
        if self.tb.data_dir is not None:
            base += (
                "\n本地实证数据目录已挂载：涉及本地数据表或面板/分组/回归实证时，先调用 `inspect_local_data` 查看可用文件与字段说明，"
                "再调用 `run_local_python`（支持 pandas/numpy/statsmodels/scipy/pyarrow）执行计算并基于真实运行结果作答。"
            )
        if self.enable_caliber_guard:
            base += "\n" + study.CALIBER_GUIDE
            if self.tb.data_dir is not None:
                base += (
                    "\n本地实证优先于联网取数。最多用一到两次 inspect_local_data 查目录和字段。"
                    "接着用一份完整的 run_local_python 脚本直接完成筛选、计算、校验、保存与打印，不逐步试读。"
                    "大表传 columns 和 filters，滚动回归用向量化滚动矩或协方差，避免逐股逐月双重循环。"
                    "变量不能跨脚本，文件可在 WORK_DIR 复用。按题意在脚本中生成指定文件并打印关键结果、字段和样本量。"
                    "输出前独立复核时间键、分组含义、数量级与分母。按题干逐项列出指标，保留必要的 JSON 和表格。"
                    "若指定文件缺失，清晰区分可复核的本地运算和无法判断的原样本结论。"
                )
        return base

    async def run(self, question: str, history: list[dict] | None = None, memory: str = "") -> dict:
        self.docs = study.prepare(question, self.run_dir, mode=self.mode)
        self.emit("plan", "done", "已选取相关研究指引，记录在 skills.json")
        guidance = "\n\n".join(self.docs.values())
        from ..symbols import find_ashare_mentions

        ashare_hits = find_ashare_mentions(question, max_hits=4)
        ticker_hint = ""
        if ashare_hits:
            pairs_txt = "、".join(f"{nm} → `stock:{inst}`" for inst, nm in ashare_hits)
            ticker_hint = (
                f"\n【A股标的自动识别】问题中提及：{pairs_txt}。"
                + ("当前已开启联网取数，可直接将 `stock:代码` 传给 `get_series` 获取真实日线数据，再用 `run_python` 或计量工具完成模型拟合与样本外评估。"
                   if not self.tb.offline else "")
            )
        msgs: list[dict] = [
            {
                "role": "system",
                "content": self._system()
                + ticker_hint
                + "\n参考以下工作指引，按任务选择适用步骤，仅使用实际注册的工具。\n"
                + guidance,
            }
        ]
        stale_no_data_re = re.compile(r"没有匹配到数据接口|已获取的个股日度数据为零|未获取任何日度|未获取个股日度数据|已按离线要求跳过数据接口|当前处于.*离线模式")
        if memory and not (not self.tb.offline and stale_no_data_re.search(memory)):
            msgs.append(
                {
                    "role": "system",
                    "content": "此前对话中你已完成的研究（供理解指代与追问，是否沿用由你判断；"
                    "与本轮无关就忽略）：\n" + memory[:3000],
                }
            )
        for h in (history or [])[-8:]:
            if h.get("role") in ("user", "assistant") and h.get("content"):
                h_txt = str(h["content"])
                if not self.tb.offline and h.get("role") == "assistant" and stale_no_data_re.search(h_txt):
                    msgs.append({
                        "role": "assistant",
                        "content": "（上一轮因离线模式或未匹配代码未能取数；本轮已开启联网取数，我将先调用取数与计算工具获取真实数据再回答。）",
                    })
                    continue
                msgs.append({"role": h["role"], "content": h_txt[:1500]})
        msgs.append({"role": "user", "content": question})
        tools = self.tb.specs()
        final = None
        review_only = bool(
            re.search(r"指出|找出|排查|纠错|审阅|审查|诊断|debug", question, re.I)
            and re.search(r"代码|错误|漏洞|偏差|违背|bug", question, re.I)
            and not re.search(r"实际运行|重新计算|重新回测|实测|输出.{0,24}csv|跑数", question, re.I)
        )
        if review_only and self.enable_caliber_guard:
            msgs[0]["content"] += (
                "\n当前问题要求审阅方法或代码。优先静态分析，逐项说明错误、后果与修正。"
                "如需验证，仅用题内数据或微型合成样例。不要将代码中的回测字样当成执行全市场回测的请求。"
            )
        local_task = bool(
            self.enable_caliber_guard and self.tb.data_dir and not review_only
            and re.search(r"计算|统计|收益|超额|溢价|组合|回归|估计|检验|分组|分箱|排序|样本|筛选|均值|中位数|描述性|特征|实证|分析|回测|波动|相关|输出.{0,24}csv|CAPM|OLS|Fama|VaR|分布|推导|portfolio|estimate|return|regress", question, re.I)
            and not re.search(r"不(?:用|要|必|需)计算|仅查看|只看字段|只列出|仅列出|只需解释", question)
        )
        if local_task and re.search(r"下(?:一)?月|次月|持有期|[tT]\s*[+＋]\s*1|上(?:一)?月|滞后|上期", question):
            msgs[0]["content"] += (
                "\n月度匹配可用内置 align_months(left, right, by='Stkcd', month='Trdmnt', offset=1)。"
                "左右表用同名股票和月份列。左表为形成月 t，右表仅保留键和所需指标。"
                "offset=1 匹配 t+1 月，offset=-1 匹配 t-1 月，右表必须每股每月唯一。"
                "返回左表、目标月 match_month 和右表指标（重名后缀 _matched），断月留空。"
                "即使自行实现合并，也必须在脚本中验证持有月与形成月确实相差指定月数。"
            )
        for step in range(self.max_steps):
            self.emit("think", "running", f"第 {step + 1} 步 · 模型规划")
            active_tools = tools
            if local_task:
                inspected = sum(e["tool"] == "inspect_local_data" and e["ok"] for e in self.tb.log)
                excluded = {"inspect_local_data"} if inspected >= 2 else set()
                if (self.tb.offline and not self.tb.series
                        and not re.search(r"Monty|run_python|curves|策略|回测|复跑|模拟", question, re.I)):
                    excluded.add("run_python")
                active_tools = [t for t in tools if t["name"] not in excluded]
            if self.enable_caliber_guard and len(self.tb.log) >= 2:
                prev, last = self.tb.log[-2:]
                if (prev["tool"] == last["tool"] and last["tool"] in {"run_python", "run_local_python"}
                        and prev["ok"] and last["ok"]
                        and last["arguments"].get("code") == prev["arguments"].get("code")
                        and last["arguments"].get("series") == prev["arguments"].get("series")):
                    msgs.append({"role": "user", "content": "已成功执行相同计算两次。根据结果作答，若需纠错则修改脚本，勿再次原样运行。"})
                    if review_only:
                        active_tools = []
            try:
                reply = await self._call_llm(msgs, active_tools, max_tokens=self.answer_tokens)
            except Exception as exc:
                if not self.tb.log:
                    raise
                return self.finish(question,f"模型在执行途中中断（{type(exc).__name__}）。已保存已完成步骤，未生成最终研究结论。","unverified")
            calls = reply.get("tool_calls") or []
            self.transcript.append(
                {"step": step + 1, "content": (reply.get("content") or "")[:2000], "tool_calls": calls}
            )
            if not calls:
                draft_txt = reply.get("content") or ""
                if (not any(e["tool"] in ("run_python", "run_local_python") and e["ok"] for e in self.tb.log)
                    and not review_only and re.search(r"交易策略|回测|择时策略|量化策略",question)
                    and not re.search(r"什么是|原理|如何理解|不用回测|不要回测|仅解释",question)
                    and not getattr(self,"asked_to_execute",False) and step+1 < self.max_steps):
                    self.asked_to_execute=True
                    msgs.append({"role":"assistant","content":draft_txt})
                    msgs.append({"role":"user","content":"你尚未运行需要的计算。请根据问题自行设计并调用 run_local_python 或 run_python 实测。缺数据则说明具体缺口，不能声称已完成。"})
                    continue
                needs_empirical_fetch = (
                    not self.tb.log
                    and not self.tb.offline
                    and not os.environ.get("ECON_AGENT_NO_NETWORK")
                    and not getattr(self, "asked_to_fetch_data", False)
                    and step + 1 < self.max_steps
                    and not re.search(r"什么是|名词解释|定义是|原理是|怎么推导|公式推导|不用取数|不要取数", question)
                    and (
                        bool(ashare_hits)
                        or bool(re.search(r"(?<!\d)[036]\d{5}(?!\d)", question))
                        or bool(re.search(r"预测|波动率|GARCH|EWMA|HAR|回归|DID|双重差分|事件研究|脉冲响应|VAR|格兰杰|流动性|收益率|股价|行情|走势|Alpha|Beta|超额收益|样本外", question, re.I))
                        or bool(stale_no_data_re.search(draft_txt))
                    )
                )
                if needs_empirical_fetch:
                    self.asked_to_fetch_data = True
                    self.emit("verify", "warning", "模型首轮未调用取数工具，已要求先获取真实数据并完成计算")
                    msgs.append({"role": "assistant", "content": draft_txt})
                    msgs.append({
                        "role": "user",
                        "content": "当前已开启联网取数，但你尚未调用任何数据或计算工具（切勿输出无数据的空头计划）。"
                                   "请立即调用 `get_series` / `search_series` 获取真实数据序列，并用 `run_python` 或计量工具完成模型估计（例如 GARCH(1,1)、EWMA、HAR-r² 样本外评估与预测）及图表生成后，再基于真实数值撰写回答。",
                    })
                    continue
                final = draft_txt.strip()
                break
            msgs.append({"role": "assistant", "content": reply.get("content", ""), "tool_calls": calls})
            for c in calls[:6]:
                tag = f"tool_{len(self.tb.log) + 1}"
                self.emit(
                    tag, "running", f"{c['name']} {json.dumps(c['arguments'], ensure_ascii=False)[:140]}"
                )
                out = await asyncio.to_thread(self.tb.run, c["name"], c["arguments"])
                self.emit(
                    tag,
                    "done" if out["ok"] else "warning",
                    f"{c['name']} → " + ("完成" if out["ok"] else out.get("error", "")[:140]),
                )
                if c["name"]=="run_python" and out["ok"]:
                    out["review_required"]="请根据结果核对原问题、时间顺序和替代解释，若检查不充分，先修改计算再回答。"
                if c["name"]=="read_skill" and out["ok"]:
                    self.docs[out["name"]]=out["instructions"]
                local = c["name"] in {"inspect_local_data", "run_local_python"}
                visible = out
                if local_task and local:
                    if c["name"] == "inspect_local_data":
                        review = "请按数据含义映射可用表，下一步直接运行完整计算脚本。"
                    elif out.get("timing_warnings"):
                        review = "时间键校验发现异常，请核实形成期和持有期并修正重算。无法排除前视偏差时，不得据此报告预测结果。"
                    elif out["ok"]:
                        review = "对照题干核对核心统计量、样本、单位和交付格式。若已齐全，直接给出结论及证据。若未齐全，一次算完缺项。"
                    else:
                        review = "依据错误修正脚本，复用已有文件或在一份脚本内重建所需变量，勿重复相同调用。"
                    visible = {"review_required": review, **out}
                content = _compact(visible, limit=11000 if local else MAX_RESULT_CHARS)
                msgs.append({"role": "tool", "tool_call_id": c["id"], "name": c["name"], "content": content})
            for c in calls[6:]:
                msgs.append(
                    {
                        "role": "tool",
                        "tool_call_id": c["id"],
                        "name": c["name"],
                        "content": json.dumps({"ok": False, "error": "单步最多 6 个工具调用，请分步进行"}),
                    }
                )
            if local_task and step + 1 < self.max_steps:
                last = self.tb.results.get(self.tb.log[-1]["id"], {}) if self.tb.log else {}
                cue = ("请检查以下时间对齐问题，确认无误后再作答。\n" + "\n".join(last["timing_warnings"])
                       if last.get("timing_warnings") else _local_followup(self.tb.log, self.max_steps - step - 1))
                if cue:
                    msgs.append({"role": "user", "content": cue})
        if final is None:
            msgs.append(
                {
                    "role": "user",
                    "content": "已达到工具调用上限。请基于已有工具结果直接给出最终回答，不要再调用工具。",
                }
            )
            reply = await self._call_llm(msgs, [], max_tokens=self.answer_tokens)
            final = (reply.get("content") or "").strip()
        final, reply = await self._continue_if_truncated(msgs, final, reply)
        if self.mode == "expert":
            final, reply = await self._fill_missing_sections(msgs, final, reply)
            final, reply = await self._ensure_figures(msgs, final, reply, question=question)
        computed = any(e["ok"] and e["tool"] in {"run_python","run_local_python","regress","event_study","local_projection","var_irf","correlate","describe","window_change","market_overview","sector_alpha_diagnosis","stock_alpha_diagnosis","smart_forecast_analyze","construct_variables","estimate_structural"} for e in self.tb.log)
        attempted=[e for e in self.tb.log if e["tool"] in ("run_python", "run_local_python")]
        if attempted and not attempted[-1]["ok"]:
            return self.finish(question,"最后一次计算没有通过，不能据此作出结论。\n\n"+str(attempted[-1]["error"])[:350]+"\n\n已保留各次代码和错误说明。","unverified")
        if not review_only and re.search(r"回测|交易策略|量化策略|择时策略",question) and not re.search("什么是|原理|如何理解|不用回测|不要回测|仅解释",question) and not any(e["ok"] for e in attempted):
            gaps=[e["error"] for e in self.tb.log if not e["ok"] and e["tool"]=="get_series"]
            detail=("取数未完成。"+str(gaps[-1])[:180]) if gaps else ("没有可验证的交易记录。" if not computed else "已完成的统计分析不能替代回测。")
            return self.finish(question,"本次没有执行策略计算，不能判断交易效果。"+detail,"unverified")
        status = "complete"
        known = self.tb.numbers()
        bad = unverified_numbers(final, known, question)
        if bad:
            self.emit("verify", "warning", f"回答中有 {len(bad)} 个数字未出现在工具结果中，要求模型修正")
            msgs.append({"role": "assistant", "content": final})
            msgs.append(
                {
                    "role": "user",
                    "content": "以下数字没有出现在任何工具结果中："
                    + "、".join(bad[:15])
                    + "。请改写回答，删除这些数字或改用工具原值。保持已核实的统计量、表格行、文件名和题干要求的输出结构。只输出修改后的完整回答。",
                }
            )
            try:
                reply = await self._call_llm(msgs, [], max_tokens=self.answer_tokens)
                final2 = (reply.get("content") or "").strip()
                final2, _ = await self._continue_if_truncated(msgs, final2, reply)
            except Exception:
                final2 = ""
            bad2 = unverified_numbers(final2, known, question)
            if bad2 or not final2:
                status = "unverified"
                if self.mode == "expert":
                    annotated = final2 or final
                    for num in bad2 or bad:
                        annotated = re.sub(
                            rf"(?<![\d.]){re.escape(num)}(?![\d.])(?!\s*\[待核验)",
                            f"{num}[待核验]",
                            annotated,
                        )
                    final = annotated or fallback_answer(self.tb, question, "核对失败")
                else:
                    keep = _verified_fragments(final2 or final, known, question)
                    final = (
                        (keep + "\n\n部分数字未通过核对，已省略相关内容。")
                        if keep
                        else fallback_answer(self.tb, question, "核对失败")
                    )
            else:
                final = final2
        ev = evidence_check(final, self.tb.log, self.tb.results)
        n_bad = len(ev["bad_tool"]) + len(ev["bad_doc"]) + len(ev.get("bad_bib") or [])
        if n_bad:
            self.emit("verify", "warning", f"{n_bad} 个来源/文献标签无法解析，已降级为 [待核验]")
            final = ev["answer"]
        miss = missing_sections(final) if self.mode == "expert" else []
        if self.mode == "expert" and miss:
            self.emit("verify", "warning", f"专家模式仍缺少第 {miss} 节")
        final, had_grade = ensure_grade(final, self.mode, missing=miss)
        if self.mode == "expert" and not had_grade:
            self.emit("verify", "warning", "回答未给出结论等级，已按 C（描述）补默认等级")
        if self.mode == "expert" and final:
            from .paper_style import paperize

            final = paperize(final, run_id=self.run_id)
        if not final:
            status = "unverified"
            final = fallback_answer(self.tb, question, "模型没有返回内容")
        return self.finish(question, final, status)

    async def _continue_if_truncated(self, msgs, text, reply, max_rounds: int = 2):
        """If the model hit the output-token limit, ask it to continue and append the rest."""
        rounds = 0
        while reply is not None and reply.get("finish_reason") == "length" and text and rounds < max_rounds:
            rounds += 1
            self.emit("verify", "warning", f"回答被输出长度上限截断（第 {rounds} 次续写）")
            msgs.append({"role": "assistant", "content": text})
            cont_prompt = (
                "你的回答因输出长度上限被截断。请从断点紧接着继续输出剩余内容：不要重复已写部分，不要重新开始，"
                "按 8 段骨架写完剩余章节，最后一行给 `结论等级: A|B|C|D（等级名）—— 理由`。"
                if self.mode == "expert"
                else "你的回答因输出长度上限被截断。请从断点紧接着继续输出剩余内容：不要重复已写部分，不要重新开始。"
            )
            msgs.append({
                "role": "user",
                "content": cont_prompt,
            })
            try:
                reply = await self._call_llm(msgs, [], max_tokens=self.answer_tokens)
            except Exception:
                break
            more = (reply.get("content") or "").strip()
            if not more:
                break
            text = text.rstrip() + "\n" + more
        return text, reply

    @staticmethod
    def _merge_repaired_sections(text: str, extra: str, miss: list[int]) -> str:
        """Merge LLM section-repair output without duplicating sections already present in `text`."""
        from .paper_style import _heading_slot

        orig_present = set(range(8)) - set(miss)
        extra_present = set(range(8)) - set(missing_sections(extra))

        # If the model ignored "only output missing sections" and rewrote the full paper, replace instead of doubling
        if orig_present and orig_present.issubset(extra_present) and len(extra_present) >= len(orig_present):
            first_line = text.lstrip().splitlines()[0] if text.strip() else ""
            extra_first = extra.lstrip().splitlines()[0] if extra.strip() else ""
            if first_line.startswith("# ") and not extra_first.startswith("# "):
                return first_line + "\n\n" + extra.strip()
            return extra.strip()

        # Otherwise filter `extra` top-level blocks, keeping only sections that were actually missing
        blocks: list[tuple[int | None, list[str]]] = []
        cur_slot: int | None = None
        cur_lines: list[str] = []
        for ln in extra.splitlines():
            sl = _heading_slot(ln)
            if sl is not None or re.match(r"^\s*#{1,2}(?!#)\s+\S", ln):
                if cur_lines:
                    blocks.append((cur_slot, cur_lines))
                cur_slot = sl
                cur_lines = [ln]
            else:
                cur_lines.append(ln)
        if cur_lines:
            blocks.append((cur_slot, cur_lines))

        kept_chunks = [
            "\n".join(lines).strip()
            for sl, lines in blocks
            if (sl is None or sl in miss) and "\n".join(lines).strip()
        ]
        if not kept_chunks:
            return text
        # Strip an intermediate trailing grade line from `text` if `kept_chunks` brings a new ending grade
        merged_tail = "\n\n".join(kept_chunks)
        base = text.rstrip()
        if _GRADE_RE.search(merged_tail):
            base = re.sub(r"\n*\s*结论等级[:：][^\n]*\s*$", "", base).rstrip()
        return base + "\n\n" + merged_tail

    async def _fill_missing_sections(self, msgs, text, reply):
        """One repair round when the 8-section skeleton is incomplete (and it was not a token cut)."""
        miss = missing_sections(text)
        if not miss or not text:
            return text, reply
        self.emit("verify", "warning", f"专家模式缺少第 {miss} 节，要求模型补全")
        from .paper_style import SECTION_NAMES

        miss_names = "、".join(SECTION_NAMES[i] for i in miss)
        msgs.append({"role": "assistant", "content": text})
        msgs.append({
            "role": "user",
            "content": f"回答缺少以下部分：{miss_names}（论文体共 8 部分：摘要、一、引言、二、制度背景与假说、三、研究设计、四、实证结果、五、稳健性、六、进一步分析、七、结论）。"
                       "请只输出这些缺失部分，按原顺序、用中文序号标题（如 `## 三、研究设计`；摘要用 `## 摘要`）开头，并写全该部分要求："
                       "三须含表 2 变量定义表（符号｜变量名称｜度量方法｜数据来源）；四须原样报告识别设计评估的 ready_to_estimate、缺失变量与 warnings，"
                       "并报告事件窗口检验的 t_nw、p_block、effective_n（没有结果就给 If–Then 决策树）；五给 Referee 2 最致命的 2–3 个质疑与证伪检验；"
                       "七写局限、反共识提醒；最后一行给结论等级。正文不得出现英文字段名、句柄或工具名。",
        })
        try:
            reply = await self._call_llm(msgs, [], max_tokens=self.answer_tokens)
        except Exception:
            return text, reply
        extra = (reply.get("content") or "").strip()
        if extra:
            text = self._merge_repaired_sections(text, extra, miss)
            text, reply = await self._continue_if_truncated(msgs, text, reply)
        return text, reply

    async def _ensure_figures(self, msgs, text, reply, question: str = ""):
        """Expert answers must carry at least one regression figure.

        If the answer references no figure and the toolbox produced none, force a short tool
        pass on the daily series already in hand (event_study + event_window), then ask for
        a caption paragraph and splice it in. If the model still produces nothing, append
        the figures with their captions so the reader sees them.
        """
        if not text or re.search(r"!\[[^\]]*\]\(figure:f\d+\)", text) or self.tb.figures:
            return text, reply
        daily = [h for h, s in self.tb.series.items() if s.frequency == "daily"]
        if not daily and re.search(r"流动|再贷款|回购|增持|冲击|事件|政策|股市|指数|收益|波动", question + "\n" + text[:600]):
            # Model skipped all tools (e.g. intimidated by offline mode): bootstrap local policy_facts + snapshot
            if re.search(r"再贷款|回购|增持", question + "\n" + text[:600]) and not any(
                e.get("tool") == "policy_facts" for e in self.tb.log
            ):
                await asyncio.to_thread(self.tb.run, "policy_facts", {"topic": "repo_refinancing"})
            boot = await asyncio.to_thread(
                self.tb.run, "get_series",
                {"id": "index:sh000905", "start": "2024-06-01", "end": self.today.isoformat()},
            )
            if boot.get("ok"):
                daily = [h for h, s in self.tb.series.items() if s.frequency == "daily"]
        if not daily:
            return text, reply
        self.emit("verify", "warning", "专家模式没有图：要求模型用已有日度序列生成事件研究与事件窗口图")
        msgs.append({"role": "assistant", "content": text})
        msgs.append({
            "role": "user",
            "content": f"第四节（二）目前没有图。本轮已有日度序列句柄：{daily[-4:]}。请立即调用 `event_study`（event_dates 用政策或获贷公告日，horizons 含负值如 [-20,-10,1,5,10,20]）"
                       "与 `event_window`（带 benchmark 与 alt_windows=[10,20,40]）生成 图 1/2/3；单只股票或指数的最小诊断也可以，不得以“面板未就绪”为由跳过。"
                       "先调用工具，不要输出长文。",
        })
        tools = self.tb.specs()
        for _ in range(4):
            try:
                r = await self._call_llm(msgs, tools, max_tokens=self.answer_tokens)
            except Exception:
                break
            calls = r.get("tool_calls") or []
            if not calls:
                break
            msgs.append({"role": "assistant", "content": r.get("content", ""), "tool_calls": calls})
            for c in calls[:6]:
                tag = f"tool_{len(self.tb.log) + 1}"
                self.emit(tag, "running", f"{c['name']} {json.dumps(c['arguments'], ensure_ascii=False)[:140]}")
                out = await asyncio.to_thread(self.tb.run, c["name"], c["arguments"])
                self.emit(tag, "done" if out["ok"] else "warning",
                          f"{c['name']} → " + ("完成" if out["ok"] else out.get("error", "")[:140]))
                msgs.append({"role": "tool", "tool_call_id": c["id"], "name": c["name"], "content": _compact(out)})
        if not self.tb.figures:
            await self._auto_fallback_figures(daily, text)
        if not self.tb.figures:
            return text, reply
        figs = self.tb.figures
        msgs.append({
            "role": "user",
            "content": f"已生成图：{figs}。请只输出一段 2–4 句的「图注与读法」，用 ![图 n 说明](figure:fN) 引用这些图，写明样本、窗口与 t_nw/p_block，"
                       "不要重复全文；若结果不显著如实写。",
        })
        para = ""
        try:
            r2 = await self._call_llm(msgs, [], max_tokens=900)
            para = (r2.get("content") or "").strip()
        except Exception:
            para = ""
        if para and "figure:" in para:
            text = self._insert_paragraph(text, para)
        else:
            # tool-generated figures: number-free captions so the number check is not triggered
            fallback_block = "\n".join(
                f"![图 {i}（工具生成，样本与窗口见附录 B）](figure:{f})" for i, f in enumerate(figs[:4], 1))
            text = self._insert_paragraph(text, fallback_block)
        return text, reply

    def _extract_event_dates(self, target_handle: str, text: str) -> list[str]:
        """Collect real YYYY-MM-DD event dates from tool results or text within the series span."""
        s = self.tb.series.get(target_handle)
        if s is None or s.frame.empty:
            return []
        dates = s.frame["date"].astype(str)
        dmin, dmax = str(dates.iloc[0]), str(dates.iloc[-1])
        candidates: list[str] = []

        def add(val):
            if isinstance(val, str) and re.fullmatch(r"\d{4}-\d{2}-\d{2}", val.strip()):
                d = val.strip()
                if dmin < d < dmax and d not in candidates:
                    candidates.append(d)

        # 1. Prioritize policy_facts timeline (first announcement / launch first)
        for res in self.tb.results.values():
            if not isinstance(res, dict) or not res.get("ok"):
                continue
            tl = res.get("timeline")
            if isinstance(tl, list):
                for item in tl:
                    if isinstance(item, dict) and (item.get("is_first_announcement") or item.get("is_launch")):
                        add(item.get("date"))
                for item in tl:
                    if isinstance(item, dict):
                        add(item.get("date"))
            for key in ("decisions", "events", "changes", "sample_rows"):
                rows = res.get(key)
                if isinstance(rows, list):
                    for item in rows[:12]:
                        if isinstance(item, dict):
                            add(item.get("date") or item.get("announce_date"))

        # 2. Fallback to explicit YYYY-MM-DD dates already cited in the answer
        if not candidates and text:
            for d in re.findall(r"\b\d{4}-\d{2}-\d{2}\b", text):
                add(d)
        return candidates[:6]

    async def _auto_fallback_figures(self, daily: list[str], text: str) -> None:
        """Deterministic fallback when the model skips plotting despite having daily series."""
        # Prefer a derived liquidity/volatility series if available, else the latest daily series.
        derived_kw = ("amihud", "非流动", "价差", "spread", "换手", "turnover", "波动", "vol")
        target = next(
            (h for h in reversed(daily) if any(k in self.tb.series[h].name.lower() for k in derived_kw)),
            daily[-1],
        )
        benchmark = next(
            (h for h in daily if h != target and not any(k in self.tb.series[h].name.lower() for k in derived_kw)),
            None,
        )
        ev_dates = self._extract_event_dates(target, text)
        self.emit("verify", "warning", "模型未调用绘图工具，使用已有日度序列自动补跑图表")

        async def _call(tool_name: str, args: dict) -> dict:
            tag = f"tool_{len(self.tb.log) + 1}"
            self.emit(tag, "running", f"{tool_name} {json.dumps(args, ensure_ascii=False)[:140]}")
            out = await asyncio.to_thread(self.tb.run, tool_name, args)
            self.emit(tag, "done" if out["ok"] else "warning",
                      f"{tool_name} → " + ("完成" if out["ok"] else out.get("error", "")[:140]))
            return out

        if ev_dates:
            await _call("event_study", {
                "outcome": target,
                "event_dates": ev_dates,
                "horizons": [-10, -5, 1, 5, 10],
            })
            ew_args: dict = {
                "series": target,
                "event_dates": ev_dates,
                "pre": 20,
                "post": 20,
                "alt_windows": [10, 20, 40],
            }
            if benchmark:
                ew_args["benchmark"] = benchmark
            out = await _call("event_window", ew_args)
            if not out.get("ok") and benchmark:
                ew_args.pop("benchmark", None)
                out = await _call("event_window", ew_args)
            if not out.get("ok"):
                await _call("event_window", {
                    "series": target,
                    "event_dates": ev_dates,
                    "pre": 5,
                    "post": 5,
                    "alt_windows": [3, 5, 10],
                })

        if not self.tb.figures:
            plot_args: dict = {"series": [target]}
            if ev_dates:
                plot_args["mark_dates"] = ev_dates
            await _call("plot", plot_args)

    @staticmethod
    def _insert_paragraph(text: str, para: str) -> str:
        """Put the figure paragraph at the end of 四、实证结果 (before 五、) or append."""
        m = re.search(r"^\s*#{0,3}\s*五、", text, flags=re.M)
        if m:
            return text[:m.start()].rstrip() + "\n\n" + para.strip() + "\n\n" + text[m.start():]
        return text.rstrip() + "\n\n" + para.strip()

    def finish(self, question, final, status):
        if self.mode == "daily":
            # A generic heading is redundant before the requested opening conclusion.
            final = re.sub(r"\A\s*#{1,6}\s*结论[：:]?[ \t]*\n+\s*(?=\S)", "", final)
        final = self._resolve_figures(final)
        self.emit(
            "verify",
            "done" if status == "complete" else "warning",
            "已完成结果检查" if status == "complete" else "部分证据不足，已说明限制",
        )
        record = {
            "run_id": self.run_id,
            "question": question,
            "mode": self.mode,
            "enable_caliber_guard": self.enable_caliber_guard,
            "model": self.cfg.model if self.transcript else "local",
            "status": status,
            "skills": list(self.docs),
            "steps": self.transcript,
            "tool_log": self.tb.log,
            "answer": final,
            "network_calls": self.tb.network_calls,
            "json_mode": bool(self.llm_state.get("json_mode")),
            "usage": dict(self.usage),
        }
        (self.run_dir / "agent_run.json").write_text(
            json.dumps(record, ensure_ascii=False, indent=2, default=str), encoding="utf-8"
        )
        studies={key:r for key,r in self.tb.results.items() if r.get("analysis")}
        if studies:
            study.save(self.run_dir/"results.json",studies)
        (self.run_dir/"answer.md").write_text(final,encoding="utf8")
        note = "详见 agent_run.json。"
        if any(s["analysis"].startswith("analysis_") for s in studies.values()):
            note += "进入各 analysis_* 目录执行 python replay.py 复核计算。"
        if any(s["analysis"].startswith("local_py_") for s in studies.values()):
            note += "本地脚本与计算记录见 local_py_*，导出文件见 workspace。"
        return {
            "answer": final + f"\n\n复算材料：`hub_runs/{self.run_id}/`{note}",
            "clean_answer": final,
            "status": status,
            "run_id": self.run_id,
            "usage": dict(self.usage),
            "memory": self.memory(question, final),
        }

    def _resolve_figures(self, text: str) -> str:
        def rep(m):
            fid = m.group(2)
            if fid in self.tb.figures:
                return f"![{m.group(1)}](/api/hub/{self.run_id}/figure/{fid})"
            return ""

        text = re.sub(r"!\[([^\]]*)\]\(figure:(f\d+)\)", rep, text)
        missing = [f for f in self.tb.figures if f"/figure/{f})" not in text]
        for f in missing[:3]:
            cap = self.tb.figure_meta.get(f, f"图 {f}")
            text += f"\n\n![{cap}](/api/hub/{self.run_id}/figure/{f})"
        return text

    def memory(self, question: str, answer: str) -> str:
        used = [
            f"{e['tool']}({json.dumps(e['arguments'], ensure_ascii=False)[:120]})"
            for e in self.tb.log
            if e["ok"]
        ]
        series = [f"{h}={s.name}" for h, s in self.tb.series.items()]
        head = answer.split("\n\n")[0][:500]
        return f"问题：{question}\n用到的序列：{'；'.join(series) or '无'}\n工具：{'；'.join(used[:10]) or '无'}\n结论摘要：{head}"
