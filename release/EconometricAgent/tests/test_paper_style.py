"""Paper-style rendering for expert answers: citations, provenance, symbols, headings."""
from econ_agent.agent import paper_style as ps
from econ_agent.agent.research_agent import MODE_RULES, missing_sections


def test_bib_rendered_as_author_year():
    t = "见 [bib:Hillert-Maug-Obernberger-2016] 与 [bib:Corwin-Schultz-2012]，以及 [bib:Amihud-2002]。"
    out = ps.render_bib(t)
    assert "Hillert 等（2016）" in out
    assert "Corwin 和 Schultz（2012）" in out
    assert "Amihud（2002）" in out
    assert "[bib:" not in out
    # unknown key is left untouched (evidence_check downgrades it elsewhere)
    assert "[bib:Not-A-Key-1999]" in ps.render_bib("x [bib:Not-A-Key-1999]")


def test_bib_does_not_duplicate_author_written_before_tag():
    t = "依据 Hillert-Maug-Obernberger 等 [bib:Hillert-Maug-Obernberger-2016] 与 [bib:Seyhun-1986]。"
    out = ps.render_bib(t)
    assert "Hillert-Maug-Obernberger 等（2016）" in out
    assert "Hillert 等（2016）" not in out
    assert "Seyhun（1986）" in out


def test_bib_strips_raw_refs_and_skips_duplicate_year_in_references():
    t = (
        "机制成立。refs=Hillert-Maug-Obernberger-2016, Miller-McConnell-1995 "
        "[bib:Hillert-Maug-Obernberger-2016]\n"
        "平行趋势敏感性（Rambachan–Roth-2023；Seyhun-1986）。\n"
        "- Amihud (2002), Journal of Financial Markets `[bib:Amihud-2002]`\n"
        "- Miller, McConnell (1995), *Journal of Financial and Quantitative Analysis* `[bib:Miller-McConnell-1995]`\n"
    )
    out = ps.render_bib(t)
    assert "refs=" not in out
    assert "``" not in out
    assert "Hillert 等（2016）" in out
    assert "Rambachan 和 Roth（2023）" in out
    assert "Seyhun（1986）" in out
    assert "Amihud (2002), Journal of Financial Markets" in out
    assert "Markets（2002）" not in out
    assert "Miller 和 McConnell（1995）" not in out


def test_insert_paragraph_places_before_section_five():
    from econ_agent.agent.research_agent import ResearchAgent

    text = "## 四、实证结果\n正文\n\n## 五、稳健性检验\n正文"
    out = ResearchAgent._insert_paragraph(text, "![图 1 x](figure:f1)")
    assert out.index("figure:f1") < out.index("五、稳健性检验")
    assert ResearchAgent._insert_paragraph("只有一节", "段落").endswith("段落")


def test_tool_tags_move_to_appendix_b():
    t = "Amihud 估计为 −0.119[工具结果: r14]，日期 2024-10-18[文件原文: pf_rp_2024_10_18]。"
    body, tags = ps.strip_tool_tags(t)
    assert "[工具结果" not in body and tags == ["r14"]
    assert "[文件原文: pf_rp_2024_10_18]" in body
    out = ps.paperize(t, run_id="agent_x")
    assert "附录 B 复算说明" in out and "r14" in out and "hub_runs/agent_x/" in out
    assert "[工具结果" not in out.split("附录 B")[0]


def test_field_names_become_symbols_but_tables_are_kept():
    t = ("正文用 amihud_illiq 与 cs_spread 度量，处理时点为 first_treat（s6）。\n"
         "| 符号 | 变量名称 | 度量方法 | 数据来源 |\n|---|---|---|---|\n| Illiq | Amihud | amihud_illiq | AKShare |\n"
         "```\nconstruct_variables(handle, ['amihud_illiq'])\n```")
    out = ps.replace_field_names(t)
    lines = out.splitlines()
    assert "Illiq" in lines[0] and "Spread^CS" in lines[0] and "amihud_illiq" not in lines[0]
    assert "E_i" in lines[0] and "（s6）" not in lines[0]
    assert "amihud_illiq" in lines[3]          # table row untouched
    assert "amihud_illiq" in lines[5]          # code block untouched


def test_legacy_numeric_headers_renumbered_to_chinese():
    t = "## 0. 研究故事\n正文\n## 1. 研究问题\n正文"
    out = ps.renumber_sections(t)
    assert "## 一、研究故事" in out and "## 二、研究问题" in out and "## 0." not in out
    # already-Chinese text is left alone
    t2 = "## 一、引言\n正文\n## 二、制度背景\n正文"
    assert ps.renumber_sections(t2) == t2


def test_chinese_missing_sections():
    partial = "## 摘要\n摘要正文\n## 一、引言\n正文\n## 二、制度背景、文献综述与研究假说\n正文\n## 三、研究设计\n正文\n"
    assert missing_sections(partial) == [4, 5, 6, 7]
    full = "## 摘要\nx\n" + "".join(f"## {c}、标题\n正文\n" for c in "一二三四五六七")
    assert missing_sections(full) == []
    # sub-headings (（一）…) are not top-level sections
    assert missing_sections("## 一、引言\n（一）制度背景\n正文") == [0, 2, 3, 4, 5, 6, 7]


def test_expert_prompt_uses_paper_skeleton():
    rule = MODE_RULES["expert"]
    for needle in ("摘要", "关键词", "一、引言", "三、研究设计", "七、结论", "参考文献", "附录 B", "研究故事与背景总览", "[待核验]"):
        assert needle in rule
    assert "0. **研究故事" not in rule
    assert "Illiq" in rule and "Spread^CS" in rule


def test_unnumbered_markdown_headings_recognized_and_no_double_paper():
    from econ_agent.agent.research_agent import ResearchAgent

    unnumbered = (
        "# 高德红外波动率预测研究计划\n\n"
        "## 摘要\n摘要内容\n\n"
        "## 引言\n引言内容\n\n"
        "## 文献与研究缺口\n文献内容\n\n"
        "## 制度背景与理论机制\n机制内容\n\n"
        "## 研究设计\n### （一）样本与数据\n样本\n\n"
        "## 实证结果\n结果\n\n"
        "## 稳健性检验\n稳健性\n\n"
        "## 进一步分析\n拓展\n\n"
        "## 结论与政策启示\n结论\n\n"
        "结论等级: D（暂停）—— 数据未获取"
    )
    assert missing_sections(unnumbered) == []

    # Even if a partial draft triggers repair and the LLM re-emits the entire paper, it replaces rather than duplicates
    partial = "## 摘要\n旧摘要\n\n## 一、引言\n旧引言\n\n结论等级: C（描述）—— 旧"
    miss = missing_sections(partial)
    assert miss == [2, 3, 4, 5, 6, 7]
    full_rewrite = (
        "## 摘要\n新摘要\n\n## 一、引言\n新引言\n\n## 二、制度背景、文献综述与研究假说\n假说\n\n"
        "## 三、研究设计\n设计\n\n## 四、实证结果\n结果\n\n## 五、稳健性检验\n稳健\n\n"
        "## 六、进一步分析\n进一步\n\n## 七、结论与政策启示\n结论\n\n结论等级: B（识别）—— 完成"
    )
    merged = ResearchAgent._merge_repaired_sections("# 研究标题\n\n" + partial, full_rewrite, miss)
    assert merged.startswith("# 研究标题\n\n## 摘要\n新摘要")
    assert merged.count("## 摘要") == 1
    assert merged.count("结论等级:") == 1


def test_full_ashare_chinese_name_resolution_and_online_fetch_guard(tmp_path, monkeypatch):
    import asyncio
    import datetime as dt
    from econ_agent import symbols
    from econ_agent.agent import research_agent
    from econ_agent.agent.llm_client import ModelConfig
    from econ_agent.agent.research_agent import ResearchAgent
    from econ_agent.agent.tools import search_catalog
    from econ_agent.datahub import collect

    # 1. Pure Chinese A-share stock name ("高德红外", not in hardcoded 30-stock list) resolves everywhere
    resolved = symbols.resolve_from_text("请预测高德红外 2026-12-18 的下一交易日的波动率")
    assert resolved["stock"] is not None
    assert resolved["stock"]["instrument"] == "002414.SZ"
    assert resolved["stock"]["name"] == "高德红外"

    cat_hits = search_catalog("高德红外")
    assert any(m["id"] == "stock:002414.SZ" for m in cat_hits["matches"])

    start, end, jobs, _ = collect.plan("请预测高德红外 2026-12-18 的下一交易日的波动率", today=dt.date(2026, 12, 26))
    assert ("price", "002414") in jobs
    assert start < "2026-01-01" and end == "2026-12-26"

    # Ambiguous sector word "机器人" alone does NOT hijack sector queries as stock 300024
    assert symbols.resolve_from_text("机器人行业近期走势如何")["stock"] is None

    # 2. Online ResearchAgent scrubs poisoned offline history and enforces tool call if model skips Step 1
    monkeypatch.delenv("ECON_AGENT_NO_NETWORK", raising=False)
    calls_seen = []

    async def fake_call(cfg, msgs, tools, *, state, **kw):
        calls_seen.append(list(msgs))
        if len(calls_seen) == 1:
            # Verify poisoned assistant history was scrubbed and stock:002414.SZ hint was injected
            assert "stock:002414.SZ" in msgs[0]["content"]
            assert not any("当前已获取的个股日度数据为零" in m.get("content", "") for m in msgs if m["role"] == "assistant")
            # Simulate model lazily skipping tool calls on step 1
            return {"content": "当前已获取的个股日度数据为零。", "tool_calls": []}
        if len(calls_seen) == 2:
            # Forced retry now calls search_series
            return {"content": "", "tool_calls": [{"id": "c1", "name": "search_series", "arguments": {"query": "高德红外"}}]}
        return {"content": "已检索到高德红外数据序列。", "tool_calls": []}

    monkeypatch.setattr(research_agent, "call_model", fake_call)
    cfg = ModelConfig(protocol="openai", model="mock", base_url="https://mock.local/v1", name="Mock")
    poisoned_history = [
        {"role": "user", "content": "高德红外波动率预测"},
        {"role": "assistant", "content": "由于没有匹配到数据接口，当前已获取的个股日度数据为零。"},
    ]
    agent = ResearchAgent(cfg, tmp_path, offline=False, mode="daily", today=dt.date(2026, 12, 26))
    out = asyncio.run(agent.run("请预测高德红外 2026-12-18 下一交易日波动率", history=poisoned_history))
    assert any(e["tool"] == "search_series" and e["ok"] for e in agent.tb.log)
    assert "已检索到高德红外" in out["answer"]
