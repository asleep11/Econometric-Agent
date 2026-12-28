"""Vague wording: the built-in engine must say what it can and cannot measure, not show a template."""
import asyncio
import json

import pytest

from econ_agent.agent import agent_chat as _agent_chat
from econ_agent.agent import vague
from econ_agent.agent.tools import search_catalog
from econ_agent.datahub import concepts
from econ_agent.datahub.planner import make_plan
from test_auto_ima import client

Q = "探究股东增持再贷款对于流动性的影响"


@pytest.fixture(autouse=True)
def agent_disabled(monkeypatch):
    """The built-in engine is the path under test; a configured model routes to the research agent."""
    monkeypatch.setattr(_agent_chat, "use_agent", lambda *a, **k: False)


# ---- concept mapping ---------------------------------------------------------

def test_abstract_word_maps_to_series_with_its_assumption():
    out = search_catalog("流动性")
    ids = [m["id"] for m in out["matches"]]
    assert ids == ["shibor_on", "shibor_3m"]
    assert all(m["matched_via"].startswith("概念映射") for m in out["matches"])
    assert all(m["assumption"] and m["caveat"] for m in out["matches"])
    assert "口径映射" in out["note"]


def test_specific_concept_wins_over_general_one():
    ids = [m["id"] for m in search_catalog("宏观流动性")["matches"]]
    assert ids == ["cn_m2_yoy", "cn_m1_yoy"]          # not Shibor as well
    assert [c["label"] for c in concepts.match("宏观流动性")] == ["宏观流动性"]


def test_direct_hit_is_never_overridden():
    out = search_catalog("Shibor")
    assert [m["id"] for m in out["matches"]] == ["shibor_on", "shibor_3m"]
    assert "matched_via" not in out["matches"][0] and out["note"] == ""


def test_unknown_word_still_reports_no_match():
    out = search_catalog("完全不存在的词xyz")
    assert out["matches"] == [] and "没有匹配项" in out["note"]


def test_category_filter_applies_to_mapped_series():
    assert [m["id"] for m in search_catalog("流动性", "rates")["matches"]] == ["shibor_on", "shibor_3m"]
    assert search_catalog("流动性", "macro")["matches"] == []


def test_policy_tool_without_series_is_reported_as_a_gap():
    out = search_catalog("股东增持再贷款")
    assert out["matches"] == [] and "再贷款" in out["note"]
    assert "免费目录没有" in out["note"] and "ifind_edb" in out["note"]
    assert concepts.policy_terms("股东增持再贷款") == ["再贷款"]
    assert concepts.policy_terms("股票回购增持再贷款") == ["股票回购增持再贷款"]


def test_gap_note_reflects_the_callers_ifind_session(monkeypatch):
    from econ_agent.datahub import ifind

    assert "连接 iFinD 后" in search_catalog("再贷款")["note"]
    with ifind.use(ifind.Session("rt-not-used-offline")):
        assert "已连接 iFinD" in search_catalog("再贷款")["note"]
    assert "连接 iFinD 后" in search_catalog("再贷款")["note"]


def test_gap_is_never_written_as_absent_when_ifind_could_have_it():
    """The free catalogue has no series; iFinD EDB might, so the wording must stay open."""
    text = vague.understand(Q, kind="other", plan=make_plan(Q), mode="expert")
    assert "免费数据目录没有再贷款" in text
    assert "**数据缺口**\n- 目录没有" not in text      # the old unqualified claim
    assert "EDB 指标 ID" in text and "不会编造" in text
    assert "本地引擎只能取免费目录里的序列" in text


def test_every_concept_key_exists_in_the_catalogue():
    from econ_agent.datahub.catalog import BY_KEY
    for c in concepts.CONCEPTS:
        assert c["keys"] and set(c["keys"]) <= set(BY_KEY), c["label"]


# ---- the local vague-question module -----------------------------------------

def test_vague_question_is_understood_not_templated():
    text = vague.understand(Q, kind="other", plan=make_plan(Q), mode="expert")
    assert text is not None
    assert "请补充研究对象、目标和日期范围" not in text
    assert "shibor_on" in text and "shibor_3m" in text          # found the series
    assert "再贷款" in text and "数据缺口" in text               # named the gap
    assert "识别与复核" in text and "分析思路" in text           # expert depth
    assert "时间范围" in text                                     # no year in the question


def test_daily_mode_is_shorter_but_keeps_the_facts():
    daily = vague.understand(Q, kind="other", plan=make_plan(Q), mode="daily")
    expert = vague.understand(Q, kind="other", plan=make_plan(Q), mode="expert")
    assert "识别与复核" not in daily and "分析思路" not in daily
    for key in ("shibor_on", "再贷款", "数据缺口"):
        assert key in daily and key in expert


def test_questions_the_planner_already_handles_are_left_alone():
    for q in ("2026年12月美联储降息对中国10年期国债的影响", "中国房价跟M2有关系吗？",
              "为什么降息了债券价格反而跌了？", "假如美联储降息25个基点，中国国债会怎么走？"):
        assert vague.understand(q, kind="bond", plan=make_plan(q), mode="expert") is None


def test_vague_with_nothing_to_map_falls_back_to_template():
    assert vague.understand("帮我看看这个", kind="other", plan=make_plan("帮我看看这个")) is None


def test_policy_kind_is_understood_when_the_policy_is_already_named():
    q = "政策评估：股东增持再贷款对流动性有什么影响"
    text = vague.understand(q, kind="policy", plan=make_plan(q), mode="expert")
    assert text is not None and "shibor_on" in text and "再贷款" in text
    assert "请说明政策名称" not in text


def test_policy_kind_with_its_own_guidance_is_left_alone():
    """The staggered-adoption guidance and its upload button stay for questions it fits."""
    for q in ("各城市分批实施政策对创新的影响",
              "各城市分批实施的再贷款政策对流动性的影响",   # panel wording wins over the vague module
              "用DID评估再贷款对资金面的影响"):
        assert vague.understand(q, kind="policy", plan=make_plan(q), mode="expert") is None


def test_other_domains_keep_their_own_guidance():
    """regional / documents / finance guidance is specific to the domain; never overwrite it."""
    for q, kind in (("广东省经济增长和工业增加值情况", "regional"), ("广州 人工智能 政策文件", "documents"),
                    ("甲公司的负债水平如何", "finance"), ("国际油价上涨对国内化工品有什么影响", "commodity")):
        assert vague.understand(q, kind=kind, plan=make_plan(q), mode="expert") is None


# ---- through the real endpoint ----------------------------------------------

def test_endpoint_returns_the_understanding_and_offers_upload(tmp_path):
    r = client(tmp_path).post("/api/chat", json={"message": Q, "mode": "expert", "offline": True}).json()
    assert r["planning"]["status"] == "needs_input" and r["planning"]["action"] == "panel"
    assert "请补充研究对象" not in r["reply"]
    assert "shibor_on" in r["reply"] and "再贷款" in r["reply"]
    assert r["result"] == "needs_input" and not r["case_id"]


def test_endpoint_stream_ends_and_carries_the_same_answer(tmp_path):
    s = client(tmp_path).post("/api/chat/stream", json={"message": Q, "mode": "expert", "offline": True})
    assert s.status_code == 200 and '"type": "done"' in s.text
    events = [json.loads(line[6:]) for line in s.text.splitlines() if line.startswith("data: ")]
    text = "".join(e.get("text", "") for e in events if e["type"] == "token")
    assert "shibor_on" in text and "再贷款" in text and "请补充研究对象" not in text


def test_no_network_call_for_a_vague_question(tmp_path, monkeypatch):
    from econ_agent.datahub import fetchers, http
    hit = []
    monkeypatch.setattr(http, "get", lambda *a, **k: hit.append(a) or (_ for _ in ()).throw(AssertionError("net")))
    for k in list(fetchers.REGISTRY):
        monkeypatch.setitem(fetchers.REGISTRY, k, lambda *a, **kw: hit.append(a) or (_ for _ in ()).throw(AssertionError("net")))
    client(tmp_path).post("/api/chat", json={"message": Q, "mode": "expert", "offline": True})
    assert not hit


def test_agent_tool_and_local_module_agree(tmp_path):
    """The research agent's search_series and the local module must offer the same candidates."""
    from econ_agent.agent.tools import Toolbox
    tb = Toolbox(tmp_path, tmp_path / "run", offline=True)
    agent_hits = tb.run("search_series", {"query": "流动性"})["matches"]
    local_hits = search_catalog("流动性")["matches"]
    assert [m["id"] for m in agent_hits] == [m["id"] for m in local_hits]
