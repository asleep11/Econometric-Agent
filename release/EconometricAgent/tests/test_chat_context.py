"""v0.7.2 cases 01, 02, 10, 11, 15, 16 through the real HTTP endpoints, with research.run mocked."""
import json

import pytest

from econ_agent.agent import agent_chat as _agent_chat

from econ_agent.agent import llm_client
from econ_agent.datahub import chat as hub_chat, planner, research
from test_auto_ima import client


@pytest.fixture(autouse=True)
def _iso(monkeypatch):
    monkeypatch.setenv("ECON_AGENT_NO_NETWORK", "1")
    hub_chat.STORE._d.clear()


@pytest.fixture
def calls(monkeypatch):
    rec = {"plans": [], "runs": []}
    real = planner.make_plan

    def spy_plan(*a, **k):
        p = real(*a, **k)
        rec["plans"].append(p)
        return p

    def fake_run(question, root, *, offline=False, plan=None, progress=None, **kw):
        assert plan is not None, "chat must pass its plan to research.run"
        rec["runs"].append(plan)
        progress("fetch", "done", "mock")
        return {"run_id": "hub_mock", "answer": "**结论** mock " + ",".join(plan.required_variables), "ok": True,
                "status": "complete", "results": {}, "plan": plan}
    monkeypatch.setattr(hub_chat, "make_plan", spy_plan)
    monkeypatch.setattr(research, "run", fake_run)
    return rec


def post(c, msg, conv="conv_a", **extra):
    return c.post("/api/chat", json={"message": msg, "offline": False, "conversation_id": conv, **extra}).json()


# 01 + 02: three turns, one plan per turn, executed plan == final plan
def test_three_round_dialogue(tmp_path, calls):
    c = client(tmp_path)
    r1 = post(c, "返回国债收益率，探究美元降息对国债收益率影响")
    assert r1["result"] == "needs_input" and "发行国" in r1["reply"] and "研究年月" in r1["reply"]
    assert not calls["runs"] and len(calls["plans"]) == 1 and "股票代码" not in r1["reply"] and not r1["case_id"]

    r2 = post(c, "2026 12月 10年期 中国")
    assert r2["result"] == "complete" and len(calls["plans"]) == 2 and len(calls["runs"]) == 1
    run = calls["runs"][0]
    assert run is calls["plans"][1]
    assert run.required_variables == ["cgb_10y"] and "lpr_1y" not in run.variables
    assert run.event == {"subject": "fed", "year": 2026, "month": 12, "claimed": "cut"}

    r3 = post(c, "那换成5年期呢？")
    assert r3["result"] == "complete" and len(calls["plans"]) == 3 and len(calls["runs"]) == 2
    assert calls["runs"][1].required_variables == ["cgb_5y"] and calls["runs"][1].event == run.event
    for r in (r1, r2, r3):
        assert "中际旭创" not in r["reply"] and r["case_id"] is None


def test_model_proposal_controls_tools(tmp_path, calls, monkeypatch):
    async def model(config, messages, **kw):
        assert "变量目录" in messages[1]["content"]
        return json.dumps(dict(domain="bond", question="美联储政策对中国十年期国债", data="", method="", assumptions="",
                               missing="", task="event_analysis", target_ids=["cgb_10y"], issuer="CN", tenor_years=10,
                               subject="fed", claimed="cut", year=2026, month=12))
    monkeypatch.setattr(llm_client, "chat_complete", model)
    c = client(tmp_path)
    r = c.post("/api/chat", json={"message": "返回国债收益率，探究美元降息对国债收益率影响", "offline": False,
                                  "conversation_id": "m1",
                                  "model_config": {"protocol": "openai", "model": "mock", "base_url": "https://mock.local/v1"}}).json()
    assert r["result"] == "complete" and len(calls["plans"]) == 1 and calls["runs"][0] is calls["plans"][0]
    assert calls["runs"][0].required_variables == ["cgb_10y"] and calls["runs"][0].event["month"] == 12


def test_model_invents_ids(tmp_path, calls, monkeypatch):
    async def model(config, messages, **kw):
        return json.dumps(dict(domain="macro", question="x", data="", method="", assumptions="", missing="",
                               task="lookup", target_ids=["__import__('os')", "cn_cpi_yoy"]))
    monkeypatch.setattr(llm_client, "chat_complete", model)
    r = client(tmp_path).post("/api/chat", json={"message": "物价怎么样", "offline": False, "conversation_id": "m2",
                                                 "model_config": {"protocol": "openai", "model": "mock"}}).json()
    assert calls["runs"][0].variables == ["cn_cpi_yoy"] and r["result"] == "complete"


def test_model_timeout_falls_back(tmp_path, calls, monkeypatch):
    async def slow(*a, **k):
        raise TimeoutError()
    monkeypatch.setattr(llm_client, "chat_complete", slow)
    r = client(tmp_path).post("/api/chat", json={"message": "2026年12月美联储降息对中国10年期国债的影响", "offline": False,
                                                 "conversation_id": "m3", "model_config": {"protocol": "openai", "model": "mock"}}).json()
    assert any("模型规划不可用" in s["detail"] for s in r["stages"]) and calls["runs"][0].required_variables == ["cgb_10y"]


# 05 / 06
def test_explain_and_scenario_no_fetch(tmp_path, calls):
    c = client(tmp_path)
    r = post(c, "为什么降息了债券价格反而跌了？")
    assert r["result"] == "complete" and "提前定价" in r["reply"] and not calls["runs"]
    r = post(c, "假如美联储降息25个基点，中国国债会怎么走？", conv="conv_s")
    assert "假设情景" in r["reply"] and "25 个基点" in r["reply"] and not calls["runs"]


# 08
def test_house_price_asks_for_scope(tmp_path, calls):
    r = post(client(tmp_path), "中国房价跟M2有关系吗？")
    assert r["result"] == "needs_input" and "北京不能代表全国" in r["reply"] and not calls["runs"]


# 10
@pytest.mark.parametrize("bad", ["2026年13月", "2026-02-30 的国债"])
def test_invalid_dates_recoverable(tmp_path, calls, bad):
    c = client(tmp_path)
    post(c, "2026年12月美联储降息对中国10年期国债的影响")
    r = c.post("/api/chat", json={"message": bad, "offline": False, "conversation_id": "conv_a"})
    assert r.status_code in (200, 400)
    body = r.json()
    assert ("错误" in body.get("reply", "") or "日期" in body.get("error", ""))
    s = c.post("/api/chat/stream", json={"message": "2026年13月中国国债收益率", "conversation_id": "conv_a"})
    assert s.status_code == 200 and '"type": "done"' in s.text
    r = post(c, "换成5年期")
    assert calls["runs"][-1].required_variables == ["cgb_5y"] and calls["runs"][-1].event["month"] == 12


def test_invalid_month_first_turn(tmp_path, calls):
    r = post(client(tmp_path), "2026年13月中国国债收益率")
    assert "有效月份" in r["reply"] and r["result"] == "invalid" and not calls["runs"]


# 11
def test_conversations_isolated(tmp_path, calls):
    c = client(tmp_path)
    post(c, "2026年12月美联储降息对中国10年期国债的影响", conv="A")
    post(c, "中国CPI走势", conv="B")
    post(c, "换成5年期", conv="A")
    assert calls["runs"][-1].required_variables == ["cgb_5y"]
    r = post(c, "换成5年期", conv="B")
    assert not (calls["runs"][-1].required_variables == ["cgb_5y"] and calls["runs"][-1].event)
    post(c, "2026年12月美联储降息对中国10年期国债的影响", conv="C")
    c.post("/api/chat", json={"message": "中国CPI走势", "conversation_id": "C", "reset_context": True, "offline": False})
    assert calls["runs"][-1].event is None


def test_no_conversation_id_no_carry(tmp_path, calls):
    c = client(tmp_path)
    c.post("/api/chat", json={"message": "2026年12月美联储降息对中国10年期国债的影响", "offline": False})
    r = c.post("/api/chat", json={"message": "那换成5年期呢？", "offline": False}).json()
    assert len(calls["runs"]) == 1 and r["result"] in ("needs_input", "complete", "unavailable")


def test_bad_conversation_id_rejected(tmp_path):
    r = client(tmp_path).post("/api/chat", json={"message": "x", "conversation_id": "../../etc"})
    assert r.status_code == 400


def test_client_context_is_revalidated(tmp_path, calls):
    r = client(tmp_path).post("/api/chat", json={
        "message": "换成5年期", "offline": False, "conversation_id": "fresh",
        "context": {"asset": "bond", "issuer": "CN", "tenor": 10, "subject": "fed", "year": 2026, "month": 12,
                    "claimed": "cut", "task": "event_analysis", "indicators": ["evil_tool"], "evil": 1}}).json()
    assert calls["runs"][-1].required_variables == ["cgb_5y"] and "evil_tool" not in calls["runs"][-1].variables
    assert r["result"] == "complete"


# 15: kill switch means zero outbound requests from the hub
def test_offline_makes_no_requests(tmp_path, monkeypatch):
    from econ_agent.datahub import fetchers, http
    hit = []
    monkeypatch.setattr(http, "get", lambda *a, **k: hit.append(a) or (_ for _ in ()).throw(AssertionError("net")))
    for k in list(fetchers.REGISTRY):
        monkeypatch.setitem(fetchers.REGISTRY, k, lambda *a, **kw: hit.append(a) or (_ for _ in ()).throw(AssertionError("net")))
    r = client(tmp_path).post("/api/chat", json={"message": "2026年12月美联储降息对中国10年期国债的影响", "offline": True,
                                                 "conversation_id": "off"}).json()
    assert not hit and "离线" in r["reply"] and r["result"] == "unavailable"


# 16
def test_modes_share_facts(tmp_path, calls):
    c = client(tmp_path)
    replies = {m: c.post("/api/chat", json={"message": "2026年12月美联储降息对中国10年期国债的影响", "offline": False,
                                            "conversation_id": "md_" + m, "mode": m}).json()["reply"] for m in ("daily", "deep", "expert")}
    assert all("mock cgb_10y" in r for r in replies.values())
    # v0.8: the fixed guide template is no longer appended to answers that already have results.
    assert all("请补充研究年份" not in r for r in replies.values())
    assert {tuple(p.required_variables) for p in calls["runs"]} == {("cgb_10y",)}


def test_stock_case_still_works(tmp_path):
    from test_acceptance_audit import _make_full_project
    root, _ = _make_full_project(tmp_path)
    r = client(root).post("/api/chat", json={"message": "中际旭创 2026-12-18 跌了多少？", "offline": True,
                                             "conversation_id": "stock"}).json()
    assert r["case_id"] and "1.31" in r["reply"]


@pytest.fixture(autouse=True)
def agent_disabled(monkeypatch):
    """These tests cover the v0.7.2 rule planner, which v0.8 keeps as the path for the builtin engine.
    With a configured model v0.8 routes to the research agent instead (see test_research_agent.py)."""
    monkeypatch.setattr(_agent_chat, "use_agent", lambda *a, **k: False)
