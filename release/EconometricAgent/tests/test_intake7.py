import json
import pytest

from econ_agent.agent import agent_chat as _agent_chat
from test_auto_ima import client
from econ_agent.agent import llm_client


@pytest.mark.parametrize(
    "q,domain,action",
    [
        ("返回国债收益率和12月美联储加息对中国国债影响", "bond", "bond"),
        ("国际油价上涨对国内化工品有什么影响", "commodity", None),
        ("中国房价与货币供应量有什么关系", "macro", None),
        ("请帮我复现这篇论文", "paper", "paper"),
        ("各城市分批实施政策对创新的影响", "policy", "panel"),
        ("甲公司的负债水平如何", "finance", None),
        ("上传Excel分析变量关系", "file", None),
        ("美联储昨天加息了吗", "macro", None),
        ("什么是平行趋势？", "concept", None),
        ("什么是分期 DID", "concept", None),
        ("一般面板数据相关性", "file", None),
    ],
)
def test_no_equity_gate(tmp_path, q, domain, action):
    result = client(tmp_path).post("/api/chat", json={"message": q}).json()
    assert (
        result["planning"]["domain"] == domain
        and result["planning"]["action"] == action
    )
    assert "股票代码" not in result["reply"] and not result["case_id"]
    assert not (tmp_path / "cases").exists()


def test_modes(tmp_path):
    c = client(tmp_path)
    for mode in ("daily", "deep", "expert"):
        result = c.post(
            "/api/chat", json={"message": "美联储加息对中国国债影响", "mode": mode}
        ).json()
        assert ("分析思路" in result["reply"]) == (mode != "daily")
        assert ("识别与复核" in result["reply"]) == (mode == "expert")
    assert (
        c.post("/api/chat/stream", json={"message": "问题", "mode": "did"}).status_code
        == 400
    )


def test_proposal_and_permissions(tmp_path, monkeypatch):
    calls = []

    async def propose(config, messages, **kwargs):
        calls.append(messages)
        return json.dumps(
            dict(
                domain="commodity",
                question="传导",
                data="现货价格",
                method="分析滞后变化",
                assumptions="检查共同趋势",
                missing="品种",
            )
        )

    monkeypatch.setattr(llm_client, "chat_complete", propose)
    data = dict(
        message="铜对线缆成本的传导",
        mode="expert",
        model_config=dict(
            protocol="openai", model="mock", base_url="https://mock.local/v1"
        ),
    )
    c = client(tmp_path)
    result = c.post("/api/chat", json=data).json()
    # v0.8: the guide template is no longer appended; the planning stage still records the model proposal.
    assert result["planning"]["domain"] == "commodity" and "沪铜" in result["reply"] and "请补充" not in result["reply"]
    c.post("/api/chat", json={**data, "message": "不要联网，什么是平行趋势"})
    assert len(calls) == 1


def test_invalid_proposal(tmp_path, monkeypatch):
    async def bad(*args, **kwargs):
        return "not valid"

    monkeypatch.setattr(llm_client, "chat_complete", bad)
    result = (
        client(tmp_path)
        .post(
            "/api/chat",
            json=dict(
                message="中国国债", model_config=dict(protocol="openai", model="mock")
            ),
        )
        .json()
    )
    assert result["planning"]["domain"] == "bond" and any(
        "模型规划不可用" in stage["detail"] for stage in result["stages"]
    )


@pytest.fixture(autouse=True)
def agent_disabled(monkeypatch):
    """These tests cover the v0.7.2 rule planner, which v0.8 keeps as the path for the builtin engine.
    With a configured model v0.8 routes to the research agent instead (see test_research_agent.py)."""
    monkeypatch.setattr(_agent_chat, "use_agent", lambda *a, **k: False)
