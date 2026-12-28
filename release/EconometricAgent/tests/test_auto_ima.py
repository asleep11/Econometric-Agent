import json
import pandas as pd
import numpy as np
from starlette.testclient import TestClient
from test_acceptance_audit import _make_full_project
from econ_agent.server import create_app
from econ_agent.agent import literature, ima, research_design as rd

headers = {"origin": "http://127.0.0.1:8765", "x-ima-read": "1"}
opts = {
    "client": "mock-client",
    "key": "fake-key-not-saved",
    "once": True,
    "sources": ["cn", "en", "bank"],
}
body = {"ima": opts, "message": "中际旭创2026-12-18跌了多少？", "offline": True}


def client(root):
    return TestClient(
        create_app(root), base_url=headers["origin"], client=("127.0.0.1", 4811)
    )


def test_evidence_before_plan_and_no_leak(tmp_path, monkeypatch):
    root, _ = _make_full_project(tmp_path)
    calls = []

    async def lookup(src, q):
        assert ima.credentials.get() == ("mock-client", "fake-key-not-saved")
        calls.append(q)
        if src == "en":
            raise TimeoutError()
        return {
            "source": src,
            "status": "ok",
            "hits": [
                {
                    "title": "市场模型",
                    "snippet": "行业指数 <em>private-hit-01</em> 平行趋势",
                }
            ],
        }

    monkeypatch.setattr(literature, "lookup", lookup)
    result = client(root).post("/api/chat", json=body, headers=headers).json()
    assert result["status"] == "complete"
    stages = [s["stage"] for s in result["stages"]]
    assert (
        stages.index("literature") < stages.index("design") < stages.index("estimate")
    )
    assert "market model" in calls and "市场模型" in calls
    card = result["literature"]["decisions"][0]
    assert card["refs"] == ["1.1"] and "RMSE" in card["assessment"]
    assert "private-hit-01" not in result["reply"]
    for f in (root / ".research").glob("*"):
        assert (
            b"fake-key-not-saved" not in f.read_bytes()
            and b"private-hit-01" not in f.read_bytes()
        )


def test_disabled_and_input_guard(tmp_path, monkeypatch):
    calls = []

    async def lookup(*args):
        calls.append(1)

    monkeypatch.setattr(literature, "lookup", lookup)
    c = client(tmp_path)
    assert c.post("/api/chat", json=body).status_code == 403
    assert (
        c.post(
            "/api/chat", json={**body, "ima": {**opts, "once": False}}, headers=headers
        ).status_code
        == 400
    )
    r = c.post(
        "/api/chat",
        json={**body, "message": "不要联网，中际旭创大盘归因"},
        headers=headers,
    ).json()
    assert not calls and r["literature"] is None


def test_unsupported_policy_stops_before_case(tmp_path, monkeypatch):
    async def lookup(src, q):
        return {
            "source": src,
            "status": "可检索",
            "hits": [{"title": "双重差分", "snippet": "平行趋势"}],
        }

    monkeypatch.setattr(literature, "lookup", lookup)
    r = client(tmp_path).post(
        "/api/chat/stream",
        json={**body, "message": "多期双重差分如何估计分期实施政策？"},
        headers=headers,
    )
    events = [json.loads(s[6:]) for s in r.text.splitlines() if s.startswith("data: ")]
    assert events[-1]["status"] == "stop"
    assert any(e["type"] == "literature" for e in events)
    assert not (tmp_path / "cases").exists()


def test_comparison_pre_event_only():
    rng = np.random.default_rng(145)
    f = pd.DataFrame(
        rng.normal(0, 0.01, size=(125, 3)),
        columns=["stock_return", "market_return", "industry_return"],
    )
    f["sample_role"] = "fit"
    f["end_date"] = pd.date_range("2025-01-01", periods=len(f))
    f["stock_return"] = f.market_return + f.industry_return
    t = f.end_date[101]
    before = rd.compare_industry(f, t)
    assert "优先参考市场加行业" in before
    f.loc[f.end_date >= t, "stock_return"] = 1e6
    assert before == rd.compare_industry(f, t)
    assert "不足" in rd.compare_industry(f.head(60), t)
    assert "共线" in rd.compare_industry(f.assign(industry_return=f.market_return), t)
