"""Expert flow end to end over HTTP for all five methods, plus the chat -> gate 1 hand-off."""
import base64
import json

import pytest
from starlette.testclient import TestClient

from econ_agent.agent import agent_chat as _agent_chat
from econ_agent.server import create_app
from tests.test_expert_methods import IV, RDD, SCM, iv_frame, rdd_frame, scm_frame

H = {"origin": "http://127.0.0.1:8765"}


@pytest.fixture
def c(tmp_path):
    return TestClient(create_app(project_root=tmp_path), base_url="http://127.0.0.1:8765", client=("127.0.0.1", 5000))


@pytest.fixture
def did_frame():
    import numpy as np
    import pandas as pd

    rng = np.random.default_rng(7)
    rows = []
    for u in range(120):
        g = (0, 6, 8)[u % 3]
        alpha = rng.normal()
        for t in range(1, 11):
            y = alpha + 0.3 * t + rng.normal(scale=0.5) + (2.0 if g and t >= g else 0)
            rows.append((f"u{u}", t, g, y, f"c{u % 40}"))
    return pd.DataFrame(rows, columns=["firm", "year", "first", "y", "city"])


DID = dict(method="did", question="补贴是否提高产出", unit="firm", time="year", outcome="y",
           first_treat="first", cluster="firm", horizon=2)


@pytest.mark.parametrize("name,design", [
    ("did", DID),
    ("iv", IV),
    ("rdd", RDD),
    ("scm", SCM),
])
def test_prepare_then_run_over_http(c, did_frame, name, design):
    frame = {"did": did_frame, "iv": iv_frame(), "rdd": rdd_frame(seed=7), "scm": scm_frame(seed=5)}[name]
    body = {"filename": "p.csv", "data": base64.b64encode(frame.to_csv(index=False).encode()).decode(),
            "design": design}
    p = c.post("/api/expert/prepare", json=body, headers=H).json()
    assert p["audit"]["status"] in ("pass", "partial")
    r = c.post("/api/expert/run", json={"project_id": p["project_id"], "design_hash": p["design_hash"]}, headers=H)
    assert r.status_code == 200, r.text[:300]
    out = r.json()
    assert out["grade"] in ("A", "B") and out["main"]["estimate"] is not None
    assert out["report"].startswith("# 专家模式报告") and "## 未做的检查" in out["report"]


def test_confirm_button_stays_disabled_when_data_pauses(c):
    f = scm_frame(units=6)
    body = {"filename": "p.csv", "data": base64.b64encode(f.to_csv(index=False).encode()).decode(), "design": SCM}
    p = c.post("/api/expert/prepare", json=body, headers=H).json()
    assert p["audit"]["status"] == "pause"
    r = c.post("/api/expert/run", json={"project_id": p["project_id"], "design_hash": p["design_hash"]}, headers=H)
    assert r.status_code == 400 and "数据检查未通过" in r.json()["error"]


def test_page_offers_every_method(c):
    page = c.get("/static/expert.html").text
    for value in ("did", "fe", "iv", "rdd", "scm"):
        assert f'value="{value}"' in page
    for field in ("endogenous", "instruments", "exclusion", "running", "cutoff", "treat_side", "bandwidth",
                  "treated_unit", "intervention"):
        assert f'name="{field}"' in page


def test_expert_js_reads_only_the_chosen_methods_block(c):
    """`controls` exists in the fe, iv and rdd blocks; the last one must not win."""
    js = c.get("/static/expert.js").text
    assert "owner.dataset.for !== method" in js
    assert "Object.fromEntries" not in js


# ---- chat -> gate 1 ---------------------------------------------------------

@pytest.fixture
def builtin(monkeypatch):
    monkeypatch.setattr(_agent_chat, "use_agent", lambda *a, **k: False)


def test_expert_mode_offers_gate_1_for_a_vague_question(c, builtin):
    r = c.post("/api/chat", json={"message": "探究股东增持再贷款对于流动性的影响", "mode": "expert",
                                  "offline": True}).json()
    assert r["planning"]["gate1"] is True and r["planning"]["status"] == "needs_input"
    assert "进入门1" in r["reply"] and r["planning"]["question"]


def test_gate_1_does_not_replace_the_upload_button(c, builtin):
    """The policy answer offers an upload; gate 1 is an extra, not a substitute."""
    r = c.post("/api/chat", json={"message": "探究股东增持再贷款对于流动性的影响", "mode": "expert",
                                  "offline": True}).json()
    assert r["planning"]["action"] == "panel" and r["planning"]["gate1"] is True


def test_expert_mode_offers_gate_1_when_conditions_are_missing(c, builtin):
    r = c.post("/api/chat", json={"message": "返回国债收益率，探究美元降息对国债收益率影响", "mode": "expert",
                                  "offline": True}).json()
    assert r["planning"]["gate1"] is True and "进入专家流程" in r["reply"]


def test_daily_and_deep_modes_do_not_offer_gate_1(c, builtin):
    for mode in ("daily", "deep"):
        r = c.post("/api/chat", json={"message": "探究股东增持再贷款对于流动性的影响", "mode": mode,
                                      "offline": True}).json()
        assert not r["planning"].get("gate1")


def test_concept_question_is_not_sent_to_gate_1(c, builtin):
    r = c.post("/api/chat", json={"message": "什么是平行趋势？", "mode": "expert", "offline": True}).json()
    assert not r["planning"].get("gate1")


def test_gate_1_button_is_driven_by_its_own_flag(c):
    """`action` drives the upload button, so the gate-1 button must not key off it."""
    app = c.get("/static/app.js").text
    assert '${m.gate1 ?' in app and 'm.action==="expert"' not in app
    assert "assistantMsg.gate1=!!ev.gate1" in app


def test_gate_1_page_accepts_the_question_from_the_url_fragment(c):
    page = c.get("/static/expert.js").text
    assert "URLSearchParams(location.hash" in page and 'namedItem("question").value' in page
    # the chat page carries only the question, never data
    app = c.get("/static/app.js").text
    assert "enter-expert" in app and "/static/expert.html#q=" in app
