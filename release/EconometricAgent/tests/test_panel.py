import base64, io, json, subprocess, sys, zipfile
from pathlib import Path
import pytest
from econ_agent import panel
from econ_agent.agent import llm_client, execution
from test_designer import proposal, request
from test_auto_ima import client, headers

DATA = (
    Path(__file__).resolve().parents[1] / "econ_agent/web/static/demo_panel.csv"
).read_bytes()


def body(method="did_never", raw=DATA):
    return {
        "offline": True,
        "message": "估计分期DID",
        "ima": {
            "once": True,
            "panel": {
                "method": method,
                "horizon": 2,
                "data": base64.b64encode(raw).decode(),
            },
        },
    }


@pytest.mark.parametrize("method", panel.METHODS)
def test_path_and_replay(tmp_path, method):
    r = client(tmp_path).post("/api/chat", json=body(method), headers=headers).json()
    assert r["status"] == "complete" and not (tmp_path / "cases").exists()
    result = r["literature"]["panel"]
    assert [v["estimate"] for v in result["path"]] == pytest.approx([0, 2, 2.5, 3])
    with zipfile.ZipFile(io.BytesIO(base64.b64decode(result["archive"]))) as z:
        assert not z.testzip()
        assert z.read("panel.csv") == DATA
        z.extractall(tmp_path / "check")
    assert b"REPRODUCED" in subprocess.check_output(
        [sys.executable, "-I", "reproduce.py"], cwd=tmp_path / "check"
    )
    assert not any(
        b"U4_20" in f.read_bytes() for f in (tmp_path / ".research").glob("*")
    )


def test_control_and_se():
    a = panel.estimate(DATA, "did_never", 2)
    b = panel.estimate(DATA, "did_notyet", 2)
    assert [c["controls"] for c in b["cells"] if c["cohort"] == 4] == [60, 60, 60, 30]
    # 30 never-treated units reused for both treatment cohorts, variance of integer sequence 0..29
    assert a["path"][1]["se"] == pytest.approx(
        0.007 * ((30 * 31 / 12) * (1 / 30 + 1 / 60)) ** 0.5
    )
    assert a["path"][1]["se"] != b["path"][1]["se"]


@pytest.mark.parametrize(
    "raw",
    [
        DATA + DATA.splitlines(True)[1],
        DATA.replace(b"U4_00,4,4", b"U4_00,4,5"),
        DATA.replace(DATA.splitlines(True)[2], b""),
        DATA.replace(b"U4_00,3,4,", b"U4_00,3,4,NaN"),
        b"unit,t,outcome\n",
    ],
)
def test_block_bad_panel(tmp_path, raw):
    out = client(tmp_path).post("/api/chat", headers=headers, json=body(raw=raw)).json()
    assert out["status"] == "paused" and "panel" not in out["literature"]


@pytest.mark.parametrize(
    "vote,approved,expected",
    [
        ("accept", "did_never", "complete"),
        ("accept", "did_notyet", "paused"),
        ("block", "did_never", "paused"),
    ],
)
def test_review_to_execution(tmp_path, monkeypatch, vote, approved, expected):
    req = request()
    req["ima"].update(panel=body("reviewed")["ima"]["panel"])
    calls = []

    async def mock(cfg, msgs, **kw):
        data = json.loads(msgs[-1]["content"])
        assert "U4_20" not in str(data) and data["panel_spec"]["units"] == 90
        calls.append(data)
        if "proposal" in data:
            return json.dumps(
                dict(
                    verdict=vote,
                    approved_executor=approved,
                    objection="假设风险",
                    alternative="共同冲击",
                    action="检查趋势",
                )
            )
        plan = proposal()
        plan["candidates"][0].update(
            method=execution.LABELS["did_never"], executor="did_never"
        )
        return json.dumps(plan)

    monkeypatch.setattr(llm_client, "chat_complete", mock)
    out = client(tmp_path).post("/api/chat", headers=headers, json=req).json()
    assert len(calls) == 2 and out["status"] == expected
    assert ("panel" in out["literature"]) == (expected == "complete")


def test_horizon(tmp_path):
    req = body()
    req["ima"]["panel"]["horizon"] = 4
    assert (
        client(tmp_path).post("/api/chat", headers=headers, json=req).json()["status"]
        == "paused"
    )


def test_no_inheritance_or_fallback(tmp_path):
    req=body()
    folder=tmp_path/"cases"/"other"
    folder.mkdir(parents=True)
    req["active_case_id"]="other"
    result=client(tmp_path).post("/api/chat",json=req,headers=headers).json()
    assert result["case_id"] is None and result["case_data"] is None
    assert not list(folder.iterdir())
    raw=b"".join(row for row in DATA.splitlines(keepends=True) if not row.startswith(b"U0_"))
    no_ctrl=client(tmp_path).post("/api/chat",json=body("did_notyet",raw),headers=headers).json()
    assert no_ctrl["status"]=="paused" and "从未处理" in no_ctrl["reply"]
