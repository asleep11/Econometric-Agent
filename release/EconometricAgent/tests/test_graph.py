"""Graph acceptance tests using frozen, synthetic data and no remote calls."""

import json
import threading
from starlette.testclient import TestClient
from test_acceptance_audit import _make_full_project
from econ_agent.server import create_app
from econ_agent import review, fetch, news

REQUEST = {
    "message": "中际旭创2026-12-18跌了多少？",
    "offline": True,
    "active_case_id": "300308_2026-12-18",
}


def test_parallel_barrier_persistence_and_no_secrets(tmp_path, monkeypatch):
    root, _ = _make_full_project(tmp_path)
    barrier = threading.Barrier(3, timeout=12)
    for name in ["audit_data", "verify_compute", "review_methods"]:
        original = getattr(review, name)

        def checked(case, fn=original):
            barrier.wait()
            return fn(case)

        monkeypatch.setattr(review, name, checked)
    token = "credential-test-do-not-persist"
    client = TestClient(create_app(root))
    out = client.post(
        "/api/chat",
        json={**REQUEST, "model_config": {"protocol": "builtin", "api_key": token}},
    ).json()
    assert out["status"] == "complete"
    assert {s["run_id"] for s in out["stages"]} == {out["run_id"]}
    assert {"data_auditor", "compute_verifier", "method_reviewer"} <= {
        s["stage"] for s in out["stages"]
    }
    fresh = TestClient(create_app(root))
    trace = fresh.get("/api/runs/" + out["run_id"]).json()
    assert trace["reviewed"] and trace["batch"] and trace["snapshot"]
    assert trace["status"] == "complete"
    assert all(
        token.encode() not in p.read_bytes() for p in (root / ".research").glob("*")
    )
    assert fresh.get("/api/runs/" + "0" * 32).status_code == 404


def test_failed_reviewer_blocks_delivery(tmp_path, monkeypatch):
    root, _ = _make_full_project(tmp_path)

    def down(case):
        raise RuntimeError("internal test")

    monkeypatch.setattr(review, "verify_compute", down)
    out = TestClient(create_app(root)).post("/api/chat", json=REQUEST).json()
    assert out["status"] == "paused"
    assert (
        "复核未完成" in out["case_data"]["auto_review"]["compute_verifier"]["verdict"]
    )
    assert "-1.31%" not in out["reply"]


def test_sse_stop_without_case_or_network(tmp_path):
    client = TestClient(create_app(tmp_path))
    r = client.post(
        "/api/chat/stream", json={"message": "中际旭创2026-02-30跌了多少？"}
    )
    events = [json.loads(x[6:]) for x in r.text.splitlines() if x.startswith("data: ")]
    assert events[-1]["status"] == "stop"
    assert not (tmp_path / "cases").exists()
    assert not any(x["type"] == "artifacts" for x in events)
    assert (
        client.post(
            "/api/chat", json={**REQUEST, "active_case_id": "../other"}
        ).status_code
        == 400
    )


def test_online_branch_calls_fetch_and_preserves_news_failure(tmp_path, monkeypatch):
    root, _ = _make_full_project(tmp_path)
    calls = []

    def fixture(case):
        calls.append(case.root.name)
        return {
            "attempts": [
                {"variable": "stock", "status": "reused", "provider": "openbb"}
            ]
        }

    monkeypatch.setattr(fetch, "run_fetch", fixture)
    monkeypatch.setattr(
        news,
        "fetch_case_events",
        lambda *a, **kw: {"status": "all_failed", "errors": ["timeout"]},
    )
    out = (
        TestClient(create_app(root))
        .post("/api/chat", json={**REQUEST, "offline": False})
        .json()
    )
    assert calls == [REQUEST["active_case_id"]]
    assert "检索失败" in out["reply"] and out["status"] == "complete"
