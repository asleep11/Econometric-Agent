"""Planted-error cases: each gate has to catch the problem it exists for."""
import asyncio
import base64

import numpy as np
import pandas as pd
import pytest
from starlette.testclient import TestClient

from econ_agent import panel
from econ_agent.expert import core, review
from econ_agent.server import create_app


def did_frame(n=120, periods=10, trend=0.0, effect=2.0, seed=7):
    rng = np.random.default_rng(seed)
    rows = []
    for u in range(n):
        g = (0, 6, 8)[u % 3]
        alpha = rng.normal()
        for t in range(1, periods + 1):
            y = alpha + 0.3 * t + rng.normal(scale=0.5)
            if g:
                y += trend * t + (effect if t >= g else 0)
            rows.append((f"u{u}", t, g, y, f"c{u % 40}"))
    return pd.DataFrame(rows, columns=["firm", "year", "first", "y", "city"])


DID = dict(method="did", question="补贴是否提高产出", unit="firm", time="year", outcome="y",
           first_treat="first", cluster="firm", horizon=2)


def run(tmp_path, frame, design):
    prep = core.prepare(tmp_path, frame, design)
    return prep, core.execute(tmp_path, prep["project_id"], prep["design_hash"])


def test_clean_staggered_did_recovers_effect_and_gets_grade_a(tmp_path):
    prep, res = run(tmp_path, did_frame(), DID)
    assert prep["audit"]["status"] == "pass"
    assert res["grade"] == "A", res["reasons"]
    assert res["main"]["estimate"] == pytest.approx(2.0, abs=0.35)
    assert (tmp_path / "hub_runs" / prep["project_id"] / "report.md").is_file()


def test_violated_parallel_trends_is_downgraded(tmp_path):
    _, res = run(tmp_path, did_frame(trend=0.5, effect=0.0), DID)
    assert res["grade"] == "B" and any("前趋势" in r for r in res["reasons"])


def test_duplicate_keys_pause_before_estimation(tmp_path):
    f = did_frame()
    prep = core.prepare(tmp_path, pd.concat([f, f.iloc[:3]]), DID)
    assert prep["audit"]["status"] == "pause"
    with pytest.raises(core.GateError, match="数据"):
        core.execute(tmp_path, prep["project_id"], prep["design_hash"])


def test_changing_treatment_date_within_unit_pauses(tmp_path):
    f = did_frame()
    f.loc[1, "first"] = 9
    assert core.prepare(tmp_path, f, DID)["audit"]["status"] == "pause"


def test_estimation_needs_the_confirmed_design_hash(tmp_path):
    prep = core.prepare(tmp_path, did_frame(), DID)
    with pytest.raises(core.GateError, match="确认"):
        core.execute(tmp_path, prep["project_id"], "0" * 64)


def test_redesign_after_seeing_results_is_marked_exploratory(tmp_path):
    f = did_frame()
    _, first = run(tmp_path, f, DID)
    _, second = run(tmp_path, f, dict(DID, horizon=1))
    assert not first["post_hoc"] and second["post_hoc"] and second["grade"] != "A"


def test_too_few_clusters_is_downgraded(tmp_path):
    f = did_frame()
    f["province"] = f["city"].map(lambda c: "p" + str(int(c[1:]) % 6))
    _, res = run(tmp_path, f, dict(DID, cluster="province"))
    assert res["grade"] == "B" and any("聚类" in r for r in res["reasons"])


def test_fixed_effects_flags_bad_control_and_never_claims_causality(tmp_path):
    rng = np.random.default_rng(3)
    f = did_frame(effect=1.0)
    f["d"] = ((f["first"] > 0) & (f.year >= f["first"])).astype(int)
    f["mediator"] = 3 * f.d + rng.normal(size=len(f))
    _, res = run(tmp_path, f, dict(method="fe", question="q", unit="firm", time="year", outcome="y",
                                   regressors=["d"], controls=["mediator"], cluster="firm"))
    assert res["grade"] == "B" and any("坏控制" in r for r in res["reasons"])


def test_cluster_argument_does_not_change_existing_did_defaults():
    f = did_frame()[["firm", "year", "first", "y"]]
    f.columns = panel.FIELDS
    raw = f.to_csv(index=False).encode()
    base = panel.estimate(raw, "did_never", 1)
    same = panel.estimate(raw, "did_never", 1, clusters={u: u for u in f.unit})
    assert [r["se"] for r in base["path"]] == pytest.approx([r["se"] for r in same["path"]])
    assert [r["event_time"] for r in base["path"]] == [-2, 0, 1]


def test_reviewers_see_only_aggregates_and_can_only_downgrade(tmp_path):
    prep, res = run(tmp_path, did_frame(), DID)
    seen = []

    async def fake(system, user):
        seen.append(system + user)
        return '{"findings":[{"severity":"blocking","issue":"处理分配可能内生","evidence":"design"}]}'

    out = asyncio.run(review.external(tmp_path, prep["project_id"], fake))
    assert len(seen) == 3 and not any("u17" in s for s in seen)
    assert out["grade"] == "B" and out["findings"][0]["status"] == "待核实"


def test_web_flow_confirm_then_run(tmp_path):
    c = TestClient(create_app(project_root=tmp_path), base_url="http://127.0.0.1:8765", client=("127.0.0.1", 5000))
    h = {"origin": "http://127.0.0.1:8765"}
    data = base64.b64encode(did_frame().to_csv(index=False).encode()).decode()
    body = {"filename": "p.csv", "data": data, "design": DID}
    p = c.post("/api/expert/prepare", json=body, headers=h).json()
    r = c.post("/api/expert/run", json={"project_id": p["project_id"], "design_hash": p["design_hash"]}, headers=h)
    assert r.status_code == 200 and r.json()["grade"] == "A"
    assert c.post("/api/expert/prepare", json=body, headers={"origin": "https://evil.example"}).status_code == 403
    assert c.get("/static/expert.html").status_code == 200
