"""Planted-error cases for IV, RDD and synthetic control: each gate must catch what it exists for."""
import json

import numpy as np
import pandas as pd
import pytest

from econ_agent.expert import core, methods


def iv_frame(n=900, seed=1, strength=1.0, effect=2.0, clusters=60):
    rng = np.random.default_rng(seed)
    u = rng.normal(size=n)
    z = rng.normal(size=n)
    x = strength * z + 0.6 * u + rng.normal(scale=0.5, size=n)
    y = effect * x + 0.8 * u + rng.normal(scale=0.5, size=n)
    return pd.DataFrame({"firm": [f"f{i % clusters}" for i in range(n)], "year": i_range(n),
                         "y": y, "x": x, "z": z, "w": rng.normal(size=n)})


def i_range(n):
    return [2010 + i % 15 for i in range(n)]


IV = dict(method="iv", question="补贴是否提高产出", unit="firm", time="year", outcome="y", cluster="firm",
          endogenous="x", instruments=["z"], controls=["w"],
          exclusion="z 只通过 x 影响 y：z 由外生规则分配，与结果方程的扰动项无关")


def rdd_frame(n=1200, seed=2, effect=3.0, clusters=60):
    rng = np.random.default_rng(seed)
    x = rng.uniform(-1, 1, n)
    y = 1.0 + 0.5 * x + effect * (x > 0) + rng.normal(scale=0.5, size=n)
    cov = 0.3 * x + rng.normal(scale=0.5, size=n)
    return pd.DataFrame({"firm": [f"f{i % clusters}" for i in range(n)], "year": i_range(n),
                         "y": y, "x": x, "cov": cov})


RDD = dict(method="rdd", question="门槛政策是否提高产出", unit="firm", time="year", outcome="y", cluster="firm",
           running="x", cutoff=0.0, treat_side="above", controls=["cov"])


def scm_frame(units=25, periods=24, t0=20, seed=3, effect=4.0):
    rng = np.random.default_rng(seed)
    base, load = rng.normal(scale=0.3, size=units), rng.normal(scale=1.0, size=units)
    rows = []
    for i in range(units):
        for t in range(periods):
            y = base[i] + load[i] * 0.2 * t + rng.normal(scale=0.2)
            if i == 0 and t >= t0:
                y += effect
            rows.append((f"u{i}", t, y))
    return pd.DataFrame(rows, columns=["unit", "t", "y"])


SCM = dict(method="scm", question="试点是否提高产出", unit="unit", time="t", outcome="y", cluster="unit",
           treated_unit="u0", intervention=20)


def run(tmp_path, frame, design):
    prep = core.prepare(tmp_path, frame, design)
    return prep, core.execute(tmp_path, prep["project_id"], prep["design_hash"])


# ---- gate 1: the design -----------------------------------------------------

def test_iv_without_an_exclusion_argument_cannot_be_confirmed(tmp_path):
    with pytest.raises(core.GateError, match="排他性"):
        core.prepare(tmp_path, iv_frame(), dict(IV, exclusion=""))


def test_iv_rejects_using_the_endogenous_variable_as_its_own_instrument(tmp_path):
    with pytest.raises(core.GateError, match="不能同时充当"):
        core.prepare(tmp_path, iv_frame(), dict(IV, instruments=["x"]))


def test_rdd_rejects_a_non_numeric_cutoff(tmp_path):
    with pytest.raises(core.GateError, match="断点"):
        core.prepare(tmp_path, rdd_frame(), dict(RDD, cutoff="高收入线"))


def test_rdd_rejects_a_non_positive_bandwidth(tmp_path):
    with pytest.raises(core.GateError, match="带宽"):
        core.prepare(tmp_path, rdd_frame(), dict(RDD, bandwidth=-0.1))


def test_scm_rejects_an_unknown_treated_unit(tmp_path):
    prep = core.prepare(tmp_path, scm_frame(), dict(SCM, treated_unit="不存在"))
    assert prep["audit"]["status"] == "pause"
    assert any("处理单位" in p for p in prep["audit"]["problems"])
    with pytest.raises(core.GateError, match="数据检查未通过"):
        core.execute(tmp_path, prep["project_id"], prep["design_hash"])


def test_unknown_method_lists_what_is_supported(tmp_path):
    with pytest.raises(core.GateError, match="iv"):
        core.prepare(tmp_path, iv_frame(), dict(IV, method="psm"))


# ---- gate 2: the data --------------------------------------------------------

def test_iv_pauses_on_a_non_numeric_instrument(tmp_path):
    f = iv_frame()
    f["z"] = "abc"
    assert core.prepare(tmp_path, f, IV)["audit"]["status"] == "pause"


def test_rdd_pauses_when_one_side_is_empty(tmp_path):
    f = rdd_frame()
    f = f[f.x > 0.05]
    prep = core.prepare(tmp_path, f, RDD)
    assert prep["audit"]["status"] == "pause" and any("断点两侧" in p for p in prep["audit"]["problems"])


def test_rdd_drops_observations_exactly_at_the_cutoff(tmp_path):
    f = rdd_frame()
    f.loc[:9, "x"] = 0.0
    prep = core.prepare(tmp_path, f, RDD)
    assert prep["audit"]["status"] == "partial" and any("恰好等于断点" in n for n in prep["audit"]["notes"])


def test_scm_pauses_on_too_few_donors(tmp_path):
    prep = core.prepare(tmp_path, scm_frame(units=6), SCM)
    assert prep["audit"]["status"] == "pause" and any("对照单位" in p for p in prep["audit"]["problems"])


def test_scm_pauses_on_duplicate_keys(tmp_path):
    f = scm_frame()
    prep = core.prepare(tmp_path, pd.concat([f, f.iloc[:3]]), SCM)
    assert prep["audit"]["status"] == "pause" and any("重复" in p for p in prep["audit"]["problems"])


def test_iv_and_rdd_do_not_require_a_panel_key(tmp_path):
    """A cross-section is a valid design for IV and RDD; unit/time are only needed for clustering."""
    f = iv_frame().drop(columns=["year"])      # no time column at all
    prep = core.prepare(tmp_path, f, IV)
    assert prep["audit"]["status"] in ("pass", "partial")
    _, res = run(tmp_path, f, IV)
    assert res["main"]["estimate"] == pytest.approx(2.0, abs=0.4)


def test_iv_without_a_cluster_column_is_refused(tmp_path):
    f = iv_frame().drop(columns=["firm", "year"])
    with pytest.raises(core.GateError, match="聚类列"):
        core.prepare(tmp_path, f, dict(IV, unit="", cluster=""))


# ---- gate 3: diagnostics decide the grade ------------------------------------

def test_clean_iv_recovers_the_effect(tmp_path):
    _, res = run(tmp_path, iv_frame(), IV)
    assert res["main"]["estimate"] == pytest.approx(2.0, abs=0.4)
    assert not res["first_stage"]["weak"]
    assert "排他性无法用数据检验" in " ".join(res["reasons"])   # never grade A: exclusion is untestable
    assert res["grade"] == "B"


def test_weak_instrument_is_downgraded_with_the_reason(tmp_path):
    _, res = run(tmp_path, iv_frame(strength=0.02), IV)
    assert res["first_stage"]["weak"] and any("第一阶段偏弱" in r for r in res["reasons"])
    assert res["grade"] == "B"


def test_rdd_clean_design_gets_grade_a(tmp_path):
    """Seed chosen from a 200-seed sweep: the covariate balance test rejects ~5% of clean data by design."""
    _, res = run(tmp_path, rdd_frame(seed=7), RDD)
    assert res["main"]["estimate"] == pytest.approx(3.0, abs=0.4)
    assert res["grade"] == "A", res["reasons"]


def test_rdd_covariate_test_is_calibrated_not_over_rejecting():
    """Over 200 clean seeds the balance test must reject about 5%, and catch a real jump every time."""
    rejects = sum(methods.rdd(rdd_frame(seed=s), dict(RDD, bandwidth=None))["balance"][0]["p"] < 0.05
                  for s in range(200))
    assert 0.02 <= rejects / 200 <= 0.10
    f = rdd_frame(seed=2)
    f["cov"] = f["cov"] + 2.0 * (f.x > 0)
    assert methods.rdd(f, dict(RDD, bandwidth=None))["balance"][0]["p"] < 1e-10


def test_rdd_manipulation_is_downgraded(tmp_path):
    f = rdd_frame()
    push = (f.x > -0.08) * (f.x < 0)
    f.loc[push, "x"] = np.abs(f.loc[push, "x"])
    _, res = run(tmp_path, f, RDD)
    assert res["grade"] == "B" and any("密度不连续" in r for r in res["reasons"])


def test_rdd_covariate_jump_is_downgraded(tmp_path):
    f = rdd_frame()
    f["cov"] = f["cov"] + 2.0 * (f.x > 0)          # the covariate jumps at the cutoff too
    _, res = run(tmp_path, f, RDD)
    assert res["grade"] == "B" and any("协变量在断点处不连续" in r for r in res["reasons"])


def test_scm_clean_design_gets_grade_a(tmp_path):
    _, res = run(tmp_path, scm_frame(seed=5), SCM)
    assert res["main"]["estimate"] == pytest.approx(4.0, abs=0.6)
    assert res["grade"] == "A", res["reasons"]


def test_scm_is_not_penalised_for_a_small_cluster_count(tmp_path):
    """SCM has no standard error, so the cluster-count gate does not apply to it."""
    _, res = run(tmp_path, scm_frame(units=25, seed=5), SCM)
    assert not any("聚类" in r for r in res["reasons"])


def test_scm_without_an_effect_is_downgraded(tmp_path):
    _, res = run(tmp_path, scm_frame(effect=0.0, seed=5), SCM)
    assert res["grade"] == "B" and any("安慰剂检验" in r for r in res["reasons"])


def test_scm_with_a_bad_pre_fit_is_downgraded(tmp_path):
    """The treated unit's pre-period path cannot be reproduced by any donor."""
    f = scm_frame(effect=4.0, seed=5)
    f.loc[(f.unit == "u0") * (f.t < 20), "y"] += 50.0
    _, res = run(tmp_path, f, SCM)
    assert res["grade"] == "B" and any("干预前拟合" in r for r in res["reasons"])


def test_redesign_after_seeing_results_is_marked_exploratory(tmp_path):
    f = rdd_frame()
    _, first = run(tmp_path, f, RDD)
    _, second = run(tmp_path, f, dict(RDD, bandwidth=0.3))
    assert not first["post_hoc"] and second["post_hoc"] and second["grade"] != "A"


def test_estimation_needs_the_confirmed_design_hash(tmp_path):
    prep = core.prepare(tmp_path, rdd_frame(), RDD)
    with pytest.raises(core.GateError, match="确认"):
        core.execute(tmp_path, prep["project_id"], "0" * 64)


# ---- reports -----------------------------------------------------------------

def test_each_method_writes_its_own_diagnostics(tmp_path):
    for frame, design, needle in ((iv_frame(), IV, "第一阶段"), (rdd_frame(), RDD, "断点诊断"),
                                  (scm_frame(), SCM, "安慰剂检验")):
        prep, res = run(tmp_path, frame, design)
        report = (tmp_path / "hub_runs" / prep["project_id"] / "report.md").read_text(encoding="utf-8")
        assert needle in report and "## 未做的检查" in report
        assert core.METHOD_NAMES[design["method"]] in report


def test_result_serialises_as_json_for_the_api(tmp_path):
    """A numpy scalar anywhere in the result used to reach JSONResponse and turn into a 400."""
    for frame, design in ((iv_frame(), IV), (rdd_frame(), RDD), (scm_frame(), SCM)):
        _, res = run(tmp_path, frame, design)
        json.loads(json.dumps(res, ensure_ascii=False))          # no default= fallback allowed


def test_endpoint_returns_200_for_every_method(tmp_path):
    import base64

    from starlette.testclient import TestClient

    from econ_agent.server import create_app

    c = TestClient(create_app(project_root=tmp_path), base_url="http://127.0.0.1:8765", client=("127.0.0.1", 5000))
    h = {"origin": "http://127.0.0.1:8765"}
    for frame, design in ((iv_frame(), IV), (rdd_frame(seed=7), RDD), (scm_frame(seed=5), SCM)):
        body = {"filename": "p.csv", "data": base64.b64encode(frame.to_csv(index=False).encode()).decode(),
                "design": design}
        p = c.post("/api/expert/prepare", json=body, headers=h).json()
        r = c.post("/api/expert/run", json={"project_id": p["project_id"], "design_hash": p["design_hash"]}, headers=h)
        assert r.status_code == 200, r.text[:200]
        assert r.json()["grade"] in ("A", "B") and r.json()["report"]


def test_scm_report_does_not_invent_a_standard_error(tmp_path):
    prep, res = run(tmp_path, scm_frame(), SCM)
    report = (tmp_path / "hub_runs" / prep["project_id"] / "report.md").read_text(encoding="utf-8")
    assert "没有单一标准误" in report
