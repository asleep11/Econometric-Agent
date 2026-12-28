import json
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pandas as pd
import pytest
from starlette.testclient import TestClient

from econ_agent.agent import ima, study
from econ_agent.agent.research_agent import MODE_RULES, unverified_numbers
from econ_agent.agent.tools import Series, Toolbox
from econ_agent.server import create_app


HEAD = {"origin": "http://127.0.0.1:8765", "x-ima-read": "1"}


def _sample_ohlcv(n: int = 45) -> pd.DataFrame:
    dates = pd.bdate_range("2025-01-02", periods=n).strftime("%Y-%m-%d")
    rng = np.random.default_rng(42)
    close = 100.0 * np.exp(np.cumsum(rng.normal(0.0005, 0.015, size=n)))
    high = close * 1.02
    low = close * 0.98
    vol = rng.uniform(1e6, 3e6, size=n)
    amt = close * vol
    turnover = rng.uniform(0.5, 3.0, size=n)
    return pd.DataFrame({
        "date": dates,
        "value": close,
        "open": close * 0.995,
        "high": high,
        "low": low,
        "volume": vol,
        "amount": amt,
        "turnover": turnover,
    })


def test_ima_local_journals_only_and_other_kbs_untouched(tmp_path, monkeypatch):
    monkeypatch.setattr(ima, "local_credentials_available", lambda: True)
    monkeypatch.setattr(ima, "LOCAL_JOURNAL_LIBS", {"en": ("demo-en", "English"), "cn": ("demo-cn", "Chinese")})

    def fake(args, **kwargs):
        req = json.loads(args[-1])
        if "limit" in req:
            names = {"经济研究期刊-合集": "经济研究期刊-合集", "英文顶刊完整论文": "英文顶刊完整论文"}
            items = [{"name": names[req["query"]], "id": "kb_1"}] if req["query"] in names else []
        else:
            items = [{"title": "Stock-repurchases-and-liquidity_2016_JFE.pdf", "highlight_content": "snippet"}]
        return SimpleNamespace(returncode=0, stdout=json.dumps({"code": 0, "data": {"info_list": items}}))

    monkeypatch.setattr(ima.subprocess, "run", fake)
    client = TestClient(create_app(tmp_path), base_url=HEAD["origin"], client=("127.0.0.1", 5000))

    # cn/en without client/key should succeed using local credentials
    r_ok = client.post("/api/ima/search", json={"sources": ["cn", "en"], "query": "流动性", "english": "liquidity"}, headers=HEAD)
    assert r_ok.status_code == 200
    assert len(r_ok.json()["results"]) == 2

    # bank/semi without client/key must STILL be rejected (do not touch other KBs)
    r_denied = client.post("/api/ima/search", json={"sources": ["cn", "bank"], "query": "流动性"}, headers=HEAD)
    assert r_denied.status_code == 400


def test_search_local_journals_year_filter_and_scope(monkeypatch):
    monkeypatch.setattr(ima, "local_credentials_available", lambda: True)
    monkeypatch.setattr(ima, "LOCAL_JOURNAL_LIBS", {"en": ("demo-en", "English"), "cn": ("demo-cn", "Chinese")})

    def fake_query(action, body):
        assert action == "search_knowledge"
        if body["knowledge_base_id"] == "demo-en":
            return {"items": [
                {"title": "Old-Paper_2019_JFE.pdf", "media_id": "m1", "highlight_content": "old"},
                {"title": "New-Paper_2025_RFS.pdf", "media_id": "m2", "highlight_content": "new"},
            ], "cursor": ""}
        return {"items": [{"title": "流动性与货币政策_彭兴韵.pdf", "media_id": "m3", "highlight_content": "cn"}], "cursor": ""}

    monkeypatch.setattr(ima, "_query", fake_query)
    res = ima.search_local_journals(query="流动性", english="liquidity", sources=("cn", "en"), max_year=2023)
    by_src = {g["source"]: g for g in res["groups"]}
    assert [h["title"] for h in by_src["en"]["hits"]] == ["Old-Paper_2019_JFE.pdf"]
    assert by_src["en"]["hits"][0]["year"] == 2019
    assert "未按年份过滤" in by_src["cn"]["note"]

    with pytest.raises(ValueError):
        ima.search_local_journals(query="test", sources=("bank",))


def test_construct_variables_and_missing_diagnostics(tmp_path):
    tb = Toolbox(tmp_path, tmp_path / "run", offline=True)
    tb.run_dir.mkdir(parents=True, exist_ok=True)
    base = Series("", "测试个股", "元", "daily", "mock", _sample_ohlcv(), kind="price")
    h = tb._new_handle(base)

    out = tb.run("construct_variables", {
        "handle": h,
        "variables": ["amihud_illiq", "turnover", "realized_vol", "hl_spread_proxy", "bm_ratio"],
        "window": 10,
    })
    assert out["ok"] is True
    built = {x["variable"] for x in out["constructed"]}
    assert built == {"amihud_illiq", "turnover", "realized_vol", "hl_spread_proxy"}
    assert len(out["missing"]) == 1 and out["missing"][0]["variable"] == "bm_ratio"
    # Newly constructed handles must be registered in toolbox
    for row in out["constructed"]:
        assert row["handle"] in tb.series


def test_prepare_injects_expert_skills_and_propose_design(tmp_path):
    project_root = Path(__file__).resolve().parents[1]
    docs = study.prepare("研究政策冲击对流动性的影响", tmp_path, mode="expert")
    for name in ("check-identification", "devils-advocate", "challenge", "financial-econometrics-expert"):
        assert name in docs

    tb = Toolbox(project_root, tmp_path / "run", offline=True)
    tb.run_dir.mkdir(parents=True, exist_ok=True)
    # Missing exclusion + missing columns should be reported explicitly, not fabricated
    res = tb.run("propose_design", {
        "question": "再贷款政策对个股流动性的因果影响",
        "method": "iv",
        "outcome": "amihud_illiq",
        "endogenous": "loan_uptake",
        "instruments": ["exposure_iv"],
        "cluster": "firm_id",
        "exclusion": "",
    })
    assert res["ok"] is True
    assert res["ready_to_estimate"] is False
    assert any("排他性" in err for err in res["design_errors"])
    assert any("amihud_illiq" in m for m in res["missing_variables"])
    assert "tier2_frontier" in res["method_spectrum"]
    assert len(res["identification_checks"]) == 6


def test_expert_skeleton_and_explicit_unverified_tag():
    assert "研究故事与背景总览" in MODE_RULES["expert"]
    assert "[待核验]" in MODE_RULES["expert"]
    # Tagged unverified figure is accepted as explicit state; bare figure is still caught
    assert unverified_numbers("转化率约为 64%[待核验]，签约规模待核实。", set(), "政策效果如何") == []
    assert "64" in unverified_numbers("转化率约为 64%，签约规模 4400 亿。", set(), "政策效果如何")


def test_propose_design_structural_identification_gates(tmp_path):
    project_root = Path(__file__).resolve().parents[1]
    tb = Toolbox(project_root, tmp_path / "run", offline=True)
    tb.run_dir.mkdir(parents=True, exist_ok=True)

    # Under-identified (2 params, 1 moment) -> rejected cleanly
    bad = tb.run("propose_design", {
        "question": "融资约束对企业投资的动态影响",
        "method": "structural",
        "outcome": "investment_rate",
        "structural_family": "smm_corporate",
        "deep_parameters": ["psi_adj_cost", "lambda_fin_friction"],
        "target_moments": ["mean_ik"],
    })
    assert bad["ok"] is True
    assert bad["ready_to_estimate"] is False
    assert any("阶条件不足" in e for e in bad["design_errors"])

    # Over-identified (2 params, 4 moments) -> ready with overid_df=2
    good = tb.run("propose_design", {
        "question": "融资约束对企业投资的动态影响",
        "method": "structural",
        "outcome": "investment_rate",
        "structural_family": "smm_corporate",
        "deep_parameters": ["psi_adj_cost", "lambda_fin_friction"],
        "target_moments": ["mean_ik", "std_ik", "ac1_ik", "cf_sensitivity"],
        "counterfactual_policy": "再贷款政策使外部融资摩擦 lambda 下降 25%",
    })
    assert good["ok"] is True
    assert good["ready_to_estimate"] is True
    assert good["normalised_design"]["overid_df"] == 2
    assert len(good["identification_checks"]) == 6


def test_estimate_structural_gmm_and_smm(tmp_path):
    tb = Toolbox(tmp_path, tmp_path / "run", offline=True)
    tb.run_dir.mkdir(parents=True, exist_ok=True)

    # 1. Two-step GMM on synthetic endogenous DGP with 2 valid instruments
    n = 200
    rng = np.random.default_rng(123)
    dates = pd.bdate_range("2024-01-02", periods=n).strftime("%Y-%m-%d")
    z1 = rng.normal(size=n)
    z2 = rng.normal(size=n)
    u = rng.normal(scale=0.5, size=n)
    x = 0.8 * z1 - 0.6 * z2 + 0.7 * u + rng.normal(scale=0.3, size=n)
    y = 1.5 + 2.0 * x + u

    hy = tb._new_handle(Series("", "y_out", "pt", "daily", "sim", pd.DataFrame({"date": dates, "value": y})))
    hx = tb._new_handle(Series("", "x_endog", "pt", "daily", "sim", pd.DataFrame({"date": dates, "value": x})))
    hz1 = tb._new_handle(Series("", "z1", "pt", "daily", "sim", pd.DataFrame({"date": dates, "value": z1})))
    hz2 = tb._new_handle(Series("", "z2", "pt", "daily", "sim", pd.DataFrame({"date": dates, "value": z2})))

    gmm_res = tb.run("estimate_structural", {
        "estimator": "gmm",
        "y": hy,
        "x": [hx],
        "z": [hz1, hz2],
        "hac_lags": 2,
        "counterfactual_shift": {f"{hx}(x_endog)": 0.5},
    })
    assert gmm_res["ok"] is True
    slope = next(p for p in gmm_res["parameters"] if p["parameter"].startswith(hx))
    assert abs(slope["estimate"] - 2.0) < 0.25
    assert gmm_res["hansen_j"]["df"] == 1
    assert gmm_res["hansen_j"]["pass_05"] is True
    assert gmm_res["counterfactual"] is not None

    # 2. Deterministic SMM corporate investment friction + counterfactual
    smm_corp = tb.run("estimate_structural", {
        "estimator": "smm",
        "template": "corporate_investment_friction",
        "target_moments": {"mean_ik": 0.085, "std_ik": 0.03, "ac1_ik": 0.65, "cf_sensitivity": 0.25},
        "seed": 42,
    })
    assert smm_corp["ok"] is True
    assert len(smm_corp["parameters"]) == 3
    assert all(p["primary_identifying_moment"] for p in smm_corp["parameters"])
    assert len(smm_corp["counterfactual"]["simulated_effects"]) == 4

    # 3. Deterministic SMM consumption Euler SDF
    smm_sdf = tb.run("estimate_structural", {
        "estimator": "smm",
        "template": "consumption_euler_sdf",
        "target_moments": {"risk_free_rate_pct": 2.0, "equity_premium_pct": 5.0, "sharpe_ratio": 0.31},
        "seed": 42,
    })
    assert smm_sdf["ok"] is True
    assert len(smm_sdf["parameters"]) == 2

