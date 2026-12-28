"""Tests for newly completed modules: symbols, news, peer/two-factor, Vol/DID/IV/VAR, review, packaging, web API."""
from __future__ import annotations

import json
import zipfile

import numpy as np
import pandas as pd
import pytest
from starlette.testclient import TestClient

from conftest import bdays, build_case, closes_from_returns, price_frame, random_returns

from econ_agent import estimate, fetch, integrate, models, news, packaging, plots, report, review, robustness, schemas, symbols, validate
from econ_agent.agent import ModelConfig
from econ_agent.agent.llm_client import _build_payload, _extract_non_stream_text, _openai_endpoint
from econ_agent.server import create_app


# ----------------------------- symbols & peer -------------------------------
def test_symbols_resolve_and_exclude_self():
    res = symbols.resolve_from_text("中际旭创今天跌了多少？对比创业板指")
    assert res["stock"]["instrument"] == "300308.SZ"
    assert res["stock"]["industry"] == "801770.SW"
    assert res["market"]["instrument"] == "399006.SZ"
    assert res["industry"] is None  # not explicitly mentioned in prompt -> caller inherits active/default industry
    peers = [p["instrument"] for p in res["stock"]["peers"]]
    assert "300308.SZ" not in peers
    assert len(peers) >= 2


def test_peer_equal_weight_index_excludes_target():
    dates = bdays("2026-12-18", 5)
    f_self = price_frame(dates, [100, 200, 300, 400, 500])  # huge outlier if not excluded
    f_p1 = price_frame(dates, [10, 10.1, 10.201, 10.30301, 10.40604])  # +1% daily
    idx_df, kept = fetch.build_peer_index_frame(
        {"300308.SZ": f_self, "300502.SZ": f_p1}, exclude_symbol="300308.SZ"
    )
    assert kept == ["300502.SZ"]
    rets = integrate.compute_returns(idx_df, dates)
    assert np.allclose(rets["ret"], 0.01, atol=1e-5)


# ----------------------------- news time_unknown ----------------------------
def test_date_only_event_marked_time_unknown(tmp_path):
    trading = bdays("2026-12-18", 10)
    T = trading[-1]
    ev = pd.DataFrame([
        dict(event_id="date_only", title="仅含日期公告", first_public_at=T, timezone="Asia/Shanghai"),
        dict(event_id="clock_ok", title="含时分公告", first_public_at=f"{T} 14:30", timezone="Asia/Shanghai"),
    ])
    aligned = integrate.align_events(ev, trading, event_date=T).set_index("event_id")
    assert aligned.loc["date_only", "relation"] == "time_unknown"
    assert aligned.loc["date_only", "available_session"] == "unknown"
    assert aligned.loc["clock_ok", "relation"] == "same_session"


def test_manual_event_and_offline_news_manifest(sample_case_122):
    case, dates = sample_case_122
    added = news.add_manual_event(case, title="测试公告", first_public_at=f"{dates[-1]} 20:00")
    assert added["has_clock_time"] is True
    assert added["total_events"] == 1
    manifest = news.fetch_case_events(case, offline=True)
    assert manifest["total_events"] == 1
    assert manifest["offline"] is True


# ----------------------------- two-factor OLS -------------------------------
def test_two_factor_ols_identity_and_vif(tmp_path):
    dates = bdays("2026-12-18", 150)
    rng = np.random.default_rng(101)
    m = rng.normal(0.0, 0.01, 149)
    ind = 0.7 * m + rng.normal(0.0, 0.008, 149)
    s = 0.0005 + 0.8 * m + 0.9 * ind + rng.normal(0.0, 0.006, 149)
    case = build_case(
        tmp_path,
        stock_frame=price_frame(dates, closes_from_returns(100.0, s)),
        market_frame=price_frame(dates, closes_from_returns(4000.0, m)),
        industry_frame=price_frame(dates, closes_from_returns(5000.0, ind)),
        event_date=dates[-1],
    )
    integrate.run_integrate(case)
    validate.run_validate(case)
    main_row = estimate.run_estimate(case)
    rob = robustness.run_robustness(case)
    tf = [x for x in rob["specs"] if x["benchmark"] == "market+industry"]
    assert tf and tf[0]["status"] == "ok"
    detail = json.loads((case.runs_dir / f"{tf[0]['run_id']}.json").read_text(encoding="utf-8"))
    tfd = detail["two_factor"]
    total = tfd["market_contribution"] + tfd["factor2_contribution"] + tfd["intercept_contribution"] + tfd["unexplained_return"]
    assert total == pytest.approx(tfd["actual_return"], abs=1e-10)
    assert tfd["vif"] > 1.0
    assert main_row["run_id"] != tf[0]["run_id"]


# ----------------------------- extended models ------------------------------
def test_describe_forecast_did_var(tmp_path):
    dates = bdays("2026-12-18", 160)
    rng = np.random.default_rng(202)
    m = rng.normal(0.0002, 0.012, 159)
    ind = 0.8 * m + rng.normal(0.0, 0.006, 159)
    s = 0.0003 + 1.2 * m + 0.5 * ind + rng.normal(0.0, 0.01, 159)
    case = build_case(
        tmp_path,
        stock_frame=price_frame(dates, closes_from_returns(100.0, s)),
        market_frame=price_frame(dates, closes_from_returns(4000.0, m)),
        industry_frame=price_frame(dates, closes_from_returns(5000.0, ind)),
        event_date=dates[-1],
    )
    integrate.run_integrate(case)
    validate.run_validate(case)

    d = models.run_descriptive_analysis(case)
    assert d["annualized_vol_20d"] > 0
    assert (case.figures_dir / "volatility_regime.png").exists()

    f = models.run_volatility_forecast(case, horizon=3, oos_days=25)
    assert f["best_model_by_qlike"] in ("hist20", "ewma", "garch11", "har_rv")
    assert f["recommended_forecast"]["next_daily_vol"] > 0
    assert (case.figures_dir / "volatility_forecast.png").exists()

    did = models.run_causal_event_study(case, pre_window=5)
    assert did["identification_verdict"] == "identification_blocked_association_only"
    assert any("no_same_session_announcement" in b for b in did["identification_blockers"])
    assert (case.figures_dir / "did_event_study.png").exists()

    v = models.run_var_for_case(case, maxlags=3, horizon=6)
    assert v["selected_lag_aic"] >= 1
    assert len(v["granger_causality"]) >= 2
    assert (case.figures_dir / "var_irf.png").exists()


def test_iv_2sls_recovers_slope():
    rng = np.random.default_rng(77)
    n = 400
    z = rng.normal(0, 1, n)
    u = rng.normal(0, 1, n)
    x_endog = 0.9 * z + 0.7 * u + rng.normal(0, 0.5, n)
    y = 1.5 + 2.0 * x_endog + u
    df = pd.DataFrame({"y": y, "x": x_endog, "z": z})
    res = models.run_iv_2sls(df, y_col="y", endog_col="x", instr_cols=["z"], se_type="classical")
    assert res["weak_instrument"] is False
    assert res["first_stage_f"] > 50
    assert abs(res["beta_endog"] - 2.0) < 0.25


# ----------------------------- review & packaging ---------------------------
def test_automated_three_agent_review_and_package(tmp_path):
    dates = bdays("2026-12-18", 140)
    s_ret, m_ret = random_returns(139, seed=33)
    ind_ret = 0.8 * m_ret + np.random.default_rng(34).normal(0, 0.005, 139)
    case = build_case(
        tmp_path,
        stock_frame=price_frame(dates, closes_from_returns(100.0, s_ret)),
        market_frame=price_frame(dates, closes_from_returns(4000.0, m_ret)),
        industry_frame=price_frame(dates, closes_from_returns(5000.0, ind_ret)),
        event_date=dates[-1],
    )
    integrate.run_integrate(case)
    validate.run_validate(case)
    estimate.run_estimate(case)
    robustness.run_robustness(case)
    plots.run_plots(case)
    report.run_report(case)

    rev = review.run_full_review(case, preserve_existing=False)
    assert rev["overall_pass"] is True
    assert rev["data_auditor"]["verdict"] == "AUDIT CLEAN"
    assert rev["compute_verifier"]["verdict"].startswith("VERIFIED")
    assert rev["method_reviewer"]["verdict"].startswith("METHOD OK")
    assert (case.figures_dir / "beta_stability.png").exists()

    zpath = packaging.build_replication_package(case)
    assert zpath.exists()
    with zipfile.ZipFile(zpath) as zf:
        names = set(zf.namelist())
        assert "environment.json" in names
        assert "checksums.sha256" in names
        assert "REPRODUCE.md" in names
        assert any(n.endswith("/report.md") for n in names)


# ----------------------------- LLM client & web server ----------------------
def test_llm_client_protocol_helpers():
    assert _openai_endpoint("https://api.deepseek.com/v1", "/chat/completions") == "https://api.deepseek.com/v1/chat/completions"
    assert _openai_endpoint("https://api.openai.com/v1/chat/completions", "/chat/completions") == "https://api.openai.com/v1/chat/completions"
    c_ant = ModelConfig(protocol="anthropic", model="claude-sonnet-4-5")
    p_ant = _build_payload(c_ant, [{"role": "system", "content": "sys"}, {"role": "user", "content": "hi"}], stream=False)
    assert p_ant["system"] == "sys"
    assert _extract_non_stream_text("anthropic", {"content": [{"type": "text", "text": "OK"}]}) == "OK"
    c_gem = ModelConfig(protocol="gemini", model="gemini-2.5-flash")
    p_gem = _build_payload(c_gem, [{"role": "system", "content": "sys"}, {"role": "user", "content": "hi"}], stream=False)
    assert p_gem["systemInstruction"]["parts"][0]["text"] == "sys"
    assert _extract_non_stream_text("gemini", {"candidates": [{"content": {"parts": [{"text": "OK"}]}}]}) == "OK"


def test_web_server_endpoints(tmp_path):
    # Create a miniature project root with one valid case
    dates = bdays("2026-12-18", 130)
    s_ret, m_ret = random_returns(129, seed=55)
    case_dir = tmp_path / "cases" / "300308_2026-12-18"
    case_dir.parent.mkdir(parents=True, exist_ok=True)
    case = build_case(
        tmp_path / "cases",
        stock_frame=price_frame(dates, closes_from_returns(100.0, s_ret)),
        market_frame=price_frame(dates, closes_from_returns(4000.0, m_ret)),
        event_date=dates[-1],
        name="300308_2026-12-18",
    )
    integrate.run_integrate(case)
    validate.run_validate(case)
    estimate.run_estimate(case)
    robustness.run_robustness(case)
    plots.run_plots(case)
    report.run_report(case)

    app = create_app(project_root=tmp_path)
    client = TestClient(app)

    r_idx = client.get("/")
    assert r_idx.status_code == 200 and "Econometric Agent" in r_idx.text

    r_health = client.get("/api/health")
    assert r_health.status_code == 200 and r_health.json()["ok"] is True

    r_presets = client.get("/api/models/presets")
    assert r_presets.status_code == 200 and len(r_presets.json()["presets"]) >= 10

    r_cases = client.get("/api/cases")
    assert r_cases.status_code == 200 and r_cases.json()["cases"][0]["case_id"] == "300308_2026-12-18"

    r_test = client.post("/api/models/test", json={"protocol": "builtin"})
    assert r_test.status_code == 200 and r_test.json()["ok"] is True

    # Non-streaming chat in builtin mode
    r_chat = client.post("/api/chat", json={
        "message": "中际旭创跌了多少？明天波动率预测多少？",
        "model_config": {"protocol": "builtin"},
        "active_case_id": "300308_2026-12-18",
        "offline": True,
    })
    assert r_chat.status_code == 200
    body = r_chat.json()
    assert "样本外波动率预测" in body["reply"]
    assert body["case_id"] == "300308_2026-12-18"

    # Manual event addition
    r_ev = client.post("/api/cases/300308_2026-12-18/events", json={
        "title": "盘后公告测试",
        "first_public_at": "2026-12-18 20:30",
        "rerun": True,
    })
    assert r_ev.status_code == 200 and r_ev.json()["ok"] is True
    assert r_ev.json()["added"]["total_events"] == 1

    # Figure fetch & path traversal rejection
    assert client.get("/api/cases/300308_2026-12-18/figures/decomposition.png").status_code == 200
    assert client.get("/api/cases/../../etc/passwd").status_code == 404

    # Replication package download
    r_pkg = client.get("/api/cases/300308_2026-12-18/package")
    assert r_pkg.status_code == 200 and r_pkg.headers["content-type"] == "application/zip"
