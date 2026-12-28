"""Comprehensive regression suite covering every P0 & Section-3 issue from Econometric_Agent_Acceptance.md."""
from __future__ import annotations

import json
import os
import shutil
import subprocess
import zipfile
from pathlib import Path

import httpx
import numpy as np
import pandas as pd
import pytest
from starlette.testclient import TestClient

from conftest import bdays, build_case, closes_from_returns, price_frame, random_returns

from econ_agent import __version__, estimate, fetch, integrate, models, news, packaging, plots, report, review, robustness, schemas, symbols, validate
from econ_agent.agent import ModelConfig, llm_client, orchestrator
from econ_agent.case import Case
from econ_agent.server import create_app


def _make_full_project(tmp_path: Path, stock: str = "300308.SZ", stock_name: str = "中际旭创",
                       event_date: str = "2026-12-18") -> tuple[Path, Case]:
    dates = bdays(event_date, 150)
    rng = np.random.default_rng(42)
    m = rng.normal(0.0002, 0.012, len(dates) - 1)
    ind = 0.8 * m + rng.normal(0.0, 0.006, len(dates) - 1)
    s = -0.0003 + 1.4 * m + 0.3 * ind + rng.normal(0.0, 0.008, len(dates) - 1)
    s[-1] = -0.0131  # negative event-day return
    case_id = f"{stock.split('.')[0]}_{event_date}"
    case = build_case(
        tmp_path / "cases",
        stock_frame=price_frame(dates, closes_from_returns(100.0, s)),
        market_frame=price_frame(dates, closes_from_returns(4000.0, m)),
        industry_frame=price_frame(dates, closes_from_returns(5000.0, ind)),
        event_date=event_date,
        name=case_id,
        config={"stock_name": stock_name, "market_name": "沪深300", "industry_name": "申万通信"},
    )
    # Match request & manifest instruments to requested stock and real industry index 801770.SW
    req_df = schemas.read_request(case.request_path)
    req_df.loc[req_df["variable"] == "stock_return", "instrument"] = stock
    req_df.loc[req_df["variable"] == "industry_return", "instrument"] = "801770.SW"
    schemas.write_request(case.request_path, req_df.to_dict("records"))
    mf = schemas.read_manifest(case.manifest_path)
    mf.loc[mf["variable"] == "stock_return", "instrument"] = stock
    mf.loc[mf["variable"] == "industry_return", "instrument"] = "801770.SW"
    schemas.write_manifest(case.manifest_path, mf)
    for var, inst in (("stock_return", stock), ("industry_return", "801770.SW")):
        vrow = mf[mf["variable"] == var].iloc[-1]
        mpath = case.snapshots_dir / vrow["snapshot_id"] / "meta.json"
        meta = json.loads(mpath.read_text(encoding="utf-8"))
        meta["instrument"] = inst
        mpath.write_text(json.dumps(meta, ensure_ascii=False, indent=2), encoding="utf-8")

    integrate.run_integrate(case)
    validate.run_validate(case)
    estimate.run_estimate(case)
    robustness.run_robustness(case)
    plots.run_plots(case)
    report.run_report(case)
    review.run_full_review(case, preserve_existing=False)
    return tmp_path, case


# ---------------------------------------------------------------------------
# P0-1: start_web.bat fresh directory venv creation command
# ---------------------------------------------------------------------------
@pytest.mark.skipif(os.name != "nt", reason="Windows cmd.exe only")
def test_p0_1_start_web_bat_dry_run_without_venv(tmp_path):
    src_bat = Path(__file__).resolve().parents[1] / "start_web.bat"
    dst_bat = tmp_path / "start_web.bat"
    shutil.copy2(src_bat, dst_bat)
    env = dict(os.environ, ECON_AGENT_DRY_RUN="1", ECON_AGENT_NO_PAUSE="1")
    proc = subprocess.run(["cmd.exe", "/c", str(dst_bat)], cwd=str(tmp_path), env=env,
                          capture_output=True, text=True, timeout=15)
    assert proc.returncode == 0, proc.stdout + proc.stderr
    assert "[DRY_RUN] VENV_CMD=" in proc.stdout
    cmd_line = [ln for ln in proc.stdout.splitlines() if "[DRY_RUN] VENV_CMD=" in ln][0]
    cmd_val = cmd_line.split("VENV_CMD=", 1)[1].strip()
    assert cmd_val.endswith("-m venv .venv")
    assert not cmd_val.startswith("-m venv"), f"SYS_PY was empty: {cmd_line}"


# ---------------------------------------------------------------------------
# P0-2: Chinese-adjacent dates/tickers, benchmark switch, inheritance, invalid dates
# ---------------------------------------------------------------------------
def test_p0_2_chinese_adjacent_date_and_ticker_parsing(tmp_path):
    root, _ = _make_full_project(tmp_path)
    p1 = orchestrator.parse_user_request("中际旭创2026-12-17跌了多少？", active_case_id="300308_2026-12-18",
                                         project_root=root, offline=True)
    p2 = orchestrator.parse_user_request("中际旭创 2026-12-17 跌了多少？", active_case_id="300308_2026-12-18",
                                         project_root=root, offline=True)
    assert p1["event_date"] == "2026-12-17" == p2["event_date"]
    assert p1["stock"]["instrument"] == "300308.SZ"

    p3 = orchestrator.parse_user_request("请分析300502的收益", active_case_id="300308_2026-12-18",
                                         project_root=root, offline=True)
    assert p3["stock"]["instrument"] == "300502.SZ"
    assert p3["stock"]["known"] is True

    p_unk = orchestrator.parse_user_request("请分析999999的收益", active_case_id="300308_2026-12-18",
                                            project_root=root, offline=True)
    assert p_unk["stock"]["instrument"] == "999999.SZ"
    assert p_unk["stock"]["known"] is False
    assert p_unk["clarification_needed"] is not None


def test_p0_2_benchmark_switch_and_inheritance_and_invalid_date(tmp_path):
    root, _ = _make_full_project(tmp_path, stock="300502.SZ", stock_name="新易盛", event_date="2026-12-18")
    client = TestClient(create_app(project_root=root))

    # 1. Invalid date -> HTTP 400 (never 500)
    r_bad = client.post("/api/chat", json={
        "message": "新易盛 2026-02-30 跌了多少？",
        "active_case_id": "300502_2026-12-18",
        "offline": True,
    })
    assert r_bad.status_code == 400
    assert "无效日期" in r_bad.json()["error"]

    # 2. Switch benchmark to 创业板指 -> must NOT silently reuse 沪深300!
    r_bm = client.post("/api/chat", json={
        "message": "请用创业板指作为基准解释新易盛的跌幅",
        "active_case_id": "300502_2026-12-18",
        "offline": True,
    })
    assert r_bm.status_code == 200
    assert "mkt399006" in r_bm.json()["case_id"]
    assert "暂停" in r_bm.json()["reply"]

    # 3. Follow-up changing ONLY date on 新易盛 -> inherits 300502.SZ!
    r_dt = client.post("/api/chat", json={
        "message": "请换到 2026-12-17 再做归因",
        "active_case_id": "300502_2026-12-18",
        "offline": True,
    })
    assert r_dt.status_code == 200
    assert r_dt.json()["case_id"] == "300502_2026-12-17"
    assert "新易盛" in r_dt.json()["reply"]
    assert "中际旭创" not in r_dt.json()["reply"]

    # 4. Switch to total_return on 新易盛 -> keeps 300502.SZ & total_return!
    r_tr = client.post("/api/chat", json={
        "message": "请切换为含息口径重新做归因",
        "active_case_id": "300502_2026-12-18",
        "offline": True,
    })
    assert r_tr.status_code == 200
    assert r_tr.json()["case_id"] == "300502_2026-12-18_total"
    new_cfg = json.loads((root / "cases" / "300502_2026-12-18_total" / "case_config.json").read_text(encoding="utf-8"))
    assert new_cfg["stock_name"] == "新易盛"
    assert new_cfg["price_basis"] == "total_return"


# ---------------------------------------------------------------------------
# P0-3: Paused case blocks detail summary, followup, figures (409), package (409)
# ---------------------------------------------------------------------------
def test_p0_3_paused_case_never_leaks_stale_artifacts_or_followup(tmp_path):
    root, case = _make_full_project(tmp_path)
    cfg = case.load_config()
    cfg["event_date"] = "2026-12-21"
    case.save_config(cfg)
    integrate.run_integrate(case)
    st = validate.run_validate(case)
    assert st["status"] == "pause"

    client = TestClient(create_app(project_root=root))

    # Detail payload hides old summary/figures/report
    r_det = client.get("/api/cases/300308_2026-12-18")
    assert r_det.status_code == 200
    det = r_det.json()
    assert det["deliverable_valid"] is False
    assert det["main_summary"] is None
    assert det["figures"] == []
    assert "暂停" in det["artifacts"]["report.md"]
    assert "-1.31%" not in det["artifacts"]["report.md"]

    # Figures and replication zip return 409
    assert client.get("/api/cases/300308_2026-12-18/figures/decomposition.png").status_code == 409
    assert client.get("/api/cases/300308_2026-12-18/package").status_code == 409

    # Follow-up "怎么理解？" must NOT repeat old Dec 18 return!
    r_fu = client.post("/api/chat", json={
        "message": "怎么理解？",
        "active_case_id": "300308_2026-12-18",
        "offline": True,
    })
    assert r_fu.status_code == 200
    assert "暂停" in r_fu.json()["reply"]
    assert "-1.31%" not in r_fu.json()["reply"]


# ---------------------------------------------------------------------------
# P0-4: Offline lock + dual news source failure disclosure
# ---------------------------------------------------------------------------
def test_p0_4_offline_flag_cannot_be_overridden_and_news_failure_disclosed(tmp_path, monkeypatch):
    root, case = _make_full_project(tmp_path)
    orig_fetch_events = news.fetch_case_events
    calls = {"fetch": 0, "news": 0}
    monkeypatch.setattr(fetch, "run_fetch", lambda *a, **kw: calls.__setitem__("fetch", calls["fetch"] + 1) or {"attempts": []})
    monkeypatch.setattr(news, "fetch_case_events", lambda *a, **kw: calls.__setitem__("news", calls["news"] + 1) or {"status": "offline_local", "total_events": 0, "time_unknown_count": 0, "errors": []})

    client = TestClient(create_app(project_root=root))
    r = client.post("/api/chat", json={
        "message": "请不要联网，复核当前案例",
        "active_case_id": "300308_2026-12-18",
        "offline": True,
    })
    assert r.status_code == 200
    assert calls["fetch"] == 0
    assert calls["news"] == 0

    # Simulate both news providers failing directly on the real fetch_case_events
    monkeypatch.setattr(news, "fetch_case_events", orig_fetch_events)
    monkeypatch.setattr(news, "_fetch_akshare_news", lambda *a, **kw: ([], "akshare down"))
    monkeypatch.setattr(news, "_fetch_eastmoney_notices", lambda *a, **kw: ([], "eastmoney timeout"))
    nm = news.fetch_case_events(case, offline=False)
    assert nm["status"] == "all_failed"
    assert len(nm["errors"]) == 2
    report.run_report(case)
    assert "不能据此认定当日无公告" in case.report_path.read_text(encoding="utf-8")


# ---------------------------------------------------------------------------
# P0-5: External LLM verifier blocks wrong numbers/sign/causal claims & empty 200
# ---------------------------------------------------------------------------
def test_p0_5_llm_empty_200_rejected_and_hallucination_blocked(tmp_path, monkeypatch):
    root, case = _make_full_project(tmp_path)

    # 1. HTTP 200 empty JSON object must fail test_connection
    async def _fake_empty_post(self, url, **kwargs):
        return httpx.Response(200, json={})

    monkeypatch.setattr(httpx.AsyncClient, "post", _fake_empty_post)
    res_empty = pytest.importorskip("asyncio").run(
        llm_client.test_connection(ModelConfig(protocol="openai", base_url="https://mock.local/v1", model="mock-gpt", api_key="k"))
    )
    assert res_empty["ok"] is False
    assert "EmptyResponseError" in res_empty["error"]

    # 2. Stream returning fabricated "99.99%, 完全由新闻导致" is intercepted across all 3 protocols!
    async def _fake_bad_stream(cfg, msgs, **kwargs):
        yield "测试：个股当日上涨 99.99%，完全由新闻导致。"

    monkeypatch.setattr(orchestrator, "chat_stream", _fake_bad_stream)
    client = TestClient(create_app(project_root=root))
    for proto in ("openai", "anthropic", "gemini"):
        r = client.post("/api/chat", json={
            "message": "中际旭创2026-12-18跌了多少？",
            "active_case_id": "300308_2026-12-18",
            "offline": True,
            "model_config": {"protocol": proto, "base_url": "https://mock.local/v1", "model": f"mock-{proto}", "api_key": "k"},
        })
        assert r.status_code == 200
        reply = r.json()["reply"]
        assert "99.99%" not in reply
        assert "完全由新闻导致" not in reply
        assert "已拦截" in reply
        assert "-1.31%" in reply

    # 3. Simulated 503 on followup still restores deterministic engine numbers!
    async def _fake_503_stream(cfg, msgs, **kwargs):
        raise RuntimeError("HTTP 503: Service Unavailable")
        yield ""  # pragma: no cover

    monkeypatch.setattr(orchestrator, "chat_stream", _fake_503_stream)
    r503 = client.post("/api/chat", json={
        "message": "怎么理解？",
        "active_case_id": "300308_2026-12-18",
        "offline": True,
        "model_config": {"protocol": "openai", "base_url": "https://mock.local/v1", "model": "mock-gpt", "api_key": "k"},
    })
    assert r503.status_code == 200
    assert "-1.31%" in r503.json()["reply"]
    assert "503" in r503.json()["reply"]


# ---------------------------------------------------------------------------
# Section 3: Event sync with DID, missing control on T, GARCH 1-step, routing, version, self-contained zip
# ---------------------------------------------------------------------------
def test_section3_event_sync_missing_control_garch_routing_and_version(tmp_path):
    root, case = _make_full_project(tmp_path)
    # 1. Version consistency
    client = TestClient(create_app(project_root=root))
    assert client.get("/api/health").json()["version"] == __version__ == "0.13.0"

    # 2. VAR prompt with "格兰杰因果" must NOT trigger DID!
    p_var = orchestrator.parse_user_request("请用 2026-12-18 的 VAR/SVAR 分析沪深300、申万通信与中际旭创的动态冲击传导和格兰杰因果。")
    assert "var" in p_var["tasks"]
    assert "did" not in p_var["tasks"]

    # 3. Price prediction prompt must NOT route to volatility forecast!
    p_price = orchestrator.parse_user_request("请预测中际旭创明天的股价能涨多少？")
    assert p_price["unsupported_task"] == "price_prediction"
    assert "forecast" not in p_price["tasks"]

    # 4. Run DID, then add same_session announcement -> extended/did_report.md & review must sync!
    models.run_causal_event_study(case)
    r_ev = client.post("/api/cases/300308_2026-12-18/events", json={
        "title": "盘中重要合同公告",
        "first_public_at": "2026-12-18 14:05",
        "rerun": True,
    })
    assert r_ev.status_code == 200
    did_json = json.loads((case.extended_dir / "did.json").read_text(encoding="utf-8"))
    assert did_json["same_session_events"] == 1
    assert r_ev.json()["case_data"]["auto_review"]["overall_pass"] is True
    assert r_ev.json()["case_data"]["auto_review"]["review_mode"] == "deterministic_rule_engine"

    # 5. Missing control observation on event day T must stop DID!
    sample = pd.read_parquet(case.sample_path)
    sample.loc[sample["end_date"] == "2026-12-18", "industry_return"] = np.nan
    sample.to_parquet(case.sample_path, index=False)
    did_miss = models.run_causal_event_study(case)
    assert did_miss["did"] is None
    assert any("control_missing_in_event_window" in b for b in did_miss["identification_blockers"])

    # 6. GARCH single-step consistency
    rng = np.random.default_rng(7)
    rets = rng.normal(0, 0.015, 120)
    om, al, be, h_fit = models._fit_garch11_qml(rets)
    assert h_fit == pytest.approx(models._garch11_one_step_var(rets, om, al, be), abs=1e-15)

    # 7. Self-contained replication package contains econ_agent/ source & requirements.txt
    zpath = packaging.build_replication_package(case)
    with zipfile.ZipFile(zpath) as zf:
        names = set(zf.namelist())
        assert "requirements.txt" in names
        assert "pyproject.toml" in names
        assert any(n.startswith("econ_agent/") and n.endswith(".py") for n in names)


def test_chat_resyncs_existing_did_on_new_events_and_bundled_models(tmp_path):
    root, case = _make_full_project(tmp_path)
    client = TestClient(create_app(project_root=root))

    # 1. Run DID via /api/chat
    r_did = client.post("/api/chat", json={
        "message": "请对中际旭创 2026-12-18 运行事件研究与 DID 平行趋势检验",
        "active_case_id": "300308_2026-12-18",
        "offline": True,
    })
    assert r_did.status_code == 200
    assert (case.extended_dir / "did.json").exists()

    # 2. Simulate an after_event announcement added to inputs/events.csv
    ev_df = pd.DataFrame([{
        "event_id": "ev_after_1",
        "title": "盘后公告测试",
        "first_public_at": "2026-12-18 19:36:18",
        "timezone": "Asia/Shanghai",
        "source": "东方财富公告",
        "source_url": "https://example.com/notice",
    }])
    case.events_input_path.parent.mkdir(parents=True, exist_ok=True)
    ev_df.to_csv(case.events_input_path, index=False, encoding="utf-8")

    # 3. Call attribution-only /api/chat (offline) -> existing did.json must auto-resync
    r_attr = client.post("/api/chat", json={
        "message": "中际旭创 2026-12-18 跌了多少？",
        "active_case_id": "300308_2026-12-18",
        "offline": True,
    })
    assert r_attr.status_code == 200
    did_json = json.loads((case.extended_dir / "did.json").read_text(encoding="utf-8"))
    assert did_json["after_event_events"] == 1
    assert r_attr.json()["case_data"]["auto_review"]["overall_pass"] is True
    assert client.get("/api/cases/300308_2026-12-18/figures/decomposition.png").status_code == 200
    rep_md = case.report_path.read_text(encoding="utf-8")
    assert "共 1 条记录，其中当日收盘前可得 0 条" in rep_md

    # 4. Bundled models config CRUD endpoints
    r_empty = client.get("/api/models/bundled")
    assert r_empty.status_code == 200
    assert r_empty.json()["exists"] is False

    r_save = client.post("/api/models/bundled", json={
        "models": [
            {"id": "builtin", "name": "内置", "protocol": "builtin", "model": "builtin"},
            {
                "id": "mdl_ds",
                "name": "DeepSeek 测试",
                "protocol": "openai",
                "base_url": "https://api.deepseek.com/v1",
                "api_key": "sk-test-placeholder",
                "model": "deepseek-chat",
                "temperature": 0.2,
                "extra_headers": {},
            },
        ],
        "active_model_id": "mdl_ds",
    })
    assert r_save.status_code == 200
    assert r_save.json()["count"] == 1
    assert r_save.json()["path"] == "config/bundled_models.json"

    r_get = client.get("/api/models/bundled")
    assert r_get.status_code == 200
    bdata = r_get.json()
    assert bdata["exists"] is True
    assert len(bdata["models"]) == 1
    assert bdata["models"][0]["id"] == "mdl_ds"
    assert bdata["active_model_id"] == "mdl_ds"

    r_del = client.delete("/api/models/bundled")
    assert r_del.status_code == 200
    assert r_del.json()["exists"] is False
    assert client.get("/api/models/bundled").json()["exists"] is False
