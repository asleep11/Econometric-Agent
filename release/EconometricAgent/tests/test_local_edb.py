"""Local engine can fetch an iFinD EDB indicator the user supplies, and says so when it cannot."""
import asyncio

import pandas as pd
import pytest

from econ_agent.agent import agent_chat as _agent_chat
from econ_agent.datahub import ifind, research
from econ_agent.datahub.planner import make_plan, parse_edb

Q = "用 ifind_edb:G009035746 取再贷款余额对 Shibor 的影响"
T = __import__("datetime").date(2026, 12, 23)


@pytest.fixture(autouse=True)
def agent_disabled(monkeypatch):
    """The built-in engine is the path under test; a configured model routes to the research agent."""
    monkeypatch.setattr(_agent_chat, "use_agent", lambda *a, **k: False)
    monkeypatch.setenv("ECON_AGENT_NO_NETWORK", "1")


@pytest.fixture
def edb(monkeypatch):
    """Monthly balances plus a daily Shibor, no network."""
    from econ_agent.datahub import fetchers

    balances = pd.DataFrame({"date": pd.date_range("2024-01-31", "2026-12-31", freq="ME").strftime("%Y-%m-%d"),
                             "value": [100.0 + 5 * i for i in range(36)]})
    shibor = pd.DataFrame({"date": pd.bdate_range("2024-01-01", "2026-12-23").strftime("%Y-%m-%d"), "value": 1.4})
    calls = []

    def fake_edb(start, end, indicator):
        calls.append((indicator, start, end))
        return balances[(balances.date >= start) * (balances.date <= end)].reset_index(drop=True)

    monkeypatch.setitem(fetchers.REGISTRY, "ifind_edb", fake_edb)
    monkeypatch.setitem(fetchers.REGISTRY, "shibor",
                        lambda s, e, **k: shibor[(shibor.date >= s) * (shibor.date <= e)].reset_index(drop=True))
    return calls


# ---- reading the ID out of the question -------------------------------------

def test_prefix_form_is_always_accepted():
    assert parse_edb("ifind_edb:G009035746") == ["G009035746"]
    assert parse_edb("ifind_edb：g009035746") == ["G009035746"]      # full-width colon, lower case


def test_bare_id_needs_the_source_named():
    assert parse_edb("iFinD 指标 G009035746") == ["G009035746"]
    assert parse_edb("G009035746") == []                              # no source word: not an indicator


def test_a_stock_code_is_never_read_as_an_indicator():
    assert parse_edb("中际旭创 300308 跌了多少") == []
    assert parse_edb("iFinD 300308") == []                             # 6 digits is too short for a bare ID


def test_ids_are_deduplicated_and_capped():
    q = "ifind_edb:G009035746 ifind_edb:G009035746 " + " ".join(f"ifind_edb:G00903574{i}" for i in range(6))
    ids = parse_edb(q)
    assert len(ids) == 4 and ids[0] == "G009035746"


def test_plan_carries_the_id_and_stays_executable():
    p = make_plan(Q, today=T)
    assert p.edb == ["G009035746"] and p.required_variables == ["shibor_3m"] and p.executable
    assert "iFinD EDB G009035746" in __import__("econ_agent.datahub.planner", fromlist=["describe"]).describe(p)


def test_plan_without_an_id_is_unchanged():
    p = make_plan("股东增持再贷款对流动性的影响", today=T)
    assert p.edb == [] and not p.variables and not p.executable


def test_client_context_cannot_inject_anything_but_an_id_shape():
    from econ_agent.datahub.chat import _sanitize_context

    out = _sanitize_context({"edb": ["G009035746", "os.system", "../../etc/passwd", 123]})
    assert out["edb"] == ["G009035746"]


# ---- fetching ---------------------------------------------------------------

def test_connected_fetch_is_complete_and_never_snapshotted(edb, tmp_path):
    plan = make_plan(Q, today=T)
    with ifind.use(ifind.Session("rt-not-used")):
        out = research.run(Q, tmp_path, offline=False, plan=plan)
    assert out["status"] == "complete"
    assert edb and edb[0][0] == "G009035746"
    series = out["results"]["series"]
    assert series["ifind_edb:G009035746"]["source"] == "同花顺 iFinD EDB"
    assert series["ifind_edb:G009035746"]["snapshot_id"] == ""
    # Shibor is a free source and is snapshotted; the licensed indicator must not be.
    metas = list((tmp_path / "snapshots").glob("hub_*/meta.json")) if (tmp_path / "snapshots").exists() else []
    assert metas and all("ifind" not in m.read_text(encoding="utf-8").lower() for m in metas)
    assert "本程序没有核实过" in out["answer"] and "不写入共享快照" in out["answer"]


def test_not_connected_reports_the_gap_and_keeps_the_other_series(edb, tmp_path):
    plan = make_plan(Q, today=T)
    out = research.run(Q, tmp_path, offline=False, plan=plan)
    assert out["status"] == "partial"
    assert "需要先在网页上连接 iFinD 账户" in out["answer"]
    assert "Shibor 3个月" in out["answer"] and not edb


def test_offline_never_calls_ifind(edb, tmp_path):
    plan = make_plan(Q, today=T)
    with ifind.use(ifind.Session("rt-not-used")):
        out = research.run(Q, tmp_path, offline=True, plan=plan)
    assert not edb and "离线模式不能从 iFinD 取数" in out["answer"]


def test_edb_change_is_never_reported_in_basis_points(edb, tmp_path):
    """The unit of an EDB indicator is unknown, so a rate-style bp reading would be invented."""
    plan = make_plan("2026年12月 ifind_edb:G009035746", today=T)
    with ifind.use(ifind.Session("rt-not-used")):
        out = research.run("q", tmp_path, offline=False, plan=plan)
    ew = out["results"]["event_window"].get("ifind_edb:G009035746")
    assert ew is None or ew["unit"] == "%"
    assert "个基点" not in out["answer"].split("iFinD EDB 指标的单位")[0]


def test_frequency_is_inferred_from_the_data(edb, tmp_path):
    plan = make_plan("ifind_edb:G009035746", today=T)
    with ifind.use(ifind.Session("rt-not-used")):
        out = research.run("q", tmp_path, offline=False, plan=plan)
    assert out["results"]["series"]["ifind_edb:G009035746"]["frequency"] == "monthly"


def test_empty_window_is_a_gap_not_a_crash(edb, tmp_path, monkeypatch):
    from econ_agent.datahub import fetchers
    monkeypatch.setitem(fetchers.REGISTRY, "ifind_edb", lambda s, e, indicator: pd.DataFrame(columns=["date", "value"]))
    plan = make_plan("ifind_edb:G009035746", today=T)
    with ifind.use(ifind.Session("rt-not-used")):
        out = research.run("q", tmp_path, offline=False, plan=plan)
    assert out["status"] == "unavailable" and "该区间没有返回数据" in out["answer"]


# ---- through the real endpoint ---------------------------------------------

def test_endpoint_uses_the_callers_session(edb, tmp_path, monkeypatch):
    """The session travels in the caller's cookie; a request without it must not reach iFinD."""
    from test_auto_ima import client
    from test_ifind_and_factors import SECRET, fake_post

    monkeypatch.delenv("ECON_AGENT_NO_NETWORK", raising=False)
    monkeypatch.setattr(ifind, "_post", fake_post([]))
    monkeypatch.setattr(ifind.Session, "edb",
                        lambda self, indicator, start, end: edb.append((indicator, start, end)) or
                        pd.DataFrame({"date": pd.date_range("2024-01-31", "2026-12-31", freq="ME").strftime("%Y-%m-%d"),
                                      "value": [100.0 + 5 * i for i in range(36)]}))
    c = client(tmp_path)
    origin = {"origin": "http://127.0.0.1:8765"}
    body = {"message": Q, "mode": "expert", "offline": False, "conversation_id": "edb1"}

    r = c.post("/api/chat", json=body).json()
    assert r["result"] == "partial" and "连接 iFinD 账户" in r["reply"] and not edb

    assert c.post("/api/ifind/connect", json={"refresh_token": SECRET}, headers=origin).json() == {"connected": True}
    r = c.post("/api/chat", json=body, headers=origin).json()
    assert r["result"] == "complete" and edb and edb[0][0] == "G009035746"
    assert "iFinD EDB G009035746" in r["reply"]


def test_vague_module_yields_once_an_id_is_given(edb):
    from econ_agent.agent import vague

    assert vague.is_vague(make_plan(Q, today=T), "other") is False
    assert vague.is_vague(make_plan("股东增持再贷款对流动性的影响", today=T), "other") is True
