import json

import pandas as pd
import pytest
from starlette.testclient import TestClient

from econ_agent.datahub import cn_extra, fetchers, hub, ifind
from econ_agent.datahub.catalog import BY_KEY
from econ_agent.datahub.planner import make_plan
from econ_agent.server import create_app

SECRET = "rt-SECRET-123"


class Resp:
    def __init__(self, body):
        self.body = body
        self.status_code = 200

    def json(self):
        return self.body


def _bdays():
    d = pd.bdate_range("2026-01-05", "2026-01-30").strftime("%Y-%m-%d")
    return pd.DataFrame({"date": d, "value": 1.0})


def fake_post(calls):
    def post(url, headers=None, json=None, timeout=None):
        calls.append((url, headers, json))
        if url.endswith("get_access_token"):
            if headers["refresh_token"] != SECRET:
                return Resp({"errorcode": -1301, "errmsg": "bad " + headers["refresh_token"]})
            return Resp({"errorcode": 0, "data": {"access_token": "at-1"}})
        if url.endswith("cmd_history_quotation"):
            return Resp({"errorcode": 0, "tables": [{"thscode": json["codes"], "time": ["2026-01-05", "2026-01-06"],
                                                     "table": {"close": [10.0, 11.0]}}]})
        return Resp({"errorcode": 0, "tables": [{"id": [json["indicators"]], "time": ["2025-12-31"], "value": [5.0]}]})
    return post


@pytest.fixture
def calls(monkeypatch):
    out = []
    monkeypatch.delenv("ECON_AGENT_NO_NETWORK", raising=False)
    monkeypatch.setattr(ifind, "_post", fake_post(out))
    return out


def test_client_history_and_edb(calls):
    s = ifind.Session(SECRET)
    assert list(s.history("801080.SL", "2026-01-01", "2026-01-31").value) == [10.0, 11.0]
    assert list(s.edb("G009035746", "2025-01-01", "2025-12-31").value) == [5.0]
    assert sum(u.endswith("get_access_token") for u, *_ in calls) == 1


def test_errors_never_contain_the_token(calls):
    with pytest.raises(ifind.IFindError) as e:
        ifind.Session("wrong-token-xyz").connect()
    assert "wrong-token-xyz" not in str(e.value)
    assert "wrong-token-xyz" not in repr(ifind.Session("wrong-token-xyz"))


def test_web_connect_status_disconnect(calls, tmp_path):
    c = TestClient(create_app(project_root=tmp_path), base_url="http://127.0.0.1:8765", client=("127.0.0.1", 5000))
    ok = {"origin": "http://127.0.0.1:8765"}
    assert c.get("/api/ifind/status").json() == {"connected": False}
    r = c.post("/api/ifind/connect", json={"refresh_token": SECRET}, headers=ok)
    assert r.json() == {"connected": True} and SECRET not in r.text
    assert "httponly" in r.headers["set-cookie"].lower() and SECRET not in r.headers["set-cookie"]
    assert c.get("/api/ifind/status").json() == {"connected": True}
    other = TestClient(c.app, base_url="http://127.0.0.1:8765", client=("127.0.0.1", 5001))
    assert other.get("/api/ifind/status").json() == {"connected": False}
    assert c.post("/api/ifind/disconnect", headers=ok).json() == {"connected": False}
    assert c.get("/api/ifind/status").json() == {"connected": False}


def test_web_connect_rejects_foreign_origin(calls, tmp_path):
    c = TestClient(create_app(project_root=tmp_path), base_url="http://127.0.0.1:8765", client=("127.0.0.1", 5000))
    r = c.post("/api/ifind/connect", json={"refresh_token": SECRET}, headers={"origin": "https://evil.example"})
    assert r.status_code == 403 and not calls
    pre = c.options("/api/chat", headers={"origin": "https://evil.example", "access-control-request-method": "POST"})
    assert "access-control-allow-origin" not in pre.headers


def test_connected_user_gets_ifind_first_and_no_shared_snapshot(calls, tmp_path, monkeypatch):
    with ifind.use(ifind.Session(SECRET)):
        monkeypatch.setattr(ifind.Session, "history", lambda *a: _bdays())
        r = hub.fetch_variable("sw_801080", "2026-01-05", "2026-01-30", project_root=tmp_path)
    assert r.ok and "iFinD" in r.source and not r.snapshot_id
    assert not (tmp_path / "snapshots").exists()


def test_not_connected_uses_free_source(tmp_path, monkeypatch):
    frame = _bdays()
    monkeypatch.setitem(fetchers.REGISTRY, "sw_index", lambda *a, **k: frame)
    r = hub.fetch_variable("sw_801080", "2026-01-05", "2026-01-30", project_root=tmp_path)
    assert r.ok and "申万" in r.source and not any("iFinD" in a["source"] for a in r.attempts)


def test_atm_iv_takes_near_month_delta_half_call_and_put():
    rows = [("510300C2601M04000", 0.52, 0.20), ("510300P2601M04000", -0.48, 0.22),
            ("510300C2601M04500", 0.05, 0.90), ("510300C2602M04000", 0.50, 0.50),
            ("510300P2602M04000", -0.50, 0.50),
            ("510050C2601M02800", 0.50, 0.99)]
    df = pd.DataFrame(rows, columns=["合约交易代码", "Delta", "隐含波动率"])
    assert cn_extra.atm_iv(df, "510300", "2026-01-05") == pytest.approx(21.0)
    # inside the last week before expiry (4th Wednesday, 2026-01-28) roll to next month
    assert cn_extra.atm_iv(df, "510300", "2026-01-26") == pytest.approx(50.0)


def test_option_series_is_limited_to_recent_window(monkeypatch, tmp_path):
    seen = {}

    def fake(start, end, **kw):
        seen["start"] = start
        d = pd.bdate_range(start, end).strftime("%Y-%m-%d")
        return pd.DataFrame({"date": d, "value": 20.0})

    monkeypatch.setitem(fetchers.REGISTRY, "sse_atm_iv", fake)
    r = hub.fetch_variable("iv_300etf", "2023-01-01", "2026-01-30", project_root=tmp_path)
    assert r.ok and seen["start"] >= "2025-10-01" and any("仅取" in w for w in r.warnings)


def test_long_short_nav():
    d = ["2026-01-05", "2026-01-06"]
    nav = cn_extra.spread_nav(pd.DataFrame({"date": d, "value": [100, 110]}),
                              pd.DataFrame({"date": d, "value": [100, 105]}))
    assert list(nav.value) == pytest.approx([100.0, 105.0])


def test_industry_momentum_uses_only_past_information():
    dates = pd.bdate_range("2024-01-01", "2025-06-30")
    px = pd.DataFrame({c: (1 + g) ** pd.RangeIndex(len(dates)) for c, g in
                       zip("abcde", (0.003, 0.001, 0.0, -0.001, -0.003))}, index=dates)
    nav = cn_extra.momentum_nav(px)
    shocked = px.copy()
    shocked.iloc[-1] *= [0.5, 1, 1, 1, 2]
    after = cn_extra.momentum_nav(shocked)
    pd.testing.assert_series_equal(nav.iloc[:-1], after.iloc[:-1])
    assert after.iloc[-1] < after.iloc[-2] and nav.iloc[-1] > nav.iloc[0]


@pytest.mark.parametrize("q,key", [
    ("申万电子指数近期走势", "sw_801080"), ("300ETF期权隐含波动率走势", "iv_300etf"),
    ("A股规模因子最近表现", "factor_smb"), ("A股价值因子走势", "factor_hml"),
    ("行业动量因子走势", "factor_indmom"), ("武汉的GDP是多少", "city_gdp"),
])
def test_planner_maps_questions(q, key):
    p = make_plan(q)
    assert key in p.variables and key in BY_KEY
    if key == "city_gdp":
        assert p.region == "武汉"


def test_province_questions_unchanged():
    assert "region_gdp" in make_plan("广东省GDP").variables


def test_agent_can_load_any_edb_indicator_only_when_connected(calls, tmp_path):
    from econ_agent.agent.tools import ToolError, Toolbox

    box = Toolbox(tmp_path, tmp_path / "run", offline=False)
    with pytest.raises(ToolError, match="连接 iFinD"):
        box.t_get_series("ifind_edb:G009035746", "2025-01-01", "2025-12-31")
    with ifind.use(ifind.Session(SECRET)):
        out = box.t_get_series("ifind_edb:G009035746", "2025-01-01", "2025-12-31")
    assert "G009035746" in json.dumps(out, ensure_ascii=False)


def test_factor_question_does_not_add_csi300():
    assert make_plan("A股规模因子最近表现").variables == ["factor_smb"]


def test_uncovered_city_is_a_gap_not_national_data():
    plan = make_plan("苏州的GDP是多少")
    assert not plan.variables and "iFinD" in " ".join(plan.missing)


def test_iv_question_is_not_treated_as_a_stock(tmp_path, monkeypatch):
    frame = _bdays()
    monkeypatch.setitem(fetchers.REGISTRY, "sse_atm_iv", lambda *a, **k: frame)
    c = TestClient(create_app(project_root=tmp_path))
    out = c.post("/api/chat", json={"message": "2026年1月300ETF期权隐含波动率走势", "offline": False}).json()
    assert "隐含波动率" in out["reply"] and "确认标的" not in out["reply"]


def test_chat_request_uses_the_callers_ifind_session(calls, tmp_path, monkeypatch):
    frame = _bdays()
    monkeypatch.setattr(ifind.Session, "history", lambda *a: frame)
    monkeypatch.setitem(fetchers.REGISTRY, "sw_index", lambda *a, **k: (_ for _ in ()).throw(RuntimeError("free")))
    c = TestClient(create_app(project_root=tmp_path), base_url="http://127.0.0.1:8765", client=("127.0.0.1", 5000))
    origin = {"origin": "http://127.0.0.1:8765"}
    c.post("/api/ifind/connect", json={"refresh_token": SECRET}, headers=origin)
    out = c.post("/api/chat", headers=origin, json={"message": "2026年1月申万钢铁指数", "offline": False, "mode": "expert"}).json()
    files = list((tmp_path / "hub_runs").rglob("data_manifest.csv"))
    assert files and "iFinD" in files[0].read_text(encoding="utf-8-sig"), out.get("reply")
    assert not any(SECRET in f.read_text(encoding="utf-8", errors="ignore") for f in tmp_path.rglob("*") if f.is_file())
