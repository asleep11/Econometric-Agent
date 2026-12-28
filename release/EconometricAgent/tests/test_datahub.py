"""Offline tests for the v0.7.1 data hub. No network: adapters are monkeypatched."""
import datetime as dt
import json

import numpy as np
import pandas as pd
import pytest

from econ_agent.datahub import catalog, documents, events, fetchers, hub, http, planner, research
from econ_agent.datahub.catalog import BY_KEY

TODAY = dt.date(2026, 12, 21)


@pytest.fixture(autouse=True)
def _no_net(monkeypatch):
    monkeypatch.setenv("ECON_AGENT_NO_NETWORK", "1")


def daily(start, end, base=1.6, step=0.0):
    d = pd.bdate_range(start, end)
    return pd.DataFrame({"date": d.strftime("%Y-%m-%d"), "value": base + step * np.arange(len(d))})


# ---- planner --------------------------------------------------------------

def test_plan_fed_cgb():
    p = planner.make_plan("2026年12月，美联储降息对中国10年期国债收益率有什么影响？", today=TODAY)
    assert p.variables[0] == "cgb_10y" and "fed_funds_upper" in p.variables
    assert p.event == {"subject": "fed", "year": 2026, "month": 12, "claimed": "cut"}
    assert p.end == "2026-12-21" and p.start <= "2025-11-01"


@pytest.mark.parametrize("q,key", [("5年期国债走势", "cgb_5y"), ("30年期国债", "cgb_30y"), ("美债收益率", "ust_10y")])
def test_plan_tenor(q, key):
    assert planner.make_plan(q, today=TODAY).variables[0] == key


def test_plan_regional_and_docs():
    p = planner.make_plan("广东省工业增加值和经济增长", today=TODAY)
    assert p.region == "广东省" and {"region_iva_yoy", "region_gdp_index"} <= set(p.variables)
    p = planner.make_plan("广州 人工智能 政策文件", today=TODAY)
    assert p.documents and p.locality == "广州" and p.doc_query == "人工智能"


def test_plan_month_without_year_and_future():
    assert planner.make_plan("12月降准了吗", today=TODAY).event["year"] == 2026
    assert planner.make_plan("11月LPR调整了吗", today=TODAY).event["year"] == 2026
    p = planner.make_plan("2027年3月美联储加息对中债影响", today=TODAY)
    assert any("尚未到来" in n for n in p.notes)


def test_plan_ignores_unknown_proposal_keys():
    # v0.7.2: indicators named in the text win; a proposal only fills empty slots and never runs unknown IDs.
    p = planner.make_plan("CPI走势", today=TODAY, proposal_keys=["cn_ppi_yoy", "rm -rf", "region_gdp"])
    assert p.variables == ["cn_cpi_yoy"] and "rm -rf" not in p.variables and "region_gdp" not in p.variables
    p = planner.make_plan("工业品出厂端走势如何", today=TODAY, proposal_keys=["cn_ppi_yoy", "rm -rf", "region_gdp"])
    assert "cn_ppi_yoy" in p.variables and "rm -rf" not in p.variables and "region_gdp" not in p.variables
    assert any("rm -rf" in n for n in p.notes)


# ---- fetch, fallback, snapshots --------------------------------------------

def test_fallback_and_snapshot_immutable(tmp_path, monkeypatch):
    calls = []

    def bad(start, end, **kw):
        calls.append("cgb")
        raise RuntimeError("upstream down")

    def good(start, end, **kw):
        calls.append("em")
        return daily(start, end)

    monkeypatch.setitem(fetchers.REGISTRY, "cgb_curve", bad)
    monkeypatch.setitem(fetchers.REGISTRY, "em_cn_us_yield", good)
    r = hub.fetch_variable("cgb_10y", "2026-01-01", "2026-12-18", project_root=tmp_path)
    assert r.ok and calls == ["cgb", "em"] and "upstream down" in r.manifest_row()["fallback"]
    snap = tmp_path / "snapshots" / r.snapshot_id
    before = (snap / "data.parquet").read_bytes()
    r2 = hub.fetch_variable("cgb_10y", "2026-01-01", "2026-12-18", project_root=tmp_path)
    assert r2.snapshot_id == r.snapshot_id and (snap / "data.parquet").read_bytes() == before
    off = hub.fetch_variable("cgb_10y", "2026-01-01", "2026-12-18", project_root=tmp_path, offline=True)
    assert off.ok and off.snapshot_id == r.snapshot_id


def test_coverage_rejects_short_and_stale(monkeypatch):
    var = BY_KEY["cgb_10y"]
    assert "coverage" in hub.coverage_problem(daily("2026-12-01", "2026-12-05"), var, "2026-01-01", "2026-12-18")
    assert "stale" in hub.coverage_problem(daily("2026-01-01", "2026-10-01"), var, "2026-01-01", "2026-12-18")
    assert hub.coverage_problem(daily("2026-01-01", "2026-12-18"), var, "2026-01-01", "2026-12-18") is None


def test_regional_requires_region(tmp_path):
    r = hub.fetch_variable("region_gdp", "2024-01-01", "2026-12-01", project_root=tmp_path)
    assert not r.ok and r.attempts[0]["reason"] == "region required"


def test_period_labels():
    assert fetchers.period_end("2026年第三季度") == ("2026Q3", "2026-09-30")
    assert fetchers.period_end("2006年第1-2季度") == ("2006Q2", "2006-06-30")
    assert fetchers.period_end("2026年11月份") == ("2026-11", "2026-11-30")
    assert fetchers.period_end("202611") == ("2026-11", "2026-11-30")
    assert fetchers.period_end("2025年") == ("2025", "2025-12-31")
    assert fetchers.period_end("全国") is None


def test_catalog_sources_registered():
    for v in catalog.CATALOG:
        assert v.sources, v.key
        for s in v.sources:
            assert s.fetcher in fetchers.REGISTRY, (v.key, s.fetcher)


# ---- HTTP allowlist ----------------------------------------------------------

@pytest.mark.parametrize("url,ok", [
    ("https://www.gov.cn/zhengce/x.htm", True), ("https://www.gz.gov.cn/a", True),
    ("https://www.federalreserve.gov/x", True), ("https://evilgov.cn/x", False),
    ("https://gov.cn.evil.com/x", False), ("file:///etc/passwd", False), ("ftp://www.gov.cn/", False),
])
def test_allowlist(url, ok):
    assert http.host_allowed(url) is ok


def test_network_kill_switch():
    with pytest.raises(http.HttpBlocked):
        http.get("https://www.gov.cn/")


# ---- events ----------------------------------------------------------------

def _fed_table(monkeypatch, rows):
    frame = pd.DataFrame(rows, columns=["date", "value"])
    res = hub.SeriesResult("fed_funds_upper", "x", "%", "event", None, frame, source="mock")
    monkeypatch.setattr(hub, "fetch_variable", lambda *a, **k: res)


def test_verify_fed_premise_wrong(monkeypatch):
    _fed_table(monkeypatch, [("2026-09-18", 4.0), ("2026-10-30", 4.0), ("2026-12-10", 4.25)])
    out = events.verify_fed(2026, 12, "cut", check_statement=False)
    assert out["status"] == "premise_wrong" and "加息 25 个基点" in out["message"]
    d = out["decisions"][0]
    assert d["meeting_et"] == "2026-12-09" and d["first_cn_session"] == "2026-12-10"
    assert d["release_bj"].startswith("2026-12-10T03:00")


def test_verify_fed_confirmed_no_meeting_future(monkeypatch):
    _fed_table(monkeypatch, [("2026-09-18", 4.0), ("2026-12-10", 4.25)])
    assert events.verify_fed(2026, 12, "hike", check_statement=False)["status"] == "confirmed"
    assert events.verify_fed(2026, 11, "hike", check_statement=False)["status"] == "no_meeting"
    assert events.verify_fed(2099, 1, "cut", check_statement=False)["status"] == "future"


def test_first_session_dst():
    # July: 14:00 EDT = 02:00 Beijing next day
    assert events.first_cn_session("2026-07-29")["release_bj"].startswith("2026-07-30T02:00")


# ---- documents --------------------------------------------------------------

class _Resp:
    def __init__(self, data=None, text=""):
        self._d, self.text, self.status_code, self.url = data, text, 200, "https://www.gov.cn/x"

    def json(self):
        return self._d


def test_central_search_filters_terms(monkeypatch):
    payload = {"searchVO": {"catMap": {"gongwen": {"listVO": [
        {"title": "关于<em>房地产</em>市场的意见", "puborg": "国务院", "pcode": "国发〔2026〕1号", "pubtimeStr": "2026.11.01", "summary": "", "url": "https://www.gov.cn/a"},
        {"title": "体育赛事", "puborg": "国务院办公厅", "pubtimeStr": "2026.12.01", "summary": "无关", "url": "https://www.gov.cn/b"},
    ]}}}}
    monkeypatch.setattr(http, "get", lambda *a, **k: _Resp(payload))
    rows = documents.search_central("房地产", limit=5)
    assert [r["url"] for r in rows] == ["https://www.gov.cn/a"] and rows[0]["title"] == "关于房地产市场的意见"
    assert rows[0]["date"] == "2026-11-01" and rows[0]["doc_number"] == "国发〔2026〕1号"


def test_local_portal_parse(monkeypatch):
    art = {"title": "广州市促进人工智能产业发展方案", "date": 1773792000, "publisher": "广州市人民政府办公厅",
           "document_number": "穗府办函〔2026〕10号", "classify_genre_name": "通知", "classify_theme_name": "科技",
           "url": "https://www.gz.gov.cn/gkmlpt/content/1.html"}
    monkeypatch.setattr(http, "get", lambda *a, **k: _Resp({"articles": [art, dict(art, title="马拉松")]}))
    rows = documents.search_local("广州", "人工智能", pages=1)
    assert len(rows) == 1 and rows[0]["doc_number"] == "穗府办函〔2026〕10号" and rows[0]["date"] == "2026-03-18"


def test_fed_rss_parse(monkeypatch):
    xml = ("<rss><item><title><![CDATA[Federal Reserve issues FOMC statement]]></title>"
           "<link><![CDATA[https://www.federalreserve.gov/newsevents/pressreleases/monetary20261209a.htm]]></link>"
           "<description><![CDATA[x]]></description></item></rss>")
    monkeypatch.setattr(http, "get", lambda *a, **k: _Resp(text=xml))
    rows = documents.fed_press(start="2026-12-01")
    assert rows[0]["date"] == "2026-12-09"


def test_html_to_text_drops_scripts():
    assert http.html_to_text("<p>正文</p><script>alert(1)</script>&nbsp;结束") == "正文\n 结束"


# ---- end to end, offline mocks -------------------------------------------------

def test_research_run_event_window(tmp_path, monkeypatch):
    base = daily("2025-10-01", "2026-12-21", base=1.6, step=-0.0005)
    base.loc[base["date"] == "2026-12-10", "value"] -= 0.05
    after = base["date"] > "2026-12-10"
    base.loc[after, "value"] -= 0.05
    monkeypatch.setitem(fetchers.REGISTRY, "cgb_curve", lambda s, e, **k: base)
    monkeypatch.setitem(fetchers.REGISTRY, "lpr", lambda s, e, **k: pd.DataFrame({"date": pd.date_range(s, e, freq="ME").strftime("%Y-%m-%d"), "value": 3.0}))
    fed = pd.DataFrame({"date": ["2026-09-18", "2026-10-30", "2026-12-10"], "value": [4.0, 4.0, 4.25]})
    monkeypatch.setitem(fetchers.REGISTRY, "ak_dated", lambda s, e, **k: fed)
    monkeypatch.setattr(events, "_statement_check", lambda d: {"ok": False, "reason": "offline"})
    plan = planner.make_plan("2026年12月，美联储降息对中国10年期国债收益率有什么影响？", today=TODAY)
    out = research.run(plan.question, tmp_path, plan=plan)
    res = json.loads((tmp_path / "hub_runs" / out["run_id"] / "results.json").read_text(encoding="utf-8"))
    ew = res["event_window"]["cgb_10y"]
    assert ew["base_date"] == "2026-12-09"
    h1 = ew["horizons"][0]
    assert h1["date"] == "2026-12-10" and h1["change"] == pytest.approx(-5.05, abs=1e-6)
    assert "不是降息" in out["answer"] and "-5.0 bp" in out["answer"] and "不等于因果效应" in out["answer"]
    man = pd.read_csv(tmp_path / "hub_runs" / out["run_id"] / "data_manifest.csv")
    # v0.7.2: LPR is no longer added to a Fed question unless the user asks for it.
    assert set(man["variable"]) == {"cgb_10y", "fed_funds_upper"} and man["snapshot_id"].str.startswith("hub_").all()
    assert (tmp_path / "hub_runs" / out["run_id"] / "figures" / "series.png").exists()


def test_research_all_sources_fail(tmp_path, monkeypatch):
    def boom(*a, **k):
        raise RuntimeError("down")
    for name in list(fetchers.REGISTRY):
        monkeypatch.setitem(fetchers.REGISTRY, name, boom)
    out = research.run("近期CPI走势", tmp_path)
    assert not out["ok"] and "未取得的数据" in out["answer"] and "没有取得任何可用数据" in out["answer"]


# ---- chat wiring ----------------------------------------------------------------

def test_chat_offline_shows_plan(tmp_path):
    from test_auto_ima import client
    r = client(tmp_path).post("/api/chat", json={"message": "2026年12月，美联储降息对中国10年期国债收益率有什么影响？", "offline": True}).json()
    assert r["planning"]["domain"] == "bond" and "数据计划" in r["reply"] and "联网取数" in r["reply"]
    assert not (tmp_path / "hub_runs").exists()


def test_chat_online_runs_hub(tmp_path, monkeypatch):
    from test_auto_ima import client
    from econ_agent.datahub import chat as hub_chat

    def fake_run(message, root, **kw):
        kw["progress"]("fetch", "done", "mock")
        return {"run_id": "hub_x", "answer": "### 数据概览\n\nmock-answer", "ok": True, "results": {}, "status": "complete"}
    monkeypatch.setattr(research, "run", fake_run)
    r = client(tmp_path).post("/api/chat", json={"message": "广东省工业增加值", "offline": False}).json()
    assert r["planning"]["domain"] == "regional" and "mock-answer" in r["reply"]
    assert any(s["stage"] == "hub_fetch" for s in r["stages"])


def test_hub_figure_route_rejects_traversal(tmp_path):
    from test_auto_ima import client
    c = client(tmp_path)
    assert c.get("/api/hub/..%2F..%2Fsecret/figure").status_code == 404
    assert c.get("/api/hub/case_1/figure").status_code == 404
    assert c.get("/api/hub/catalog?q=国债").json()["variables"]
