"""v0.7.2 cases 12–14: completeness is judged per task; snapshots must cover the window; no unit mix-ups."""
import datetime as dt
import json

import numpy as np
import pandas as pd
import pytest

from econ_agent.datahub import catalog, events, fetchers, hub, planner, research

T = dt.date(2026, 12, 22)


@pytest.fixture(autouse=True)
def _no_net(monkeypatch):
    monkeypatch.setenv("ECON_AGENT_NO_NETWORK", "1")
    monkeypatch.setattr(events, "_statement_check", lambda d: {"ok": False, "reason": "offline"})


def daily(start, end, base=1.6):
    d = pd.bdate_range(start, end)
    return pd.DataFrame({"date": d.strftime("%Y-%m-%d"), "value": base + 0.0 * np.arange(len(d))})


FED = pd.DataFrame({"date": ["2026-09-18", "2026-10-30", "2026-12-10"], "value": [4.0, 4.0, 4.25]})


def _plan():
    return planner.make_plan("2026年12月美联储降息对中国10年期国债收益率的影响", today=T)


# 12a: event verified, bond series empty -> unavailable, no claim of impact
def test_event_only_is_not_complete(tmp_path, monkeypatch):
    monkeypatch.setitem(fetchers.REGISTRY, "ak_dated", lambda s, e, **k: FED)
    monkeypatch.setitem(fetchers.REGISTRY, "cgb_curve", lambda s, e, **k: pd.DataFrame(columns=["date", "value"]))
    monkeypatch.setitem(fetchers.REGISTRY, "em_cn_us_yield", lambda s, e, **k: (_ for _ in ()).throw(RuntimeError("down")))
    out = research.run("q", tmp_path, plan=_plan())
    assert out["status"] == "unavailable" and not out["ok"]
    assert "核心数据没有取到" in out["answer"] and "中国10年期国债收益率：未取得数据" in out["answer"]
    assert "事件窗口变化" not in out["answer"]


# 12b: only day +1 exists -> partial, +5 reported as missing, never zero-filled
def test_short_window_is_partial(tmp_path, monkeypatch):
    s = daily("2025-10-01", "2026-12-10")
    monkeypatch.setitem(fetchers.REGISTRY, "ak_dated", lambda a, b, **k: FED)
    monkeypatch.setitem(fetchers.REGISTRY, "cgb_curve", lambda a, b, **k: s)
    p = _plan()
    p.end = "2026-12-10"
    out = research.run("q", tmp_path, plan=p)
    ew = out["results"]["event_window"]["cgb_10y"]
    h5 = [h for h in ew["horizons"] if h["h"] == 5][0]
    assert out["status"] == "partial" and h5 == {"h": 5, "available": False}
    assert "第 5 个交易日的数据尚未出现" in out["answer"] and "尚无数据" in out["answer"]
    assert "基本不变" in out["answer"]


def test_premise_wrong_in_headline(tmp_path, monkeypatch):
    s = daily("2025-10-01", "2026-12-22")
    s.loc[s["date"] >= "2026-12-10", "value"] += 0.05
    monkeypatch.setitem(fetchers.REGISTRY, "ak_dated", lambda a, b, **k: FED)
    monkeypatch.setitem(fetchers.REGISTRY, "cgb_curve", lambda a, b, **k: s)
    out = research.run("q", tmp_path, plan=_plan())
    head = out["answer"].split("\n\n")[0]
    assert head.startswith("**结论**") and "不是降息" in head and "上升 5.0 个基点" in head
    assert out["status"] == "complete"
    calls = out["results"]["tool_calls"]
    assert calls[0]["tool"] == "verify_fed" and {c.get("key") for c in calls[1:]} == {"cgb_10y", "fed_funds_upper"}


def test_no_meeting_month(tmp_path, monkeypatch):
    monkeypatch.setitem(fetchers.REGISTRY, "ak_dated", lambda a, b, **k: FED)
    monkeypatch.setitem(fetchers.REGISTRY, "cgb_curve", lambda a, b, **k: daily("2025-09-01", "2026-11-28"))
    p = planner.make_plan("2026年11月美联储降息对中国10年期国债的影响", today=T)
    out = research.run("q", tmp_path, plan=p)
    assert out["results"]["event"]["status"] == "no_meeting" and "没有美联储利率决议记录" in out["answer"]
    assert out["status"] == "partial"
    assert out["plan"].end == "2026-11-30"


# 13: offline snapshot from another period must not answer
def test_offline_snapshot_must_cover_window(tmp_path, monkeypatch):
    monkeypatch.setitem(fetchers.REGISTRY, "cgb_curve", lambda a, b, **k: daily("2025-01-01", "2025-12-31"))
    r = hub.fetch_variable("cgb_10y", "2025-01-01", "2025-12-31", project_root=tmp_path)
    assert r.ok
    off = hub.fetch_variable("cgb_10y", "2024-01-01", "2024-12-31", project_root=tmp_path, offline=True)
    assert not off.ok and "不覆盖" in off.attempts[0]["reason"] and "2025-01-01" in off.attempts[0]["reason"]
    sub = hub.fetch_variable("cgb_10y", "2025-03-01", "2025-06-30", project_root=tmp_path, offline=True)
    assert sub.ok and sub.frame["date"].min() >= "2025-03-01" and sub.frame["date"].max() <= "2025-06-30"


def test_offline_snapshot_unit_mismatch_ignored(tmp_path, monkeypatch):
    monkeypatch.setitem(fetchers.REGISTRY, "cgb_curve", lambda a, b, **k: daily("2025-01-01", "2025-12-31"))
    r = hub.fetch_variable("cgb_10y", "2025-01-01", "2025-12-31", project_root=tmp_path)
    meta_p = tmp_path / "snapshots" / r.snapshot_id / "meta.json"
    m = json.loads(meta_p.read_text(encoding="utf-8"))
    m["unit"] = "bp"
    meta_p.write_text(json.dumps(m), encoding="utf-8")
    assert not hub.fetch_variable("cgb_10y", "2025-01-01", "2025-12-31", project_root=tmp_path, offline=True).ok


# 14: CPI index level never shown as a year-on-year percentage
def test_us_cpi_has_no_index_fallback(monkeypatch):
    v = catalog.BY_KEY["us_cpi_yoy"]
    assert all(s.params.get("series") != "CPIAUCSL" for s in v.sources)
    monkeypatch.setitem(fetchers.REGISTRY, "ak_dated", lambda a, b, **k: (_ for _ in ()).throw(RuntimeError("down")))
    hit = []
    monkeypatch.setitem(fetchers.REGISTRY, "fred", lambda a, b, **k: hit.append(1) or pd.DataFrame(
        {"date": ["2025-11-01", "2026-11-01"], "value": [100.0, 103.0]}))
    r = hub.fetch_variable("us_cpi_yoy", "2024-01-01", "2026-12-01")
    assert not r.ok and not hit


def test_bp_wording():
    assert research._bp_words(5.0) == "上升 5.0 个基点"
    assert research._bp_words(-1.24) == "下降 1.2 个基点"
    assert research._bp_words(0.01).startswith("基本不变")
