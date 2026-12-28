"""Tests for the expert-mode alignment changes (policy facts, spread variables,
event_window inference, evidence tags, conclusion grade, mechanism library)."""
import json
from pathlib import Path

import numpy as np
import pandas as pd
from scipy import stats

from econ_agent.agent import study
from econ_agent.agent.research_agent import ensure_grade, evidence_check, grade_of
from econ_agent.agent.tools import Series, Toolbox
from econ_agent.agent.variables import build_variable

ROOT = Path(__file__).resolve().parents[1]


def _tb(tmp_path):
    tb = Toolbox(tmp_path, tmp_path / "run", offline=True)
    tb.run_dir.mkdir(parents=True, exist_ok=True)
    return tb


def _ohlcv(n=140, seed=3, amt_scale=2e6):
    rng = np.random.default_rng(seed)
    dates = pd.bdate_range("2025-01-02", periods=n).strftime("%Y-%m-%d")
    close = 100.0 * np.exp(np.cumsum(rng.normal(0.0, 0.015, n)))
    high, low = close * 1.03, close * 0.97
    vol = rng.uniform(1e6, 3e6, n)
    return pd.DataFrame({
        "date": dates, "value": close, "high": high, "low": low,
        "volume": vol, "amount": close * amt_scale, "turnover": rng.uniform(0.5, 3.0, n),
    })


# ---- step 1: policy facts -------------------------------------------------------

def test_policy_facts_timeline_and_scopes(tmp_path):
    tb = _tb(tmp_path)
    out = tb.run("policy_facts", {"topic": "股票回购增持再贷款"})
    assert out["ok"] is True
    facts = out["facts"]
    dates = [f["date"] for f in facts]
    assert dates == sorted(dates)
    assert len(facts) >= 6
    assert dates[0] == "2024-09-24" and facts[0]["is_first_announcement"] is True
    launch = [f for f in facts if f["is_launch"]]
    assert len(launch) == 1 and launch[0]["date"] == "2024-10-18"
    assert "1.75%" in launch[0]["params"]["再贷款利率"]
    # every fact carries a resolvable source
    assert all(f["source"]["url"].startswith("http") for f in facts)
    # 2026 changes are present (the case-01 answer missed them)
    assert "2026-01-19" in dates and "2026-11-04" in dates
    # scale stats keep their scope; 公告上限 / 签约 / 发放 are not merged
    scopes = {s["scope"] for s in out["stats"]}
    assert {"announce_cap", "signed", "signed_and_disbursed"} <= scopes
    assert any("4400" in s["value"] for s in out["stats"])
    # date filter
    later = tb.run("policy_facts", {"topic": "回购增持再贷款", "start": "2025-01-01"})
    assert all(f["date"] >= "2025-01-01" for f in later["facts"])


def test_policy_facts_unknown_topic_is_explicit_error(tmp_path):
    tb = _tb(tmp_path)
    out = tb.run("policy_facts", {"topic": "不存在的政策工具"})
    assert out["ok"] is False
    assert "未收录" in out["error"]


# ---- step 2: variables -----------------------------------------------------------

def test_amihud_nonzero_and_auto_scaled():
    out, meta = build_variable(_ohlcv(), "amihud_illiq", window=20)
    assert meta["scale_applied"] == 1e8 and meta["degraded"] is False
    assert out["value"].abs().max() > 1e-4
    # index-magnitude turnover: 1e12 scaling keeps the series readable instead of all zeros
    out2, meta2 = build_variable(_ohlcv(amt_scale=1e9), "amihud_illiq", window=20)
    assert meta2["scale_applied"] == 1e12
    assert out2["value"].abs().max() > 1e-4
    assert meta2["unit"] == "×1e-12"


def test_amihud_missing_fields_raises_with_diagnostic():
    f = _ohlcv().drop(columns=["amount", "volume"])
    try:
        build_variable(f, "amihud_illiq", window=20)
        raise AssertionError("expected ValueError")
    except ValueError as exc:
        assert "成交额" in str(exc)


def test_spread_estimators_exist_and_range_is_volatility():
    f = _ohlcv()
    cs, m_cs = build_variable(f, "cs_spread", window=20)
    ar, m_ar = build_variable(f, "ar_spread", window=20)
    rv, m_rv = build_variable(f, "hl_spread_proxy", window=20)
    assert m_cs["is_spread"] is True and m_ar["is_spread"] is True
    assert 0 < cs["value"].mean() < 30 and 0 < ar["value"].mean() < 30
    # the old range proxy is labelled a volatility proxy, not a spread
    assert m_rv["is_spread"] is False and "不是价差" in " ".join(m_rv["caveats"])
    assert "波动代理" in m_rv["label"]


def test_zero_return_days_counts_flat_days():
    f = _ohlcv(n=60)
    f.loc[f.index[::3], "value"] = f["value"].shift(1).loc[f.index[::3]]
    z, meta = build_variable(f, "zero_return_days", window=20)
    assert z["value"].mean() > 0 and meta["unit"] == "%"


# ---- step 3: event_window --------------------------------------------------------

def _ar_series(n=400, shift_at=300, shift=3.0, rho=0.9, seed=11):
    rng = np.random.default_rng(seed)
    y = np.empty(n)
    y[0] = 100.0
    for i in range(1, n):
        y[i] = 100.0 + rho * (y[i - 1] - 100.0) + rng.normal(0, 0.5)
    y[shift_at:] += shift
    dates = pd.bdate_range("2024-01-02", periods=n).strftime("%Y-%m-%d")
    return pd.DataFrame({"date": dates, "value": y}), dates[shift_at]


def test_event_window_reports_nw_and_effective_n(tmp_path):
    tb = _tb(tmp_path)
    frame, ev = _ar_series()
    h = tb._new_handle(Series("", "模拟序列", "点", "daily", "mock", frame))
    out = tb.run("event_window", {"series": h, "event_dates": [ev], "pre": 20, "post": 20, "window": 20})
    assert out["ok"] is True
    assert out["effective_n"] == out["n_obs"] // 20
    assert out["t_nw"] is not None and out["p_block"] is not None
    assert not any(k.startswith("t_welch") or k == "t_naive" for k in out)
    assert "未报告独立样本" in out["inference_note"]
    # NW t must be smaller in magnitude than the naive independent-samples t on a persistent series
    y = frame["value"].to_numpy()
    pos = list(frame["date"]).index(ev)
    a, b = y[pos - 20:pos], y[pos:pos + 20]
    naive_t = (b.mean() - a.mean()) / np.sqrt(a.var(ddof=1) / 20 + b.var(ddof=1) / 20)
    assert abs(out["t_nw"]) < abs(naive_t)
    assert out["diff_post_minus_pre"] == out["post_mean"] - out["pre_mean"] or abs(out["diff_post_minus_pre"]) > 0
    assert out["placebo"] is not None


def test_event_window_benchmark_residualises(tmp_path):
    tb = _tb(tmp_path)
    frame, ev = _ar_series()
    h = tb._new_handle(Series("", "模拟序列", "点", "daily", "mock", frame))
    bframe = frame.copy()
    bframe["value"] = bframe["value"] * 1.01
    hb = tb._new_handle(Series("", "基准", "点", "daily", "mock", bframe))
    out = tb.run("event_window", {"series": h, "event_dates": [ev], "pre": 20, "post": 20, "benchmark": hb})
    assert out["ok"] is True
    assert out["residualised_on"]["benchmark"] == "基准"


def test_event_window_and_event_study_return_figures(tmp_path):
    tb = _tb(tmp_path)
    frame, ev = _ar_series()
    h = tb._new_handle(Series("", "模拟序列", "点", "daily", "mock", frame))
    out = tb.run("event_window", {"series": h, "event_dates": [ev], "pre": 20, "post": 20,
                                  "benchmark": h, "alt_windows": [10, 40]})
    assert out["ok"] is True
    assert out["figure"] in tb.figures and (tb.run_dir / "figures" / f"{out['figure']}.png").stat().st_size > 5000
    assert out["robustness_figure"] in tb.figures
    assert {r["pre"] for r in out["robustness"]} == {10, 40}
    assert all({"diff", "t_nw", "p_block", "effective_n"} <= set(r) for r in out["robustness"])
    es = tb.run("event_study", {"outcome": h, "event_dates": [ev], "horizons": [-10, 1, 5, 10]})
    assert es["ok"] is True and es["figure"] in tb.figures
    assert (tb.run_dir / "figures" / f"{es['figure']}.png").stat().st_size > 5000
    assert [x["h"] for x in es["horizons"]] == [-10, 1, 5, 10]


def test_event_window_warns_on_overlapping_events(tmp_path):
    tb = _tb(tmp_path)
    frame, ev = _ar_series()
    dates = list(frame["date"])
    pos = dates.index(ev)
    h = tb._new_handle(Series("", "模拟序列", "点", "daily", "mock", frame))
    out = tb.run("event_window", {"series": h, "event_dates": [ev, dates[pos + 5]], "pre": 20, "post": 20})
    assert out["ok"] is True
    assert any("重叠" in w for w in out["warnings"])


def test_event_window_rejects_short_sample(tmp_path):
    tb = _tb(tmp_path)
    frame, ev = _ar_series()
    h = tb._new_handle(Series("", "模拟序列", "点", "daily", "mock", frame))
    out = tb.run("event_window", {"series": h, "event_dates": ["2030-01-01"], "pre": 20, "post": 20})
    assert out["ok"] is False and "窗口" in out["error"]


def test_policy_loans_reports_gap_until_table_installed(tmp_path):
    tb = _tb(tmp_path)
    out = tb.run("policy_loans", {})
    assert out["ok"] is True and out["installed"] is False
    assert "policy_loans.csv" in out["note"] and "first_treat" in out["note"]
    # once the table exists the summary is computed from it
    snap = tmp_path / "snapshots"
    snap.mkdir(parents=True, exist_ok=True)
    pd.DataFrame({
        "firm_id": ["000001.SZ", "600000.SH", "000001.SZ"],
        "announce_date": ["2024-10-22", "2024-11-05", "2025-03-10"],
        "type": ["回购", "增持", "回购"],
        "amount_cap_yi": [1.0, 2.5, 0.5],
        "bank": ["A", "B", "A"],
        "disburse_date": ["", "", "2025-04-01"],
    }).to_csv(snap / "policy_loans.csv", index=False, encoding="utf-8-sig")
    out2 = tb.run("policy_loans", {})
    assert out2["installed"] is True and out2["rows"] == 3 and out2["firms"] == 2
    assert abs(out2["amount_cap_yi_sum"] - 4.0) < 1e-9
    assert out2["first_announce"] == "2024-10-22" and out2["last_announce"] == "2025-03-10"


# ---- step 4: evidence tags and grade --------------------------------------------

def test_evidence_check_downgrades_unresolvable_tags():
    tool_log = [{"tool": "policy_facts"}, {"tool": "construct_variables"}]
    results = {"r1": {"ok": True, "handle": "s3"}, "r2": {"ok": True, "analysis": "analysis_7",
               "constructed": [{"handle": "s5"}]}}
    text = ("规模约 2800 亿元[工具结果: analysis_7]，量比 0.95[工具结果: s5]，"
            "编造的 1.2[工具结果: analysis_99]，日期 2024-10-18[文件原文: pf_rp_2024_10_18]，"
            "不存在的出处[文件原文: pf_not_exist]。")
    out = evidence_check(text, tool_log, results)
    assert out["bad_tool"] == ["[工具结果: analysis_99]"]
    assert out["bad_doc"] == ["[文件原文: pf_not_exist]"]
    assert "[待核验: 工具结果 analysis_99" in out["answer"]
    assert "[待核验: 文件原文 pf_not_exist" in out["answer"]
    assert "[工具结果: analysis_7]" in out["answer"]
    assert "[文件原文: pf_rp_2024_10_18]" in out["answer"]


def test_grade_line_required_in_expert_mode():
    assert grade_of("……\n结论等级: C（描述）—— 无对照") == "C"
    text, ok = ensure_grade("正文没有等级", "expert")
    assert ok is False and grade_of(text) == "C"
    text2, ok2 = ensure_grade("结论等级: B（关联）—— x", "expert")
    assert ok2 is True and text2 == "结论等级: B（关联）—— x"
    text3, ok3 = ensure_grade("日常回答", "daily")
    assert ok3 is False and text3 == "日常回答"


# ---- step 5: mechanism library and bibliography ---------------------------------

def test_reference_digest_and_prepare(tmp_path):
    digest = study.reference_digest()
    for needle in ("逆向选择", "流通盘收缩", "杠杆与到期", "Corwin-Schultz-2012", "历史镜像"):
        assert needle in digest
    docs = study.prepare("再贷款对流动性的影响", tmp_path, mode="expert")
    assert "references:mechanism-library" in docs
    docs_daily = study.prepare("今天大盘如何", tmp_path, mode="daily")
    assert "references:mechanism-library" not in docs_daily


# ---- truncation and section completeness ----------------------------------------

def test_bib_tags_are_citations_not_numbers():
    from econ_agent.agent.research_agent import unverified_numbers

    txt = "见 [bib:Hillert-Maug-Obernberger-2016] 与 [bib:Corwin-Schultz-2012]；另有 64% 未核验。"
    bad = unverified_numbers(txt, set(), "政策效果如何")
    assert "2016" not in bad and "2012" not in bad
    assert "64" in bad


def test_evidence_check_flags_unknown_bib_key():
    txt = "见 [bib:Corwin-Schultz-2012] 与 [bib:Not-A-Real-Key-1999]。"
    out = evidence_check(txt, [], {})
    assert out["bad_bib"] == ["[bib:Not-A-Real-Key-1999]"]
    assert "[bib:Corwin-Schultz-2012]" in out["answer"]
    assert "[待核验: 文献 key Not-A-Real-Key-1999 不在文献库]" in out["answer"]


def test_missing_sections_detects_incomplete_answer():
    from econ_agent.agent.research_agent import missing_sections

    partial = "## 0. 研究故事\n正文\n## 1. 研究问题\n正文\n## 2. 机制\n正文\n## 3. 变量\n1. `policy_loans` 返回 installed: false\n2. 目录中没有成交额序列\n"
    assert missing_sections(partial) == [4, 5, 6, 7]
    full = "\n".join(f"## {i}. 标题\n正文" for i in range(8))
    assert missing_sections(full) == []
    # numbered lists inside a section must not be mistaken for section headers
    assert 4 in missing_sections("## 3. 变量\n4. 一条普通编号列表\n")


def test_ensure_grade_mentions_missing_sections():
    text, ok = ensure_grade("## 0. 研究故事\n正文", "expert", missing=[1, 2, 3, 4, 5, 6, 7])
    assert ok is False and grade_of(text) == "C"
    assert "回答缺少一、引言" in text and "七、结论与政策启示" in text


def test_expert_answer_budget_and_truncation_continuation(tmp_path, monkeypatch):
    import asyncio

    from econ_agent.agent import research_agent as ra
    from econ_agent.agent.llm_client import ModelConfig

    seen = {"max_tokens": [], "n": 0}

    async def fake_call(cfg, msgs, tools, *, state=None, max_tokens=2400, **kw):
        seen["n"] += 1
        seen["max_tokens"].append(max_tokens)
        if seen["n"] == 1:
            return {"content": "## 0. 研究故事\n...\n## 4. 识别策略", "tool_calls": [], "finish_reason": "length"}
        return {"content": "## 5. 核心结果\n...\n结论等级: C（描述）—— 描述性", "tool_calls": [], "finish_reason": "stop"}

    monkeypatch.setattr(ra, "call_model", fake_call)
    agent = ra.ResearchAgent(ModelConfig(model="fake"), tmp_path, offline=True, mode="expert")
    assert agent.answer_tokens == 6000
    msgs = [{"role": "user", "content": "q"}]
    reply = {"content": "part1", "finish_reason": "length"}
    text, reply = asyncio.run(agent._continue_if_truncated(msgs, "## 0. 研究故事\n...", reply))
    assert seen["max_tokens"][0] == 6000
    assert "## 5. 核心结果" in text and text.startswith("## 0. 研究故事")
    assert reply["finish_reason"] == "stop"


def test_daily_answer_budget_unchanged(tmp_path):
    from econ_agent.agent import research_agent as ra
    from econ_agent.agent.llm_client import ModelConfig

    agent = ra.ResearchAgent(ModelConfig(model="fake"), tmp_path, offline=True, mode="daily")
    assert agent.answer_tokens == 2400


# ---- design card warnings --------------------------------------------------------

def test_propose_design_market_level_warnings(tmp_path):
    tb = _tb(tmp_path)
    res = tb.run("propose_design", {
        "question": "再贷款对沪深300流动性的影响", "method": "did", "outcome": "amihud_illiq",
        "unit": "date", "time": "date", "first_treat": "policy_date", "level": "market",
    })
    assert res["ok"] is True
    joined = " ".join(res["warnings"])
    assert "市场层面剂量极小" in joined
    assert "scale_check" in joined
    assert res["design_card"]["level"] == "market"
