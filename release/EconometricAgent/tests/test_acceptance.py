"""Acceptance tests mirroring section 5 of Econometric_Agent_Workflow.md."""
from __future__ import annotations

import json
import shutil

import numpy as np
import pandas as pd
import pytest

from conftest import bdays, build_case, closes_from_returns, price_frame, random_returns

from econ_agent import estimate, integrate, plots, report, robustness, schemas, validate
from econ_agent.case import Case


def _read_ledger(case: Case) -> pd.DataFrame:
    return pd.read_csv(case.ledger_path)


# ---------------------------------------------------------------------------
# 1. Complete and continuous 122 common closes, industry series missing
# ---------------------------------------------------------------------------
def test_acceptance_1_122_closes_without_industry(sample_case_122):
    case, dates = sample_case_122
    T = dates[-1]

    summary = integrate.run_integrate(case)
    sample = pd.read_parquet(case.sample_path)

    assert len(sample) == 121
    assert int((sample["sample_role"] == "fit").sum()) == 120
    assert int((sample["sample_role"] == "event").sum()) == 1
    assert sample.loc[sample["sample_role"] == "event", "end_date"].iloc[0] == T
    assert sample.loc[sample["sample_role"] == "fit", "end_date"].max() < T
    assert list(sample.columns)[:4] == ["start_date", "end_date", "stock_return", "market_return"]
    assert {"sample_role", "snapshot_id"} <= set(sample.columns)
    assert summary["industry_present"] is False

    status = validate.run_validate(case)
    assert status["status"] == "partial"
    assert "industry_missing" in status["reason_codes"]
    assert "window_unavailable:250" in status["reason_codes"]
    assert "insufficient_fit_rows" not in status["reason_codes"]

    row = estimate.run_estimate(case)
    assert row["status"] == "ok" and row["n"] == 120
    assert row["adopted"] is True
    # decomposition adds up exactly
    total = row["benchmark_contribution"] + row["intercept_contribution"] + row["unexplained_return"]
    assert abs(total - row["actual_return"]) < 1e-10
    assert abs(row["benchmark_contribution"] - row["beta"] * row["benchmark_return"]) < 1e-12

    rob = robustness.run_robustness(case)
    ledger = _read_ledger(case)
    assert any(s["window"] == 60 and s["status"] == "ok" for s in rob["specs"])
    skipped = ledger[ledger["status"] == "skipped"]
    assert any(int(w) == 250 for w in skipped["window"])
    assert any(s["benchmark"] == "industry" and s["status"] == "skipped" for s in rob["specs"])
    assert case.sensitivity_path.exists()


# ---------------------------------------------------------------------------
# 2. Empty market index -> pause attribution; never fill the contribution with 0
# ---------------------------------------------------------------------------
def test_acceptance_2_empty_market_pauses_without_zero_fill(tmp_path):
    dates = bdays("2026-12-18", 122)
    s_ret, _ = random_returns(121, seed=3)
    stock = price_frame(dates, closes_from_returns(100.0, s_ret))
    case = build_case(tmp_path, stock_frame=stock, market_frame=None, market_failed=True, event_date=dates[-1])

    integrate.run_integrate(case)
    status = validate.run_validate(case)
    assert status["status"] == "pause"
    assert "missing_required:market_return" in status["reason_codes"]
    assert "market_return" in json.dumps(status["reasons"], ensure_ascii=False)

    with pytest.raises(estimate.PipelinePaused):
        estimate.run_estimate(case)
    with pytest.raises(estimate.PipelinePaused):
        robustness.run_robustness(case)

    # no ledger row may claim a zero market contribution
    if case.ledger_path.exists():
        ledger = _read_ledger(case)
        ok = ledger[ledger["status"] == "ok"]
        assert ok.empty or ok["benchmark_contribution"].notna().all()
        assert not (ok["benchmark_contribution"].fillna(1.0) == 0.0).any()

    checks = case.data_checks_path.read_text(encoding="utf-8")
    assert "暂停" in checks and "market_return" in checks


# ---------------------------------------------------------------------------
# 3. Stock suspended one day while index trades
# ---------------------------------------------------------------------------
def test_acceptance_3_suspension_excluded_and_window_backfilled(tmp_path):
    dates = bdays("2026-12-18", 130)
    susp_idx = 5
    susp_date = dates[susp_idx]
    s_ret, m_ret = random_returns(129, seed=11)
    stock_all = price_frame(dates, closes_from_returns(100.0, s_ret))
    stock = stock_all[stock_all["date"] != susp_date].reset_index(drop=True)  # no trade that day
    market = price_frame(dates, closes_from_returns(4000.0, m_ret))
    case = build_case(tmp_path, stock_frame=stock, market_frame=market, event_date=dates[-1])

    summary = integrate.run_integrate(case)
    sample = pd.read_parquet(case.sample_path)
    exclusions = pd.read_csv(case.exclusions_path)

    # 129 adjacency pairs, 2 of them touch the suspended date
    assert len(sample) == 127
    assert int((sample["sample_role"] == "fit").sum()) == 126
    assert int((sample["sample_role"] == "event").sum()) == 1
    assert summary["excluded_intervals"] == 2

    susp_excl = exclusions[exclusions["reason"].str.contains("suspension")]
    assert len(susp_excl) == 2
    assert set(susp_excl["variable"]) == {"stock_return"}
    # no retained interval may span or touch the suspended date
    assert not ((sample["start_date"] < susp_date) & (sample["end_date"] > susp_date)).any()
    assert not (sample["start_date"] == susp_date).any()
    assert not (sample["end_date"] == susp_date).any()

    status = validate.run_validate(case)
    assert status["status"] != "pause"
    assert status["checks"]["fit_rows"] == 126

    row = estimate.run_estimate(case)
    assert row["status"] == "ok" and row["n"] == 120
    # the 120 fit rows are the most recent valid pairs, backfilled past the gap
    fit_dates = sorted(sample.loc[sample["sample_role"] == "fit", "end_date"])
    assert row["sample_start"] == fit_dates[-120]
    assert row["sample_end"] == fit_dates[-1]
    checks_md = case.data_checks_path.read_text(encoding="utf-8")
    assert susp_date in checks_md


def test_suspension_without_enough_history_pauses_with_deficit(tmp_path):
    dates = bdays("2026-12-18", 122)
    susp_date = dates[5]
    s_ret, m_ret = random_returns(121, seed=12)
    stock_all = price_frame(dates, closes_from_returns(100.0, s_ret))
    stock = stock_all[stock_all["date"] != susp_date].reset_index(drop=True)
    market = price_frame(dates, closes_from_returns(4000.0, m_ret))
    case = build_case(tmp_path, stock_frame=stock, market_frame=market, event_date=dates[-1])

    integrate.run_integrate(case)
    status = validate.run_validate(case)
    assert status["status"] == "pause"
    assert "insufficient_fit_rows" in status["reason_codes"]
    joined = " ".join(status["reasons"])
    assert "118" in joined and "120" in joined and "2" in joined


# ---------------------------------------------------------------------------
# 4. Evening announcement and post-T prices in the input
# ---------------------------------------------------------------------------
def test_acceptance_4_event_timing_and_no_lookahead(tmp_path):
    dates = bdays("2026-12-18", 127)
    T = dates[121]
    next_session = dates[122]
    s_ret, m_ret = random_returns(126, seed=21)
    stock = price_frame(dates, closes_from_returns(100.0, s_ret))
    market = price_frame(dates, closes_from_returns(4000.0, m_ret))
    events = pd.DataFrame([
        dict(event_id="e1", title="盘中公告", first_public_at=f"{T} 10:00", timezone="Asia/Shanghai",
             source="交易所", source_url="https://example.invalid/e1"),
        dict(event_id="e2", title="晚间公告", first_public_at=f"{T} 20:00", timezone="Asia/Shanghai",
             source="交易所", source_url="https://example.invalid/e2"),
        dict(event_id="e3", title="次日早间公告", first_public_at=f"{next_session} 09:00", timezone="Asia/Shanghai",
             source="交易所", source_url="https://example.invalid/e3"),
        dict(event_id="e4", title="前一日公告", first_public_at=f"{dates[120]} 14:00", timezone="Asia/Shanghai",
             source="交易所", source_url="https://example.invalid/e4"),
    ])
    case = build_case(tmp_path, stock_frame=stock, market_frame=market, event_date=T, events=events)

    summary = integrate.run_integrate(case)
    sample = pd.read_parquet(case.sample_path)
    aligned = pd.read_csv(case.events_aligned_path, dtype=str)

    # future rows never enter the sample
    assert sample["end_date"].max() == T
    assert int((sample["sample_role"] == "event").sum()) == 1
    assert summary["future_rows_excluded"]["stock_return"] == len(dates) - 122
    assert summary["future_rows_excluded"]["market_return"] == len(dates) - 122

    by_id = aligned.set_index("event_id")
    assert by_id.loc["e1", "available_session"] == T and by_id.loc["e1", "relation"] == "same_session"
    assert by_id.loc["e2", "available_session"] == next_session
    assert by_id.loc["e2", "relation"] == "after_event"
    assert by_id.loc["e3", "available_session"] == next_session
    assert by_id.loc["e4", "available_session"] == dates[120]
    assert by_id.loc["e4", "relation"] == "prior"

    validate.run_validate(case)
    row = estimate.run_estimate(case)
    assert row["status"] == "ok"

    # identical case built without any post-T rows gives identical numbers
    stock_cut = stock[stock["date"] <= T].reset_index(drop=True)
    market_cut = market[market["date"] <= T].reset_index(drop=True)
    case_clean = build_case(tmp_path, stock_frame=stock_cut, market_frame=market_cut,
                            event_date=T, name="case_clean")
    integrate.run_integrate(case_clean)
    validate.run_validate(case_clean)
    row_clean = estimate.run_estimate(case_clean)
    numeric = ["beta", "alpha", "unexplained_return", "benchmark_contribution", "p_value", "n"]
    for col in numeric:
        assert row[col] == pytest.approx(row_clean[col], abs=1e-12)


# ---------------------------------------------------------------------------
# 5. Offline rerun from the same snapshot and config
# ---------------------------------------------------------------------------
def _full_case(tmp_path, name="case"):
    dates = bdays("2026-12-18", 320)
    s_ret, m_ret = random_returns(319, seed=31)
    ind_ret = 0.9 * m_ret + np.random.default_rng(32).normal(0, 0.006, 319)
    stock = price_frame(dates, closes_from_returns(100.0, s_ret))
    market = price_frame(dates, closes_from_returns(4000.0, m_ret))
    industry = price_frame(dates, closes_from_returns(5000.0, ind_ret))
    return build_case(tmp_path, stock_frame=stock, market_frame=market, industry_frame=industry,
                      event_date=dates[-1], name=name)


def _run_pipeline(case: Case):
    integrate.run_integrate(case)
    validate.run_validate(case)
    estimate.run_estimate(case)
    robustness.run_robustness(case)
    plots.run_plots(case)
    report.run_report(case)


def test_acceptance_5_offline_rerun_is_reproducible(tmp_path):
    case = _full_case(tmp_path)
    _run_pipeline(case)

    status = json.loads(case.data_status_path.read_text(encoding="utf-8"))
    assert status["status"] == "pass"

    manifest_hash = schemas.sha256_file(case.manifest_path)
    sample_1 = pd.read_parquet(case.sample_path)
    exclusions_1 = pd.read_csv(case.exclusions_path)
    ledger_1 = pd.read_csv(case.ledger_path).drop(columns=["created_at"])
    report_1 = case.report_path.read_text(encoding="utf-8")

    # rerun every non-network stage in place
    _run_pipeline(case)

    sample_2 = pd.read_parquet(case.sample_path)
    exclusions_2 = pd.read_csv(case.exclusions_path)
    ledger_2 = pd.read_csv(case.ledger_path).drop(columns=["created_at"])
    assert schemas.sha256_file(case.manifest_path) == manifest_hash
    pd.testing.assert_frame_equal(sample_1, sample_2)
    pd.testing.assert_frame_equal(exclusions_1, exclusions_2)
    pd.testing.assert_frame_equal(ledger_1, ledger_2, check_exact=False, rtol=1e-12, atol=1e-12)
    assert case.report_path.read_text(encoding="utf-8") == report_1

    # copy the case elsewhere (offline) and rerun: same numbers
    copied_root = tmp_path / "copied"
    (copied_root / "cases").mkdir(parents=True)
    shutil.copytree(case.root, copied_root / "cases" / "case_copy")
    shutil.copytree(case.snapshots_dir, copied_root / "snapshots")
    case_copy = Case(copied_root / "cases" / "case_copy")
    _run_pipeline(case_copy)
    sample_3 = pd.read_parquet(case_copy.sample_path)
    ledger_3 = pd.read_csv(case_copy.ledger_path).drop(columns=["created_at"])
    pd.testing.assert_frame_equal(sample_1, sample_3)
    num = ledger_1.select_dtypes("number").columns
    pd.testing.assert_frame_equal(ledger_1[num], ledger_3[num], check_exact=False, rtol=1e-12, atol=1e-12)
