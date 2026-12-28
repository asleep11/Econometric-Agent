"""Unit tests for the deterministic pieces: timing, OLS math, snapshots, fallback."""
from __future__ import annotations

import numpy as np
import pandas as pd
import pytest
import statsmodels.api as sm

from conftest import bdays, build_case, closes_from_returns, price_frame, random_returns

from econ_agent import estimate, fetch, integrate, robustness, schemas, snapshots, validate
from econ_agent.case import Case
from econ_agent.providers import (FetchResult, ProviderError, RequestRow, coverage_problem,
                                  fetch_with_fallback)


# ----------------------------- event timing ---------------------------------
def test_event_timing_rules():
    trading = bdays("2026-12-18", 10)  # 2026-12-07 .. 2026-12-18 (Mon-Fri)
    T = trading[-1]                    # Friday 2026-12-18
    prev = trading[-2]                 # Thursday
    events = pd.DataFrame([
        dict(event_id="pre_open", title="", first_public_at=f"{T} 08:30", timezone="Asia/Shanghai"),
        dict(event_id="intraday", title="", first_public_at=f"{T} 10:00", timezone="Asia/Shanghai"),
        dict(event_id="at_close", title="", first_public_at=f"{T} 15:00", timezone="Asia/Shanghai"),
        dict(event_id="after_close", title="", first_public_at=f"{T} 15:01", timezone="Asia/Shanghai"),
        dict(event_id="evening", title="", first_public_at=f"{T} 22:00", timezone="Asia/Shanghai"),
        dict(event_id="saturday", title="", first_public_at="2026-12-19 10:00", timezone="Asia/Shanghai"),
        dict(event_id="sunday_evening", title="", first_public_at="2026-12-20 22:00", timezone="Asia/Shanghai"),
        dict(event_id="prior_day", title="", first_public_at=f"{prev} 14:00", timezone="Asia/Shanghai"),
    ])
    aligned = integrate.align_events(events, trading, event_date=T).set_index("event_id")
    for eid in ("pre_open", "intraday", "at_close"):
        assert aligned.loc[eid, "available_session"] == T, eid
        assert aligned.loc[eid, "relation"] == "same_session", eid
    # after close on Friday -> next trading session is Monday 2026-12-21
    monday = "2026-12-21"
    for eid in ("after_close", "evening", "saturday", "sunday_evening"):
        assert aligned.loc[eid, "available_session"] == monday, eid
        assert aligned.loc[eid, "relation"] == "after_event", eid
    assert aligned.loc["prior_day", "available_session"] == prev
    assert aligned.loc["prior_day", "relation"] == "prior"


def test_event_timezone_conversion():
    trading = bdays("2026-12-18", 5)
    T = trading[-1]
    # 2026-12-18 12:30 UTC = 20:30 Asia/Shanghai -> after close -> next session
    events = pd.DataFrame([dict(event_id="utc", title="", first_public_at="2026-12-18 12:30", timezone="UTC")])
    aligned = integrate.align_events(events, trading, event_date=T)
    assert aligned.loc[0, "available_session"] == "2026-12-21"
    assert aligned.loc[0, "relation"] == "after_event"


# ----------------------------- OLS / decomposition --------------------------
def test_ols_matches_statsmodels_and_decomposes(tmp_path):
    dates = bdays("2026-12-18", 122)
    s_ret, m_ret = random_returns(121, seed=5)
    stock = price_frame(dates, closes_from_returns(100.0, s_ret))
    market = price_frame(dates, closes_from_returns(4000.0, m_ret))
    case = build_case(tmp_path, stock_frame=stock, market_frame=market, event_date=dates[-1])
    integrate.run_integrate(case)
    validate.run_validate(case)

    row = estimate.run_estimate(case, se_type="classical")
    sample = pd.read_parquet(case.sample_path)
    fit = sample[sample["sample_role"] == "fit"].sort_values("end_date").tail(120)
    X = sm.add_constant(fit["market_return"].to_numpy())
    ref = sm.OLS(fit["stock_return"].to_numpy(), X).fit()
    assert row["alpha"] == pytest.approx(ref.params[0], abs=1e-12)
    assert row["beta"] == pytest.approx(ref.params[1], abs=1e-12)
    assert row["beta_se"] == pytest.approx(ref.bse[1], abs=1e-12)
    assert row["intercept_se"] == pytest.approx(ref.bse[0], abs=1e-12)
    assert row["r2"] == pytest.approx(ref.rsquared, abs=1e-12)

    ev = sample[sample["sample_role"] == "event"].iloc[0]
    assert row["actual_return"] == pytest.approx(ev["stock_return"], abs=1e-15)
    assert row["benchmark_return"] == pytest.approx(ev["market_return"], abs=1e-15)
    assert row["unexplained_return"] == pytest.approx(
        ev["stock_return"] - row["alpha"] - row["beta"] * ev["market_return"], abs=1e-12)
    total = row["benchmark_contribution"] + row["intercept_contribution"] + row["unexplained_return"]
    assert total == pytest.approx(ev["stock_return"], abs=1e-12)
    assert row["intercept_ci_low"] < row["alpha"] < row["intercept_ci_high"]
    assert row["beta_ci_low"] < row["beta"] < row["beta_ci_high"]


def test_se_lag_and_prediction_se_use_coefficient_covariance(tmp_path):
    dates = bdays("2026-12-18", 122)
    s_ret, m_ret = random_returns(121, seed=5)
    stock = price_frame(dates, closes_from_returns(100.0, s_ret))
    market = price_frame(dates, closes_from_returns(4000.0, m_ret))
    case = build_case(tmp_path, stock_frame=stock, market_frame=market, event_date=dates[-1])
    integrate.run_integrate(case)
    validate.run_validate(case)

    row_classical = estimate.run_estimate(case, se_type="classical")
    assert np.isnan(row_classical["se_lag"])
    row_hac = estimate.run_estimate(case, se_type="hac")
    assert row_hac["se_lag"] == 4  # max(1, floor(4 * (120/100)**(2/9)))
    assert row_hac["n"] == 120

    # classical prediction SE equals the closed-form OLS prediction SE
    sample = pd.read_parquet(case.sample_path)
    fit = sample[sample["sample_role"] == "fit"].sort_values("end_date").tail(120)
    x = fit["market_return"].to_numpy()
    y = fit["stock_return"].to_numpy()
    res = sm.OLS(y, sm.add_constant(x)).fit()
    ev = sample[sample["sample_role"] == "event"].iloc[0]
    x_t = float(ev["market_return"])
    sxx = float(((x - x.mean()) ** 2).sum())
    sigma = float(np.sqrt(res.ssr / res.df_resid))
    expected = sigma * np.sqrt(1.0 + 1.0 / len(x) + (x_t - x.mean()) ** 2 / sxx)
    assert row_classical["pred_se"] == pytest.approx(expected, abs=1e-12)
    # HAC covariance enters the prediction variance, so the HAC pred_se differs
    assert abs(row_hac["pred_se"] - row_classical["pred_se"]) > 1e-9


def test_zero_intercept_sensitivity_spec(tmp_path):
    dates = bdays("2026-12-18", 140)
    s_ret, m_ret = random_returns(139, seed=6)
    stock = price_frame(dates, closes_from_returns(100.0, s_ret))
    market = price_frame(dates, closes_from_returns(4000.0, m_ret))
    case = build_case(tmp_path, stock_frame=stock, market_frame=market, event_date=dates[-1])
    integrate.run_integrate(case)
    validate.run_validate(case)
    estimate.run_estimate(case)
    rob = robustness.run_robustness(case)

    zero = [s for s in rob["specs"] if s.get("include_intercept") is False]
    assert len(zero) == 1 and zero[0]["status"] == "ok"
    ledger = pd.read_csv(case.ledger_path)
    z = ledger[ledger["run_id"] == zero[0]["run_id"]].iloc[0]
    assert bool(z["include_intercept"]) is False
    assert z["intercept_contribution"] == 0.0
    assert z["benchmark_contribution"] + z["unexplained_return"] == pytest.approx(z["actual_return"], abs=1e-10)
    # the main adopted row keeps the intercept
    main = ledger[ledger["adopted"]].iloc[-1]
    assert bool(main["include_intercept"]) is True


def test_optional_industry_gap_is_disclosed(tmp_path):
    dates = bdays("2026-12-18", 140)
    s_ret, m_ret = random_returns(139, seed=41)
    ind_ret = 0.8 * m_ret + np.random.default_rng(42).normal(0, 0.004, 139)
    stock = price_frame(dates, closes_from_returns(100.0, s_ret))
    market = price_frame(dates, closes_from_returns(4000.0, m_ret))
    industry_full = price_frame(dates, closes_from_returns(5000.0, ind_ret))
    gap_date = dates[70]
    industry = industry_full[industry_full["date"] != gap_date].reset_index(drop=True)
    case = build_case(tmp_path, stock_frame=stock, market_frame=market, industry_frame=industry,
                      event_date=dates[-1])
    integrate.run_integrate(case)
    st = validate.run_validate(case)
    assert st["status"] != "pause"
    assert any("industry_coverage_gap" in n for n in st["notes"])
    assert gap_date in st["checks"]["industry_missing_dates"]
    assert st["checks"]["industry_missing_fit_intervals"] == 2
    md = case.data_checks_path.read_text(encoding="utf-8")
    assert gap_date in md and "industry_coverage_gap" in md
    # the industry benchmark spec still estimates on the last 120 valid pairs
    estimate.run_estimate(case)
    rob = robustness.run_robustness(case)
    ind = [s for s in rob["specs"] if s["benchmark"] == "industry"]
    assert ind and ind[0]["status"] == "ok" and ind[0]["n"] == 120


def test_large_event_residual_is_flagged_abnormal(tmp_path):
    dates = bdays("2026-12-18", 122)
    s_ret, m_ret = random_returns(121, seed=9, idio_vol=0.006)
    s_ret[-1] -= 0.08  # crash unexplained by market
    stock = price_frame(dates, closes_from_returns(100.0, s_ret))
    market = price_frame(dates, closes_from_returns(4000.0, m_ret))
    case = build_case(tmp_path, stock_frame=stock, market_frame=market, event_date=dates[-1])
    integrate.run_integrate(case)
    validate.run_validate(case)
    row = estimate.run_estimate(case)
    assert row["unexplained_return"] < -0.05
    assert row["p_value"] < 0.001
    assert row["residual_percentile"] == 0.0  # most extreme negative residual seen


# ----------------------------- snapshots ------------------------------------
def test_snapshot_id_is_content_addressed():
    dates = bdays("2026-12-18", 5)
    f1 = price_frame(dates, [1, 2, 3, 4, 5])
    f2 = price_frame(dates, [1, 2, 3, 4, 6])
    meta = dict(provider="fixture", raw_symbol="X", endpoint="e", params={})
    import tempfile, pathlib
    with tempfile.TemporaryDirectory() as d:
        a = snapshots.save_snapshot(pathlib.Path(d), f1, meta)
        b = snapshots.save_snapshot(pathlib.Path(d), f1.copy(), meta)
        c = snapshots.save_snapshot(pathlib.Path(d), f2, meta)
        frame, loaded_meta = snapshots.load_snapshot(pathlib.Path(d), a["snapshot_id"])
    assert a["snapshot_id"] == b["snapshot_id"]
    assert a["file_checksum"] == b["file_checksum"]
    assert a["snapshot_id"] != c["snapshot_id"]
    assert loaded_meta["snapshot_id"] == a["snapshot_id"]


def test_total_return_uses_dividends(tmp_path):
    dates = ["2026-12-14", "2026-12-15", "2026-12-16"]
    stock = price_frame(dates, [10.0, 9.0, 9.0], dividend=[0.0, 0.0, 1.0])
    market = price_frame(dates, [100.0, 100.0, 100.0])
    case = build_case(tmp_path, stock_frame=stock, market_frame=market, event_date=dates[-1],
                      config={"price_basis": "total_return", "main_window": 1, "sensitivity_windows": [1]})
    integrate.run_integrate(case)
    sample = pd.read_parquet(case.sample_path)
    ev = sample[sample["sample_role"] == "event"].iloc[0]
    # (9.0 + 1.0) / 9.0 - 1
    assert ev["stock_return"] == pytest.approx(1.0 / 9.0, abs=1e-12)


# ----------------------------- providers / fallback -------------------------
def test_coverage_problem_catches_one_row_index_spike():
    frame = price_frame(["2026-12-18"], [3990.69])
    problem = coverage_problem(frame, "2026-09-01", "2026-12-18", 0.5)
    assert problem is not None and "coverage_insufficient" in problem
    assert coverage_problem(pd.DataFrame(columns=["date", "close"]), "2026-09-01", "2026-12-18") == "empty response"


class _FakeProvider:
    def __init__(self, name, result=None, error=None):
        self.name = name
        self._result = result
        self._error = error

    def fetch(self, req):
        if self._error:
            raise self._error
        return self._result


def _good_frame():
    dates = bdays("2026-12-18", 10)
    return price_frame(dates, np.linspace(10, 11, len(dates)))


def test_fallback_uses_second_provider_and_records_reason():
    req = RequestRow(variable="market_return", instrument="000300.SH", asset_class="index",
                     start_date="2026-12-07", end_date="2026-12-18")
    bad = _FakeProvider("openbb", result=FetchResult(frame=price_frame(["2026-12-18"], [1.0]),
                                                     provider="openbb", raw_symbol="000300.SS",
                                                     endpoint="index.price.historical", params={}))
    good = _FakeProvider("akshare", result=FetchResult(frame=_good_frame(), provider="akshare",
                                                       raw_symbol="sh000300", endpoint="stock_zh_index_daily",
                                                       params={}))
    res, attempts = fetch_with_fallback(req, [bad, good], min_ratio=0.5)
    assert res is not None and res.provider == "akshare"
    assert attempts[0]["ok"] is False and "coverage_insufficient" in attempts[0]["reason"]
    assert attempts[1]["ok"] is True


def test_fallback_all_fail_returns_none_with_attempts():
    req = RequestRow(variable="market_return", instrument="000300.SH", asset_class="index",
                     start_date="2026-12-07", end_date="2026-12-18")
    p1 = _FakeProvider("openbb", error=ProviderError("request_failed", "boom"))
    p2 = _FakeProvider("akshare", result=FetchResult(frame=pd.DataFrame(columns=["date", "close"]),
                                                     provider="akshare", raw_symbol="x", endpoint="e", params={}))
    res, attempts = fetch_with_fallback(req, [p1, p2])
    assert res is None
    assert attempts[0]["reason"].startswith("request_failed")
    assert attempts[1]["reason"] == "empty response"
