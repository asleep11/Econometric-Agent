"""Regression tests for the 4 reproduced bugs documented in CONTEXT.md §5."""
from __future__ import annotations

import json

import numpy as np
import pandas as pd
import pytest

from conftest import bdays, build_case, closes_from_returns, price_frame, random_returns

from econ_agent import estimate, fetch, integrate, plots, report, robustness, schemas, validate
from econ_agent.providers import FetchResult, RequestRow, fetch_with_fallback
from econ_agent.providers.openbb_provider import normalize_frame


# ---------------------------------------------------------------------------
# P0-1: Snapshot reuse & loading must verify instrument, basis, and range
# ---------------------------------------------------------------------------
def test_p0_1_snapshot_reuse_rejects_different_instrument(tmp_path):
    dates = bdays("2026-12-18", 122)
    s_ret, m_ret = random_returns(121, seed=1)
    stock = price_frame(dates, closes_from_returns(100.0, s_ret))
    market = price_frame(dates, closes_from_returns(4000.0, m_ret))
    case = build_case(tmp_path, stock_frame=stock, market_frame=market, event_date=dates[-1])

    # Change requested stock instrument in the same directory to 000001.SZ
    req_df = schemas.read_request(case.request_path)
    req_df.loc[req_df["variable"] == "stock_return", "instrument"] = "000001.SZ"
    schemas.write_request(case.request_path, req_df.to_dict("records"))

    manifest = schemas.read_manifest(case.manifest_path)
    stock_req = RequestRow.from_series(req_df[req_df["variable"] == "stock_return"].iloc[0])
    assert fetch._reusable(manifest, case, stock_req) is None

    # Integrate and validate must refuse the mismatched 300308.SZ snapshot
    integrate.run_integrate(case)
    st = validate.run_validate(case)
    assert st["status"] == "pause"
    assert "instrument_mismatch:stock_return" in st["reason_codes"]


def test_p0_1_total_return_rejects_akshare_equity_snapshot(tmp_path):
    dates = bdays("2026-12-18", 122)
    s_ret, m_ret = random_returns(121, seed=2)
    stock = price_frame(dates, closes_from_returns(100.0, s_ret))
    market = price_frame(dates, closes_from_returns(4000.0, m_ret))
    case = build_case(tmp_path, stock_frame=stock, market_frame=market, event_date=dates[-1],
                      config={"price_basis": "total_return"})
    # Rewrite manifest row provider to akshare (equity total_return unsupported)
    manifest = schemas.read_manifest(case.manifest_path)
    manifest.loc[manifest["variable"] == "stock_return", "provider"] = "akshare"
    schemas.write_manifest(case.manifest_path, manifest)

    req_df = schemas.read_request(case.request_path)
    req_df["price_basis"] = "total_return"
    schemas.write_request(case.request_path, req_df.to_dict("records"))
    stock_req = RequestRow.from_series(req_df[req_df["variable"] == "stock_return"].iloc[0])
    assert fetch._reusable(manifest, case, stock_req) is None

    integrate.run_integrate(case)
    st = validate.run_validate(case)
    assert st["status"] == "pause"
    assert "incompatible_price_basis:stock_return" in st["reason_codes"]


# ---------------------------------------------------------------------------
# P0-2: report.py & plots.py must block on pause or stale event date / snapshot
# ---------------------------------------------------------------------------
def test_p0_2_report_and_plots_blocked_after_event_date_change(sample_case_122):
    case, dates = sample_case_122
    integrate.run_integrate(case)
    validate.run_validate(case)
    estimate.run_estimate(case)
    robustness.run_robustness(case)
    plots.run_plots(case)
    report.run_report(case)

    # Change event_date outside snapshot range (2026-12-21)
    cfg = case.load_config()
    cfg["event_date"] = "2026-12-21"
    case.save_config(cfg)

    integrate.run_integrate(case)
    st = validate.run_validate(case)
    assert st["status"] == "pause"

    with pytest.raises(estimate.PipelinePaused):
        plots.run_plots(case)
    with pytest.raises(estimate.PipelinePaused):
        report.run_report(case)


def test_p0_2_report_blocked_if_config_changed_without_revalidate(sample_case_122):
    case, dates = sample_case_122
    integrate.run_integrate(case)
    validate.run_validate(case)
    estimate.run_estimate(case)
    report.run_report(case)

    cfg = case.load_config()
    cfg["event_date"] = "2026-12-21"
    case.save_config(cfg)

    with pytest.raises(estimate.PipelinePaused):
        report.run_report(case)
    with pytest.raises(estimate.PipelinePaused):
        plots.run_plots(case)


# ---------------------------------------------------------------------------
# P1-1: run_id includes effective se_lag, price_basis, model_version;
#       history preserved; report filters current batch
# ---------------------------------------------------------------------------
def test_p1_1_run_id_distinguishes_hac_maxlags_and_filters_batch(tmp_path):
    dates = bdays("2026-12-18", 140)
    s_ret, m_ret = random_returns(139, seed=17)
    stock = price_frame(dates, closes_from_returns(100.0, s_ret))
    market = price_frame(dates, closes_from_returns(4000.0, m_ret))
    case = build_case(tmp_path, stock_frame=stock, market_frame=market, event_date=dates[-1],
                      config={"hac_maxlags": 4})

    integrate.run_integrate(case)
    validate.run_validate(case)
    row_lag4 = estimate.run_estimate(case)
    rob_lag4 = robustness.run_robustness(case)

    cfg = case.load_config()
    cfg["hac_maxlags"] = 10
    case.save_config(cfg)
    row_lag10 = estimate.run_estimate(case)
    robustness.run_robustness(case)

    assert row_lag4["run_id"] != row_lag10["run_id"]
    assert row_lag4["se_lag"] == 4.0
    assert row_lag10["se_lag"] == 10.0

    ledger = schemas.read_ledger(case.ledger_path)
    # Both historical main run and new main run remain in ledger
    assert row_lag4["run_id"] in set(ledger["run_id"])
    assert row_lag10["run_id"] in set(ledger["run_id"])
    # Only the latest main run is adopted=True
    adopted_rows = ledger[ledger["adopted"] & (ledger["status"] == "ok")]
    assert len(adopted_rows) == 1
    assert adopted_rows.iloc[0]["run_id"] == row_lag10["run_id"]

    # Report renders only current batch sensitivity rows
    report.run_report(case)
    md = case.report_path.read_text(encoding="utf-8")
    assert "滞后 10" in md
    assert "滞后 4" not in md
    assert rob_lag4["specs"][0]["run_id"] != ledger[ledger["batch_id"] == row_lag10["batch_id"]].iloc[-1]["run_id"]


def test_p1_1_run_id_distinguishes_price_basis(tmp_path):
    dates = bdays("2026-12-18", 122)
    s_ret, m_ret = random_returns(121, seed=18)
    divs = [0.0] * len(dates)
    divs[-1] = 1.0
    stock = price_frame(dates, closes_from_returns(100.0, s_ret), dividend=divs)
    market = price_frame(dates, closes_from_returns(4000.0, m_ret))
    case = build_case(tmp_path, stock_frame=stock, market_frame=market, event_date=dates[-1],
                      config={"price_basis": "price_return"})
    integrate.run_integrate(case)
    validate.run_validate(case)
    r_price = estimate.run_estimate(case)

    cfg = case.load_config()
    cfg["price_basis"] = "total_return"
    case.save_config(cfg)
    req_df = schemas.read_request(case.request_path)
    req_df["price_basis"] = "total_return"
    schemas.write_request(case.request_path, req_df.to_dict("records"))

    integrate.run_integrate(case)
    validate.run_validate(case)
    r_total = estimate.run_estimate(case)

    assert r_price["run_id"] != r_total["run_id"]
    assert r_price["price_basis"] == "price_return"
    assert r_total["price_basis"] == "total_return"
    assert r_total["actual_return"] > r_price["actual_return"]


# ---------------------------------------------------------------------------
# P1-2: OpenBB normalize_frame without dividend column + coverage fallback
# ---------------------------------------------------------------------------
def test_p1_2_openbb_normalize_without_dividend_column():
    df = pd.DataFrame({
        "date": ["2026-12-16", "2026-12-17", "2026-12-18"],
        "close": [3980.0, 3990.0, 4000.0],
    })
    norm = normalize_frame(df, "index")
    assert list(norm.columns) == ["date", "close", "dividend", "traded"]
    assert len(norm) == 3
    assert (norm["dividend"] == 0.0).all()
    assert norm["traded"].all()


def test_p1_2_openbb_one_row_no_dividend_triggers_coverage_fallback():
    class _OneRowOpenBB:
        name = "openbb"

        def fetch(self, req):
            raw = pd.DataFrame({"date": ["2026-12-18"], "close": [3990.69]})
            norm = normalize_frame(raw, req.asset_class)
            return FetchResult(frame=norm, provider="openbb", raw_symbol="000300.SS",
                               endpoint="obb.index.price.historical", params={})

    class _GoodAkshare:
        name = "akshare"

        def fetch(self, req):
            ds = bdays("2026-12-18", 10)
            return FetchResult(frame=price_frame(ds, np.linspace(3950.0, 4000.0, 10)),
                               provider="akshare", raw_symbol="sh000300",
                               endpoint="ak.stock_zh_index_daily", params={})

    req = RequestRow(variable="market_return", instrument="000300.SH", asset_class="index",
                     start_date="2026-12-07", end_date="2026-12-18")
    res, attempts = fetch_with_fallback(req, [_OneRowOpenBB(), _GoodAkshare()], min_ratio=0.5)
    assert res is not None and res.provider == "akshare"
    assert attempts[0]["ok"] is False
    assert "coverage_insufficient" in attempts[0]["reason"]
    assert "AttributeError" not in attempts[0]["reason"]
