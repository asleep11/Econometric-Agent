"""Tests for the gap-filling data paths: iFinD multi-field stock history and the
CNINFO-based policy_loans announcement table."""
import pandas as pd
import pytest

from econ_agent.agent.tools import Toolbox, _ifind_stock_frame
from econ_agent.agent.variables import build_variable
from econ_agent.datahub import ifind, policy_loans
from econ_agent.datahub.build_policy_loans import _loan_amount_yi, to_frame


def _fake_ifind_table(n=90):
    dates = pd.bdate_range("2025-01-02", periods=n).strftime("%Y-%m-%d").tolist()
    import numpy as np

    rng = np.random.default_rng(5)
    close = 10 * np.exp(np.cumsum(rng.normal(0, 0.02, n)))
    return {
        "tables": [{
            "time": dates,
            "table": {
                "open": close * 0.99, "high": close * 1.03, "low": close * 0.97, "close": close,
                "volume": rng.uniform(1e6, 5e6, n), "amount": close * 2e6,
                "turnoverRatio": rng.uniform(1, 4, n), "totalCapital": close * 1e9, "pb": np.full(n, 1.6),
            },
        }]
    }


def test_ifind_history_multi_and_field_mapping(monkeypatch):
    sess = ifind.Session("dummy-token")
    monkeypatch.setattr(sess, "request", lambda path, body: _fake_ifind_table())
    fr = sess.history_multi("002429.SZ", "2025-01-02", "2025-12-31",
                            ["open", "high", "low", "close", "volume", "amount", "turnoverRatio", "totalCapital", "pb"])
    assert set(["date", "close", "turnoverRatio", "totalCapital", "pb"]).issubset(fr.columns)
    mapped = _ifind_stock_frame(fr)
    for col in ("value", "open", "high", "low", "volume", "amount", "turnover", "market_cap", "pb", "book_equity"):
        assert col in mapped.columns
    assert mapped["value"].notna().all() and (mapped["book_equity"] > 0).all()
    # every stock-level liquidity variable now builds from the mapped frame
    for var in ("amihud_illiq", "cs_spread", "ar_spread", "turnover", "realized_vol", "size_ln_mv", "bm_ratio"):
        out, meta = build_variable(mapped, var, window=20)
        assert len(out) > 20 and meta["label"]


def test_stock_frame_gets_valuation_for_size_and_bm(monkeypatch):
    from econ_agent.agent.tools import _attach_stock_valuation
    from econ_agent.datahub import fetchers

    monkeypatch.setattr(fetchers, "stock_valuation", lambda sym: pd.DataFrame({
        "date": ["2025-01-02", "2025-01-03"], "market_cap_yi": [120.0, 122.0], "pb": [2.0, 2.2]}))
    fr = pd.DataFrame({"date": ["2025-01-02", "2025-01-03"], "value": [10.0, 10.1],
                       "high": [10.2, 10.3], "low": [9.8, 9.9], "volume": [1e6, 1.1e6],
                       "amount": [1e7, 1.1e7], "turnover": [1.5, 1.6]})
    out = _attach_stock_valuation(fr, "600519.SH")
    assert abs(out["market_cap"].iloc[0] - 120e8) < 1e6
    assert abs(out["book_equity"].iloc[0] - 60e8) < 1e6
    s, m = build_variable(out, "size_ln_mv", window=2)
    b, mb = build_variable(out, "bm_ratio", window=2)
    assert s["value"].iloc[-1] > 20 and abs(b["value"].iloc[0] - 0.5) < 1e-9


def test_stock_valuation_failure_leaves_frame_unchanged(monkeypatch):
    from econ_agent.agent.tools import _attach_stock_valuation
    from econ_agent.datahub import fetchers

    def boom(sym):
        raise RuntimeError("no network")

    monkeypatch.setattr(fetchers, "stock_valuation", boom)
    fr = pd.DataFrame({"date": ["2025-01-02"], "value": [10.0]})
    out = _attach_stock_valuation(fr, "600519.SH")
    assert list(out.columns) == ["date", "value"]


def test_firm_panel_build_one_has_all_symbols():
    import numpy as np

    from econ_agent.datahub.build_firm_panel import COLS, build_one

    n = 90
    rng = np.random.default_rng(9)
    dates = pd.bdate_range("2025-01-02", periods=n).strftime("%Y-%m-%d")
    close = 10 * np.exp(np.cumsum(rng.normal(0, 0.02, n)))
    daily = pd.DataFrame({"date": dates, "open": close * 0.99, "high": close * 1.03, "low": close * 0.97,
                          "close": close, "volume": rng.uniform(1e6, 3e6, n), "amount": close * 2e6,
                          "turnover": rng.uniform(1, 4, n)})
    val = pd.DataFrame({"date": dates, "market_cap_yi": np.full(n, 120.0), "pb": np.full(n, 2.0)})
    panel = build_one(daily, val, window=20)
    for sym in COLS.values():
        assert sym in panel.columns, sym
    assert len(panel) > 30 and panel["Size"].iloc[-1] > 20 and abs(panel["BM"].iloc[-1] - 0.5) < 1e-9
    # without valuation the price-based variables still build, size/BM are simply absent
    p2 = build_one(daily, None, window=20)
    assert "Illiq" in p2.columns and "Size" not in p2.columns


def test_ifind_missing_indicators_are_absent_not_invented():
    fr = pd.DataFrame({"date": ["2025-01-02", "2025-01-03"], "close": [10.0, 10.2]})
    mapped = _ifind_stock_frame(fr)
    assert "market_cap" not in mapped.columns and "turnover" not in mapped.columns
    with pytest.raises(ValueError):
        build_variable(mapped, "cs_spread", window=5)


def test_ifind_history_multi_errors_when_nothing_returned():
    sess = ifind.Session("dummy-token")

    def boom(path, body):
        return {"tables": [{"time": [], "table": {}}]}

    sess.request = boom  # type: ignore[method-assign]
    with pytest.raises(ifind.IFindError):
        sess.history_multi("002429.SZ", "2025-01-02", "2025-12-31", ["close"])


def _ann(code, title, ts="2024-10-22", col="SZZB", aid="1"):
    import datetime as dt

    t = int(dt.datetime.fromisoformat(ts).replace(tzinfo=dt.timezone(dt.timedelta(hours=8))).timestamp() * 1000)
    return {"secCode": code, "secName": "测试", "announcementId": aid, "pageColumn": col,
            "announcementTitle": title, "announcementTime": t, "adjunctUrl": f"finalpage/{ts}/{aid}.PDF"}


def test_policy_loans_builder_filters_and_classifies():
    items = [
        _ann("002429", "兆驰股份：关于取得金融机构股票<em>回购</em>专项<em>贷款</em>承诺函的公告", aid="a1"),
        _ann("000541", "佛山照明：关于控股股东之一致行动人<em>增持</em>公司股份计划暨获得<em>增持</em>资金<em>贷款</em>支持的公告", aid="a2"),
        _ann("02009", "金隅集团：关于取得金融机构股票<em>回购</em>专项<em>贷款</em>承诺函的公告", col="HKZB", aid="a3"),
        _ann("600000", "浦发银行：关于董事会决议的公告", aid="a4"),
        _ann("300185", "通裕重工：关于取得金融机构股票回购增持贷款的公告（拟不超过人民币2.5亿元）", aid="a5"),
    ]
    df = to_frame(items)
    assert len(df) == 3  # HK row and non-loan row dropped
    assert set(df.firm_id) == {"002429.SZ", "000541.SZ", "300185.SZ"}
    assert df.loc[df.firm_id == "000541.SZ", "type"].iloc[0] == "增持"
    assert df.loc[df.firm_id == "300185.SZ", "type"].iloc[0] == "回购增持"
    assert df.loc[df.firm_id == "300185.SZ", "amount_cap_yi"].iloc[0] == 2.5
    assert df.loc[df.firm_id == "002429.SZ", "announce_date"].iloc[0] == "2024-10-22"
    assert df.loc[df.firm_id == "002429.SZ", "is_first"].iloc[0] == 1
    assert "cninfo.com.cn" in df.loc[df.firm_id == "002429.SZ", "source_url"].iloc[0]


def test_loan_amount_regex():
    assert _loan_amount_yi("2、贷款金额：不超过人民币4.50亿元，且不超过本次股票回购资金总额的90%") == 4.5
    assert _loan_amount_yi("承诺贷款金额：不超过人民币1.8亿元") == 1.8
    assert _loan_amount_yi("借款金额不超过人民币5,000万元") == 0.5
    assert _loan_amount_yi("贷款金额不超过回购金额的90%") is None


def test_policy_loans_snapshot_installed_if_present():
    from pathlib import Path

    root = Path(__file__).resolve().parents[1]
    s = policy_loans.summary(root)
    if (root / "snapshots" / "policy_loans.csv").is_file():
        assert s["installed"] is True and s["firms"] > 500 and s["first_announce"] >= "2024-10-18"
        assert s["by_type"].get("回购", 0) > 0
    else:
        assert s["installed"] is False


def test_policy_loans_tool_reads_snapshot(tmp_path):
    tb = Toolbox(tmp_path, tmp_path / "run", offline=True)
    tb.run_dir.mkdir(parents=True, exist_ok=True)
    out = tb.run("policy_loans", {})
    assert out["ok"] is True and out["installed"] is False
