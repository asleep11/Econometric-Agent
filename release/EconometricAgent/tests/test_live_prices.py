"""Offline contract tests. No provider connection is made by pytest."""
import sys
from types import SimpleNamespace as NS

import pandas as pd
import pytest

from econ_agent.providers import RequestRow, FetchResult, fetch_with_fallback, ProviderError
from econ_agent.providers.openbb_provider import OpenBBProvider, map_symbol
from econ_agent.providers.akshare_provider import AkshareProvider


@pytest.mark.parametrize("ticker,kind,expected", [
    ("600519.SH", "equity", "600519.SS"),
    ("300502.SZ", "equity", "300502.SZ"),
    ("000300.SH", "index", "000300.SS"),
])
def test_ticker(ticker, kind, expected):
    assert map_symbol(ticker, kind) == expected


def req():
    return RequestRow("stock_return", "600519.SH", "equity", "2024-12-30", "2024-12-31")


def test_obb_price_scope(monkeypatch):
    def fetch(**params):
        assert params["adjustment"] == "splits_only" and params["include_actions"]
        assert params["provider"] == "yfinance" and params["symbol"] == "600519.SS"
        data = pd.DataFrame({"Close": [20, 21, 22], "Dividends": [0, 1, 0]},
                            index=pd.date_range("2024-12-30", periods=3, name="date"))
        return NS(to_dataframe=lambda: data)
    monkeypatch.setitem(sys.modules, "openbb", NS(obb=NS(equity=NS(price=NS(historical=fetch)))))
    result = OpenBBProvider().fetch(req())
    assert result.frame.date.tolist() == ["2024-12-30", "2024-12-31"]
    assert result.frame.dividend.tolist() == [0., 1.]


@pytest.mark.parametrize("days", [["2024-12-30"], ["2024-12-31"]*2, ["2025-01-02"]])
def test_short_or_invalid_response_uses_backup(days):
    def provider(name, dates):
        frame = pd.DataFrame({"date":dates, "close":[1.]*len(dates)})
        return NS(name=name, fetch=lambda r: FetchResult(frame, name, "600519.SS", "sample"))
    p = [provider("openbb", days), provider("akshare", ["2024-12-30","2024-12-31"])]
    result, attempts = fetch_with_fallback(req(), p)
    assert not attempts[0]["ok"] and result.provider == "akshare"


def test_akshare_sina_api(monkeypatch):
    def daily(symbol, **kwargs):
        assert symbol == "sh600519"
        return pd.DataFrame({"date":["2024-12-31"], "close":[1.], "volume":[1]})
    monkeypatch.setitem(sys.modules, "akshare", NS(stock_zh_a_hist_sina=daily))
    result = AkshareProvider().fetch(req())
    assert result.endpoint == "ak.stock_zh_a_hist_sina"
    assert result.raw_symbol == "sh600519"
    r = req()
    r.price_basis = "total_return"
    with pytest.raises(ProviderError):
        AkshareProvider().fetch(r)


def test_index_route(monkeypatch):
    def daily(symbol):
        assert symbol == "sh000300"
        return pd.DataFrame({"date":["2024-12-31"], "close":[1.]})
    monkeypatch.setitem(sys.modules, "akshare", NS(index_zh_daily_sina=daily))
    r = RequestRow("market_return", "000300.SH", "index", "2024-12-30", "2024-12-31")
    assert AkshareProvider().fetch(r).endpoint == "ak.index_zh_daily_sina"
