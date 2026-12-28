import json
import sys
from types import SimpleNamespace
import pandas as pd
import pytest
from econ_agent.agent.tools import Toolbox
from econ_agent.agent.market_prices import OpenBBProvider, AkshareProvider
from econ_agent.providers import FetchResult

Q = dict(id="index:sh000905", start="2024-03-04", end="2024-03-31")

@pytest.fixture
def tb(tmp_path,monkeypatch):
    for cls in [OpenBBProvider, AkshareProvider]:
        monkeypatch.setattr(cls, "available", staticmethod(lambda: True))
    monkeypatch.setattr(AkshareProvider, "fetch", lambda *_: pytest.fail("Unexpected fallback"))
    obj = Toolbox(tmp_path,tmp_path/"run",offline=False)
    obj.frame = pd.DataFrame(dict(date=pd.bdate_range(Q["start"],Q["end"]),close=range(100,120)))
    return obj

@pytest.mark.parametrize("key,symbol,asset", [("index:sh000905","000905.SS","index"),
                                             ("stock:300308.SZ","300308.SZ","equity")])
def test_request(tb,monkeypatch,key,symbol,asset):
    def historical(**kw):
        assert kw["symbol"] == symbol and kw["provider"] == "yfinance"
        return SimpleNamespace(to_dataframe=lambda:tb.frame)
    ns=SimpleNamespace
    monkeypatch.setitem(sys.modules,"openbb",ns(obb=ns(equity=ns(price=ns(historical=historical)))))
    result=tb.run("get_series",dict(Q,id=key))
    assert result["ok"] and result["rows"]==20 and result["last"]==119
    assert (tb.run_dir/"s1.csv").exists()
    assert json.loads((tb.run_dir/"tool_log.json").read_text())[0]["market_data"]["provider"]=="openbb"

def test_coverage(tb,monkeypatch):
    monkeypatch.setattr(OpenBBProvider,"fetch",lambda *_:FetchResult(tb.frame.tail(1),"openbb","x","mock"))
    assert not tb.run("get_series",dict(Q,provider="openbb"))["ok"]
    monkeypatch.setattr(AkshareProvider,"fetch",lambda *_:FetchResult(tb.frame,"akshare","x","mock"))
    res=tb.run("get_series",Q)
    assert res["market_data"]["provider"]=="akshare"
    assert res["market_data"]["attempts"][0]["reason"]=="coverage_insufficient"

def test_offline(tb,monkeypatch):
    monkeypatch.setattr(OpenBBProvider,"fetch",lambda *_:pytest.fail("offline network"))
    tb.offline=True
    assert not tb.run("get_series",Q)["ok"] and tb.network_calls==0

def test_missing(tb,monkeypatch):
    monkeypatch.setattr(OpenBBProvider,"available",staticmethod(lambda:False))
    assert not tb.run("get_series",dict(Q,provider="openbb"))["ok"]
    assert not tb.run("get_series",dict(Q,id="cgb_10y",provider="openbb"))["ok"]
    assert tb.network_calls==0
