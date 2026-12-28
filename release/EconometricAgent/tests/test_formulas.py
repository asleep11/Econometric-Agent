import asyncio
import numpy as np
import pandas as pd
import pytest
from econ_agent.agent import research_agent
from econ_agent.agent.llm_client import ModelConfig
from econ_agent.agent.signal_program import signal
from econ_agent.agent.tools import Toolbox, Series
from econ_agent.agent.research_agent import unverified_numbers
from econ_agent.providers import FetchResult
from econ_agent.agent.market_prices import OpenBBProvider, AkshareProvider

Q = "探究中证500 月度交易策略"


@pytest.fixture
def daily(monkeypatch):
    d = pd.bdate_range("2010-01-01", "2026-12-22")
    x = 100 * np.exp(np.cumsum(np.random.default_rng(12).normal(0.0002, 0.01, len(d))))
    df = pd.DataFrame({"date": d.strftime("%Y-%m-%d"), "value": x})
    monkeypatch.setattr(OpenBBProvider, "available", staticmethod(lambda: False))
    monkeypatch.setattr(AkshareProvider, "available", staticmethod(lambda: True))
    monkeypatch.setattr(
        AkshareProvider,
        "fetch",
        lambda self, req: FetchResult(df.rename(columns={"value": "close"}), "akshare", "sh000905", "mock"),
    )
    return df


@pytest.mark.parametrize(
    "code",
    [
        "lag(close,-1)",
        "close.shift(-1)",
        "close[0]",
        "open('abc')",
        "import sys\n1",
        "2",
        "__import__('os')",
        "x=1\nx=0\nx",
    ],
)
def test_block(code):
    with pytest.raises(ValueError):
        signal(code, pd.Series([1.0, 2.0, 3.0]))


def test_transform(daily, tmp_path):
    tb = Toolbox(tmp_path, tmp_path / "tools", offline=True)
    tb._new_handle(Series("", "指数", "点", "daily", "test", daily))
    r = tb.run("derive_series", dict(series=["s1"], program="x1 / lag(x1,1) - 1", label="收益", unit="小数"))
    assert r["ok"] and r["rows"] == len(daily) - 1
    assert r["last"] == pytest.approx(daily.value.pct_change().iloc[-1], abs=1e-6)


def test_ordinary_numbers():
    assert not unverified_numbers("### 3.1 月度动量\n### 3.3 风控", set(), Q)
    assert unverified_numbers("年化为3.1%，回撤8%。", set(), Q) == ["3.1", "8"]
    assert unverified_numbers("收益为3.1%", {"-3.1"}, Q)


def test_local_repair_preserves_supported(tmp_path, monkeypatch):
    async def fake(*a, **kw):
        return dict(content="相关关系不能证明因果。年化收益为8%。", tool_calls=[])

    monkeypatch.setattr(research_agent, "call_model", fake)
    obj = research_agent.ResearchAgent(ModelConfig(protocol="openai", model="fake"), tmp_path, offline=True)
    out = asyncio.run(obj.run("相关性和因果怎么区分"))
    assert "相关关系不能证明因果" in out["answer"] and "8%" not in out["answer"]
