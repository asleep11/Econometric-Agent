"""Tests for Daily Mode visual & multi-model quantitative insights:
- 5-model forecasting (OLS, ARMA/ARIMA, Decision Tree, Random Forest, RBF-SVR)
- Periodicity/seasonality (FFT + ACF), OLS-HAC trend, and K-Means++ regime clustering
- Market overview ('今天股市如何': core indices, fund flow, volume ratio, volatility, Beta, 4-panel PNG)
- Stock diagnosis ('问个股': belonging industry trend, market CAPM Alpha/Beta, 2-factor decomposition, 4-panel PNG)
- Housing price (defaults to 全国 when no city specified; switches to city when named)
- Clothing price volatility ('衣服价格波动': NBS clothing CPI YoY% conversion + seasonal cycle + forecast)
- Bond yield multi-model forecast & ResearchAgent tool integration
"""
from __future__ import annotations

import asyncio
import datetime as dt
import json
import math
import re
from types import SimpleNamespace

import numpy as np
import pandas as pd
from starlette.testclient import TestClient

from econ_agent import daily, daily_ml
from econ_agent.agent import research_agent
from econ_agent.agent.llm_client import ModelConfig
from econ_agent.agent.research_agent import ResearchAgent
from econ_agent.datahub import fetchers
from econ_agent.server import create_app

TODAY = dt.date(2026, 12, 22)


def test_daily_ml_suite_periodicity_trend_clustering_and_5_models():
    rng = np.random.default_rng(123)
    n = 72  # 6 years of monthly data
    dates = pd.date_range("2021-01-31", periods=n, freq="ME").strftime("%Y-%m-%d").tolist()
    t = np.arange(n, dtype=float)
    # Strong upward trend + 12-month seasonal cycle
    y = 100.0 + 0.35 * t + 2.8 * np.sin(2.0 * math.pi * t / 12.0) + rng.normal(0.0, 0.35, n)

    tc = daily_ml.analyze_trend_and_cycle(y, dates, frequency="monthly")
    assert tc["trend_direction"] == "显著上升趋势"
    assert tc["has_periodicity"] is True
    assert 10.5 <= (tc["dominant_period"] or 0) <= 13.5
    assert tc["seasonal_strength_pct"] > 40.0

    reg = daily_ml.kmeans_regimes(y, dates, k=3)
    assert reg["ok"] is True and reg["k"] == 3
    assert reg["current_regime"] in {c["name"] for c in reg["clusters"]}

    fc = daily_ml.run_multimodel_forecast(y, dates, frequency="monthly", horizon=4)
    assert fc["ok"] is True and fc["horizon"] == 4
    models_seen = {b["raw_model"] for b in fc["leaderboard"]}
    assert models_seen == {"OLS 计量回归", "ARMA/ARIMA 时序", "决策树 (CART)", "随机森林 (RF)", "支持向量机 (SVR)"}
    assert len(fc["forecast"]) == 4
    for step in fc["forecast"]:
        assert step["ci95_low"] < step["point"] < step["ci95_high"]


def _mock_market_ak(rng: np.random.Generator):
    dates = pd.bdate_range("2026-07-01", "2026-12-22")
    m = len(dates)
    base_ret = rng.normal(0.0006, 0.011, m)

    def index_zh_daily_sina(symbol: str):
        beta_map = {
            "sh000300": 1.0,
            "sh000001": 0.82,
            "sz399001": 1.15,
            "sz399006": 1.45,
            "sh000905": 1.22,
            "sh000688": 1.55,
        }
        b = beta_map.get(symbol, 1.0)
        r = b * base_ret + rng.normal(0.0, 0.003, m)
        r[-1] = 0.012 * b
        close = 3200.0 * np.cumprod(1.0 + r)
        vol = rng.uniform(2.5e10, 4.0e10, m)
        vol[-1] = 4.8e10  # volume expansion on latest day
        return pd.DataFrame({
            "date": dates.strftime("%Y-%m-%d"),
            "open": close * 0.996,
            "high": close * 1.008,
            "low": close * 0.991,
            "close": close,
            "volume": vol,
        })

    def stock_fund_flow_market_em():
        sub_d = dates[-30:]
        net = np.linspace(-8e9, 1.56e10, len(sub_d))
        return pd.DataFrame({
            "日期": sub_d.strftime("%Y-%m-%d"),
            "主力净流入-净额": net,
            "主力净流入-净占比": np.linspace(-2.1, 3.8, len(sub_d)),
            "超大单净流入-净额": net * 0.65,
            "大单净流入-净额": net * 0.35,
            "中单净流入-净额": -net * 0.4,
            "小单净流入-净额": -net * 0.6,
        })

    return SimpleNamespace(
        index_zh_daily_sina=index_zh_daily_sina,
        stock_fund_flow_market_em=stock_fund_flow_market_em,
    )


def test_daily_market_overview_via_http_and_chart(tmp_path, monkeypatch):
    monkeypatch.delenv("ECON_AGENT_NO_NETWORK", raising=False)
    fake_ak = _mock_market_ak(np.random.default_rng(7))
    monkeypatch.setattr(fetchers, "_ak", lambda: fake_ak)

    app = TestClient(create_app(project_root=tmp_path))
    r = app.post("/api/chat", json={"message": "今天股市如何？", "mode": "daily", "offline": False}).json()
    assert r["result"] == "complete", r
    reply = r["reply"]
    assert "今日股市全景结论" in reply
    assert "上证指数" in reply and "沪深300" in reply and "科创50" in reply
    assert "大盘资金流向" in reply and "净流入" in reply
    assert "Beta" in reply and "年化波动率" in reply

    m_fig = re.search(r"\(/api/hub/(daily_[0-9_a-f]+)/figure/(f\d+)\)", reply)
    assert m_fig, f"Missing figure URL in reply: {reply}"
    img_resp = app.get(f"/api/hub/{m_fig.group(1)}/figure/{m_fig.group(2)}")
    assert img_resp.status_code == 200
    assert img_resp.content[:4] == b"\x89PNG"


def test_daily_stock_diagnosis_industry_and_alpha_beta(tmp_path, monkeypatch):
    monkeypatch.delenv("ECON_AGENT_NO_NETWORK", raising=False)
    rng = np.random.default_rng(99)
    dates = pd.bdate_range("2026-04-01", "2026-12-22")
    m = len(dates)
    r_mkt = rng.normal(0.0003, 0.011, m)
    r_ind = 0.9 * r_mkt + rng.normal(0.0004, 0.007, m)
    # Positive daily alpha +0.12%/day and beta ~ 0.85
    r_stk = 0.0012 + 0.85 * r_mkt + 0.45 * (r_ind - 0.9 * r_mkt) + rng.normal(0.0, 0.006, m)

    mkt_close = 3800.0 * np.cumprod(1.0 + r_mkt)
    ind_close = 1200.0 * np.cumprod(1.0 + r_ind)
    stk_close = 1500.0 * np.cumprod(1.0 + r_stk)

    def stock_individual_info_em(symbol: str):
        return pd.DataFrame({"item": ["股票简称", "行业"], "value": ["贵州茅台", "酿酒行业"]})

    def stock_board_industry_hist_em(symbol: str, start_date: str, end_date: str, period: str = "日k", adjust: str = "qfq"):
        assert symbol == "酿酒行业"
        return pd.DataFrame({"日期": dates.strftime("%Y-%m-%d"), "收盘": ind_close})

    def index_zh_daily_sina(symbol: str):
        return pd.DataFrame({"date": dates.strftime("%Y-%m-%d"), "close": mkt_close, "volume": np.full(m, 3e10)})

    monkeypatch.setattr(fetchers, "_ak", lambda: SimpleNamespace(
        stock_individual_info_em=stock_individual_info_em,
        stock_board_industry_hist_em=stock_board_industry_hist_em,
        index_zh_daily_sina=index_zh_daily_sina,
    ))
    monkeypatch.setattr(
        daily,
        "daily_prices",
        lambda sym, kind, start, end, prov="auto": (
            pd.DataFrame({"date": dates.strftime("%Y-%m-%d"), "value": stk_close}),
            {"provider": "akshare", "basis": "前复权"},
        ),
    )

    app = TestClient(create_app(project_root=tmp_path))
    r = app.post("/api/chat", json={
        "message": "帮我看看贵州茅台所属行业走势以及相对于大盘的alpha",
        "mode": "daily",
        "offline": False,
    }).json()
    assert r["result"] == "complete", r
    reply = r["reply"]
    assert "贵州茅台" in reply and "600519.SH" in reply
    assert "酿酒行业（行业板块）" in reply
    assert "Alpha" in reply and "Beta" in reply
    assert "大盘+行业双因子拆解" in reply

    m_fig = re.search(r"\(/api/hub/(daily_[0-9_a-f]+)/figure/(f\d+)\)", reply)
    assert m_fig
    assert app.get(f"/api/hub/{m_fig.group(1)}/figure/{m_fig.group(2)}").content[:4] == b"\x89PNG"


def test_daily_housing_defaults_to_national_and_city_override(tmp_path, monkeypatch):
    monkeypatch.delenv("ECON_AGENT_NO_NETWORK", raising=False)
    months = pd.date_range("2021-01-31", periods=71, freq="ME")
    t = np.arange(len(months), dtype=float)

    def macro_china_new_house_price(city_first: str = "北京", city_second: str = "上海"):
        rows = []
        for idx_c, city in enumerate((city_first, city_second)):
            offset = 4.0 if city == "上海" else (-2.0 if city == "武汉" else 0.5 * idx_c)
            vals = 100.0 + offset + 0.12 * t + 0.9 * np.sin(2 * math.pi * t / 12.0)
            for d, v in zip(months, vals):
                rows.append({
                    "日期": d.strftime("%Y-%m-%d"),
                    "城市": city,
                    "新建商品住宅价格指数-定基": v,
                    "新建商品住宅价格指数-同比": 101.2,
                })
        return pd.DataFrame(rows)

    monkeypatch.setattr(fetchers, "_ak", lambda: SimpleNamespace(macro_china_new_house_price=macro_china_new_house_price))
    app = TestClient(create_app(project_root=tmp_path))

    # 1. No city mentioned -> defaults to 全国
    r_nat = app.post("/api/chat", json={
        "message": "房价走势如何？请做走势回归并对未来做出预测",
        "mode": "daily",
        "offline": False,
    }).json()
    assert r_nat["result"] == "complete", r_nat
    assert "全国口径" in r_nat["reply"] and "全国重点城市新建商品住宅价格定基指数" in r_nat["reply"]
    assert "随机森林" in r_nat["reply"] and "支持向量机" in r_nat["reply"] and "决策树" in r_nat["reply"]

    # 2. Specific city mentioned -> uses 上海
    r_sh = app.post("/api/chat", json={
        "message": "上海房价走势回归与未来预测",
        "mode": "daily",
        "offline": False,
    }).json()
    assert r_sh["result"] == "complete", r_sh
    assert "上海新建商品住宅价格定基指数" in r_sh["reply"]


def test_daily_clothing_price_and_bond_yield_forecast(tmp_path, monkeypatch):
    monkeypatch.delenv("ECON_AGENT_NO_NETWORK", raising=False)
    months = pd.date_range("2021-01-31", periods=71, freq="ME")
    t = np.arange(len(months), dtype=float)
    # NBS index where 100 = same month last year -> should become ~ +1.5% YoY, never 101.5%!
    clothing_idx = 101.5 + 0.02 * t + 1.4 * np.cos(2 * math.pi * t / 12.0)

    def fake_nbs_cpi(start, end, category_keyword="衣着", as_yoy_pct=True):
        vals = clothing_idx - 100.0 if as_yoy_pct else clothing_idx
        return pd.DataFrame({"date": months.strftime("%Y-%m-%d"), "value": vals})

    bdays = pd.bdate_range("2025-01-01", "2026-12-22")
    tb = np.arange(len(bdays), dtype=float)
    cgb_vals = 2.15 - 0.0008 * tb + 0.04 * np.sin(2 * math.pi * tb / 20.0)

    monkeypatch.setitem(fetchers.REGISTRY, "nbs_cpi_category", fake_nbs_cpi)
    monkeypatch.setitem(fetchers.REGISTRY, "cgb_curve",
                        lambda s, e, **k: pd.DataFrame({"date": bdays.strftime("%Y-%m-%d"), "value": cgb_vals}))
    monkeypatch.setitem(fetchers.REGISTRY, "em_cn_us_yield",
                        lambda s, e, **k: pd.DataFrame({"date": bdays.strftime("%Y-%m-%d"), "value": cgb_vals}))

    app = TestClient(create_app(project_root=tmp_path))

    r_cloth = app.post("/api/chat", json={
        "message": "衣服价格波动如何？请判断周期性和趋势性并预测未来",
        "mode": "daily",
        "offline": False,
    }).json()
    assert r_cloth["result"] == "complete", r_cloth
    assert "衣着类CPI同比" in r_cloth["reply"]
    assert "周期" in r_cloth["reply"] and "K-Means" in r_cloth["reply"]
    assert "101." not in r_cloth["reply"]

    r_bond = app.post("/api/chat", json={
        "message": "10年期国债收益率走势如何？判断趋势周期并用多模型预测",
        "mode": "daily",
        "offline": False,
    }).json()
    assert r_bond["result"] == "complete", r_bond
    assert "中国10年期国债收益率" in r_bond["reply"]
    m_fig = re.search(r"\(/api/hub/(daily_[0-9_a-f]+)/figure/(f\d+)\)", r_bond["reply"])
    assert m_fig and app.get(f"/api/hub/{m_fig.group(1)}/figure/{m_fig.group(2)}").status_code == 200


def test_research_agent_daily_tools_integration(tmp_path, monkeypatch):
    monkeypatch.delenv("ECON_AGENT_NO_NETWORK", raising=False)
    fake_ak = _mock_market_ak(np.random.default_rng(11))
    monkeypatch.setattr(fetchers, "_ak", lambda: fake_ak)

    steps = iter([
        {"tools": [("market_overview", {"days": 60})]},
        {"final": lambda res: (
            f"今日A股整体偏强，上证指数最新收于 {res[0]['indices'][0]['close']} 点"
            f"（单日 {res[0]['indices'][0]['ret_1d_pct']}%），两市主力资金净流入 {res[0]['fund_flow']['main_net_yi']} 亿元。\n\n"
            f"![股市全景](figure:{res[0]['figure']})"
        )},
    ])

    async def fake_llm(cfg, msgs, tools, *, state, **kw):
        tool_names = {t["name"] for t in tools}
        if tools:
            assert {"market_overview", "stock_alpha_diagnosis", "smart_forecast_analyze"} <= tool_names
        st = next(steps)
        if "tools" in st:
            return {"content": "", "tool_calls": [{"id": "c0", "name": n, "arguments": a} for n, a in st["tools"]]}
        tool_outputs = [json.loads(m["content"]) for m in msgs if m["role"] == "tool"]
        return {"content": st["final"](tool_outputs), "tool_calls": []}

    monkeypatch.setattr(research_agent, "call_model", fake_llm)
    cfg = ModelConfig(protocol="openai", model="mock", base_url="https://mock.local/v1", name="Mock")
    agent = ResearchAgent(cfg, tmp_path, offline=False, mode="daily", today=TODAY)
    out = asyncio.run(agent.run("今天股市如何？"))
    assert out["status"] == "complete", out
    assert f"/api/hub/{out['run_id']}/figure/f1" in out["answer"]
    assert (tmp_path / "hub_runs" / out["run_id"] / "figures" / "f1.png").is_file()
