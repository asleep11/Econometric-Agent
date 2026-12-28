"""Shared fixtures for the acceptance suite.

Each test builds a synthetic case directory that mirrors a real
`cases/<case_id>/` folder: case_config.json, data_request.csv, data_manifest.csv
and snapshots in the snapshot store. No network is used.
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from econ_agent import fetch, schemas  # noqa: E402
from econ_agent.case import Case  # noqa: E402


def bdays(end: str, n: int) -> list[str]:
    """n business days ending on `end` (inclusive), ISO strings."""
    return [d.strftime("%Y-%m-%d") for d in pd.bdate_range(end=pd.Timestamp(end), periods=n)]


def price_frame(dates, closes, traded=None, dividend=None) -> pd.DataFrame:
    df = pd.DataFrame({"date": list(dates), "close": [float(c) for c in closes]})
    df["dividend"] = 0.0 if dividend is None else list(dividend)
    df["traded"] = True if traded is None else list(traded)
    return df


def random_returns(n: int, seed: int = 0, beta: float = 1.2, alpha: float = 0.0008,
                   mkt_vol: float = 0.012, idio_vol: float = 0.008):
    rng = np.random.default_rng(seed)
    m = rng.normal(0.0003, mkt_vol, n)
    s = alpha + beta * m + rng.normal(0.0, idio_vol, n)
    return s, m


def closes_from_returns(base: float, rets) -> np.ndarray:
    return base * np.cumprod(np.concatenate([[1.0], 1.0 + np.asarray(rets, dtype=float)]))


def build_case(tmp_path: Path, *, stock_frame: pd.DataFrame, market_frame: pd.DataFrame | None,
               event_date: str, industry_frame: pd.DataFrame | None = None,
               request_industry: bool = False, events: pd.DataFrame | None = None,
               config: dict | None = None, market_failed: bool = False,
               name: str = "case") -> Case:
    root = tmp_path / name
    root.mkdir(parents=True, exist_ok=True)
    cfg = {
        "case_id": name,
        "event_date": event_date,
        "main_window": 120,
        "sensitivity_windows": [60, 250],
        "stock_name": "测试个股",
        "market_name": "测试指数",
    }
    cfg.update(config or {})
    (root / "case_config.json").write_text(json.dumps(cfg, ensure_ascii=False, indent=2), encoding="utf-8")

    start = stock_frame["date"].min() if stock_frame is not None and len(stock_frame) else event_date
    common = dict(frequency="1d", unit="decimal", timezone="Asia/Shanghai", price_basis="price_return",
                  available_by="trading_day_close", provider_preference="openbb,akshare")
    rows = [
        dict(variable="stock_return", instrument="300308.SZ", asset_class="equity", market="SZ",
             start_date=start, end_date=event_date, required=True,
             purpose="被解释变量：个股日收益率", missing_handling="暂停归因并核验代码、停牌及价格口径", **common),
        dict(variable="market_return", instrument="000300.SH", asset_class="index", market="CN",
             start_date=start, end_date=event_date, required=True,
             purpose="市场基准：宽基指数日收益率", missing_handling="只报告个股涨跌，不估计市场贡献", **common),
    ]
    if request_industry or industry_frame is not None:
        rows.append(dict(variable="industry_return", instrument="000300.SH", asset_class="index", market="CN",
                         start_date=start, end_date=event_date, required=False,
                         purpose="行业基准：检查行业共同波动", missing_handling="保留主分析，注明未完成行业检验", **common))
    schemas.write_request(root / "data_request.csv", rows)

    case = Case(root)
    fetch.record_snapshot(case, "stock_return", "300308.SZ", stock_frame, provider="fixture", notes="synthetic")
    if market_frame is not None:
        fetch.record_snapshot(case, "market_return", "000300.SH", market_frame, provider="fixture", notes="synthetic")
    elif market_failed:
        fetch.record_snapshot(case, "market_return", "000300.SH", pd.DataFrame(columns=["date", "close"]),
                              provider="fixture", status="failed", notes="empty response")
    if industry_frame is not None:
        fetch.record_snapshot(case, "industry_return", "000300.SH", industry_frame, provider="fixture", notes="synthetic")
    if events is not None:
        (root / "inputs").mkdir(exist_ok=True)
        events.to_csv(root / "inputs" / "events.csv", index=False)
    return case


@pytest.fixture
def sample_case_122(tmp_path):
    """122 common closes -> 121 return intervals: 120 fit + 1 event. No industry."""
    dates = bdays("2026-12-18", 122)
    s_ret, m_ret = random_returns(121, seed=7)
    stock = price_frame(dates, closes_from_returns(100.0, s_ret))
    market = price_frame(dates, closes_from_returns(4000.0, m_ret))
    case = build_case(tmp_path, stock_frame=stock, market_frame=market, event_date=dates[-1])
    return case, dates
