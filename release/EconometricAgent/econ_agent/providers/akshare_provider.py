"""akshare fallback adapter.

Used when OpenBB is unavailable, lacks coverage, or fails the coverage check
(e.g. OpenBB/yfinance currently returns only the latest row for CSI 300).
"""
from __future__ import annotations

import importlib.metadata

import pandas as pd

from . import FetchResult, ProviderError, RequestRow, module_available


def _version() -> str:
    try:
        return f"akshare=={importlib.metadata.version('akshare')}"
    except importlib.metadata.PackageNotFoundError:
        return "unknown"


def map_symbol(instrument: str, asset_class: str) -> str:
    sym = instrument.strip().upper()
    code, _, exchange = sym.partition(".")
    if asset_class == "equity":
        return code  # ak.stock_zh_a_hist wants the bare 6-digit code
    if asset_class == "index":
        if exchange == "SW":
            return code  # Shenwan industry index, e.g. 801770 -> ak.index_hist_sw
        if exchange not in ("SH", "SZ"):
            raise ProviderError("unsupported_symbol", f"cannot map index symbol {instrument!r} for akshare")
        return exchange.lower() + code  # e.g. sh000300
    raise ProviderError("unsupported", f"asset_class {asset_class!r} not supported by akshare adapter")


class AkshareProvider:
    name = "akshare"

    @staticmethod
    def available() -> bool:
        return module_available("akshare")

    def fetch(self, req: RequestRow) -> FetchResult:
        if req.asset_class not in ("equity", "index"):
            raise ProviderError("unsupported", f"asset_class {req.asset_class!r} not supported")
        if req.frequency not in ("1d", "daily"):
            raise ProviderError("unsupported", f"frequency {req.frequency!r} not supported")
        if req.asset_class == "equity" and req.price_basis == "total_return":
            raise ProviderError("unsupported", "akshare equity daily history is price-return only")
        symbol = map_symbol(req.instrument, req.asset_class)
        try:
            import akshare as ak
        except Exception as exc:  # noqa: BLE001
            raise ProviderError("unavailable", f"akshare import failed: {type(exc).__name__}: {str(exc)[:200]}")

        if req.asset_class == "equity":
            dates = dict(start_date=req.start_date.replace("-", ""),
                         end_date=req.end_date.replace("-", ""), adjust="")
            endpoint = "stock_zh_a_hist_em" if hasattr(ak, "stock_zh_a_hist_em") else "stock_zh_a_hist"
            try:
                raw = getattr(ak, endpoint)(symbol=symbol, period="daily", **dates)
                if raw is None or raw.empty:
                    raise ValueError("empty response")
            except Exception:
                endpoint = "stock_zh_a_hist_sina" if hasattr(ak, "stock_zh_a_hist_sina") else "stock_zh_a_daily"
                exchange = req.instrument.split(".")[-1].lower()
                if exchange not in ("sh", "sz", "bj"):
                    raise ProviderError("unsupported_symbol", symbol)
                symbol = exchange + symbol
                raw = getattr(ak, endpoint)(symbol=symbol, **dates)
            if raw is None or raw.empty:
                raise ProviderError("empty", symbol)
            raw = raw.rename(columns={
                "日期": "date", "开盘": "open", "收盘": "close", "最高": "high", "最低": "low",
                "成交量": "volume", "成交额": "amount", "振幅": "amplitude",
                "涨跌幅": "pct_chg", "换手率": "turnover",
            })
            frame = pd.DataFrame({
                "date": pd.to_datetime(raw["date"]).dt.strftime("%Y-%m-%d"),
                "close": pd.to_numeric(raw["close"], errors="coerce").astype(float),
                "dividend": 0.0,
                "traded": pd.to_numeric(raw["volume"], errors="coerce").fillna(0.0) > 0,
            })
            for col in ("open", "high", "low", "volume", "amount", "turnover", "amplitude", "pct_chg"):
                if col in raw.columns:
                    frame[col] = pd.to_numeric(raw[col], errors="coerce").astype(float).to_numpy()
        elif req.instrument.strip().upper().endswith(".SW"):
            endpoint = "index_hist_sw"
            try:
                raw = ak.index_hist_sw(symbol=symbol, period="day")
            except Exception as exc:  # noqa: BLE001
                raise ProviderError("request_failed", f"{type(exc).__name__}: {str(exc)[:200]}")
            if raw is None or len(raw) == 0:
                raise ProviderError("empty", f"akshare returned no rows for {symbol}")
            raw = raw.copy()
            raw["date"] = pd.to_datetime(raw["日期"]).dt.strftime("%Y-%m-%d")
            raw = raw[(raw["date"] >= req.start_date) & (raw["date"] <= req.end_date)]
            close = pd.to_numeric(raw["收盘"], errors="coerce").astype(float)
            frame = pd.DataFrame({
                "date": raw["date"].to_numpy(), "close": close.to_numpy(),
                "dividend": 0.0, "traded": close.notna().to_numpy(),
            })
            for cn_col, en_col in (("开盘", "open"), ("最高", "high"), ("最低", "low"), ("成交量", "volume"), ("成交额", "amount")):
                if cn_col in raw.columns:
                    frame[en_col] = pd.to_numeric(raw[cn_col], errors="coerce").astype(float).to_numpy()
        else:
            endpoint = "index_zh_daily_sina" if hasattr(ak, "index_zh_daily_sina") else "stock_zh_index_daily"
            try:
                raw = getattr(ak, endpoint)(symbol=symbol)
            except Exception as exc:  # noqa: BLE001
                raise ProviderError("request_failed", f"{type(exc).__name__}: {str(exc)[:200]}")
            if raw is None or len(raw) == 0:
                raise ProviderError("empty", f"akshare returned no rows for {symbol}")
            raw = raw.copy()
            raw["date"] = pd.to_datetime(raw["date"]).dt.strftime("%Y-%m-%d")
            raw = raw[(raw["date"] >= req.start_date) & (raw["date"] <= req.end_date)]
            frame = pd.DataFrame({
                "date": raw["date"],
                "close": pd.to_numeric(raw["close"], errors="coerce").astype(float),
                "dividend": 0.0,
                "traded": pd.to_numeric(raw["close"], errors="coerce").notna(),
            })
            for col in ("open", "high", "low", "volume", "amount"):
                if col in raw.columns:
                    frame[col] = pd.to_numeric(raw[col], errors="coerce").astype(float)

        frame = frame.sort_values("date").reset_index(drop=True)
        return FetchResult(
            frame=frame, provider="akshare", raw_symbol=symbol, endpoint=f"ak.{endpoint}",
            params=dict(symbol=symbol, start_date=req.start_date, end_date=req.end_date),
            extension_version=_version(), available_at_basis="trading_day_close",
            license_scope="public_web:akshare",
        )
