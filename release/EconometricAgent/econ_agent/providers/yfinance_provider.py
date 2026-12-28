"""Direct yfinance fallback adapter (works without full OpenBB stack)."""
from __future__ import annotations

import importlib.metadata

import pandas as pd

from . import FetchResult, ProviderError, RequestRow, module_available
from .openbb_provider import map_symbol, normalize_frame


def _version() -> str:
    try:
        return f"yfinance=={importlib.metadata.version('yfinance')}"
    except importlib.metadata.PackageNotFoundError:
        return "unknown"


class YFinanceProvider:
    name = "yfinance"

    @staticmethod
    def available() -> bool:
        return module_available("yfinance")

    def fetch(self, req: RequestRow) -> FetchResult:
        if req.asset_class not in ("equity", "index"):
            raise ProviderError("unsupported", f"asset_class {req.asset_class!r} not supported")
        if req.frequency not in ("1d", "daily"):
            raise ProviderError("unsupported", f"frequency {req.frequency!r} not supported")
        symbol = map_symbol(req.instrument, req.asset_class)
        try:
            import yfinance as yf  # type: ignore
        except Exception as exc:  # noqa: BLE001
            raise ProviderError("unavailable", f"yfinance import failed: {type(exc).__name__}: {str(exc)[:200]}")

        try:
            tkr = yf.Ticker(symbol)
            # yfinance end is exclusive; add 1 day so event_date T is included
            end_plus = (pd.Timestamp(req.end_date) + pd.Timedelta(days=1)).strftime("%Y-%m-%d")
            raw = tkr.history(start=req.start_date, end=end_plus, auto_adjust=False)
        except Exception as exc:  # noqa: BLE001
            raise ProviderError("request_failed", f"{type(exc).__name__}: {str(exc)[:200]}")

        if raw is None or len(raw) == 0:
            raise ProviderError("empty", f"yfinance returned no rows for {symbol}")
        df = raw.copy()
        df.columns = [str(c).strip().lower() for c in df.columns]
        if "dividends" in df.columns and "dividend" not in df.columns:
            df = df.rename(columns={"dividends": "dividend"})
        frame = normalize_frame(df, req.asset_class)
        frame = frame[(frame["date"] >= req.start_date) & (frame["date"] <= req.end_date)].reset_index(drop=True)
        return FetchResult(
            frame=frame, provider="yfinance", raw_symbol=symbol, endpoint="yf.Ticker.history",
            params=dict(symbol=symbol, start_date=req.start_date, end_date=req.end_date),
            extension_version=_version(), available_at_basis="trading_day_close",
            license_scope="provider_terms:yfinance",
        )
