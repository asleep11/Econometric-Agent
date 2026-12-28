"""OpenBB Open Data Platform adapter (first choice for live data)."""
from __future__ import annotations

import importlib.metadata

import pandas as pd

from . import FetchResult, ProviderError, RequestRow, module_available


def _version(pkg: str) -> str:
    try:
        return importlib.metadata.version(pkg)
    except importlib.metadata.PackageNotFoundError:
        return "unknown"


def map_symbol(instrument: str, asset_class: str) -> str:
    """Map our canonical symbol (300308.SZ / 000300.SH) to OpenBB's (yfinance) form."""
    sym = instrument.strip().upper()
    if asset_class == "index":
        if sym.endswith(".SH"):
            return sym[:-3] + ".SS"
        if sym.endswith((".SZ", ".SS")):
            return sym
        raise ProviderError("unsupported_symbol", f"cannot map index symbol {instrument!r} for OpenBB")
    if asset_class == "equity":
        return sym[:-3] + ".SS" if sym.endswith(".SH") else sym
    raise ProviderError("unsupported", f"asset_class {asset_class!r} not supported by OpenBB price adapter")


def normalize_frame(df: pd.DataFrame, asset_class: str) -> pd.DataFrame:
    out = df.copy()
    out.columns = [str(c).strip().lower() for c in out.columns]
    if "dividends" in out and "dividend" not in out:
        out = out.rename(columns={"dividends":"dividend"})
    if "date" not in out.columns:
        out = out.reset_index()
        first = out.columns[0]
        out = out.rename(columns={first: "date"})
    out["date"] = pd.to_datetime(out["date"]).dt.strftime("%Y-%m-%d")
    if "close" in out.columns:
        out["close"] = pd.to_numeric(out["close"], errors="coerce").astype(float)
    else:
        out["close"] = pd.Series(float("nan"), index=out.index, dtype=float)
    if "dividend" in out.columns:
        out["dividend"] = pd.to_numeric(out["dividend"], errors="coerce").fillna(0.0).astype(float)
    else:
        out["dividend"] = pd.Series(0.0, index=out.index, dtype=float)
    if asset_class == "equity" and "volume" in out.columns:
        vol = pd.to_numeric(out["volume"], errors="coerce").fillna(0.0)
        out["traded"] = out["close"].notna() & (vol > 0)
    else:
        out["traded"] = out["close"].notna()
    return out[["date", "close", "dividend", "traded"]].sort_values("date").reset_index(drop=True)


class OpenBBProvider:
    name = "openbb"

    @staticmethod
    def available() -> bool:
        return all(module_available(m) for m in ("openbb", "openbb_equity", "openbb_index", "openbb_yfinance"))

    def fetch(self, req: RequestRow) -> FetchResult:
        if req.asset_class not in ("equity", "index"):
            raise ProviderError("unsupported", f"asset_class {req.asset_class!r} not supported")
        if req.frequency not in ("1d", "daily"):
            raise ProviderError("unsupported", f"frequency {req.frequency!r} not supported")
        symbol = map_symbol(req.instrument, req.asset_class)
        try:
            from openbb import obb
        except Exception as exc:  # noqa: BLE001
            raise ProviderError("unavailable", f"openbb import failed: {type(exc).__name__}: {str(exc)[:200]}")

        kwargs = dict(symbol=symbol, start_date=req.start_date, end_date=req.end_date, provider="yfinance")
        try:
            # openbb-yfinance 2.1 index.historical filters symbols through INDICES.
            # Mainland index tickers such as 000905.SS need the unrestricted
            # historical endpoint. Preserve the instrument, units and asset class.
            if req.asset_class == "equity" or symbol.endswith((".SS", ".SZ")):
                endpoint = "equity.price.historical"
                kwargs.update(adjustment="splits_only", include_actions=True)
                response = obb.equity.price.historical(**kwargs)
            else:
                endpoint = "index.price.historical"
                response = obb.index.price.historical(**kwargs)
        except Exception as exc:  # noqa: BLE001
            raise ProviderError("request_failed", f"{type(exc).__name__}: {str(exc)[:200]}")

        try:
            df = response.to_dataframe()
        except Exception as exc:  # noqa: BLE001
            raise ProviderError("request_failed", f"cannot convert response: {exc}")
        if df is None or len(df) == 0:
            raise ProviderError("empty", f"OpenBB returned no rows for {symbol}")

        if "symbol" in df and not df["symbol"].astype(str).str.upper().eq(symbol).all():
            raise ProviderError("symbol_mismatch", f"unexpected instrument for {symbol}")
        if req.price_basis == "total_return" and req.asset_class == "equity" and not {"dividend", "dividends"}.intersection(df.columns.str.lower()):
            raise ProviderError("missing_actions", "dividend data absent")
        frame = normalize_frame(df, req.asset_class)
        frame = frame.loc[frame["date"].between(req.start_date, req.end_date)].reset_index(drop=True)
        if frame.date.duplicated().any():
            raise ProviderError("duplicate_dates", symbol)
        version = f"openbb=={_version('openbb')};openbb-yfinance=={_version('openbb-yfinance')}"
        return FetchResult(
            frame=frame, provider="openbb", raw_symbol=symbol, endpoint=f"obb.{endpoint}",
            params=kwargs,
            extension_version=version, available_at_basis="trading_day_close",
            license_scope="provider_terms:yfinance",
        )
