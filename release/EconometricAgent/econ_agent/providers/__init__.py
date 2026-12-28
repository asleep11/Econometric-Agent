"""Data-provider protocol, coverage checks, and OpenBB-first fallback logic."""
from __future__ import annotations

import importlib.util
import math
from dataclasses import dataclass, field
from typing import Any, Protocol

import numpy as np
import pandas as pd


class ProviderError(Exception):
    def __init__(self, kind: str, message: str):
        super().__init__(f"{kind}: {message}")
        self.kind = kind
        self.message = message


@dataclass
class RequestRow:
    variable: str
    instrument: str
    asset_class: str
    start_date: str
    end_date: str
    price_basis: str = "price_return"
    frequency: str = "1d"
    timezone: str = "Asia/Shanghai"
    required: bool = True
    provider_preference: str = "openbb,akshare"

    @classmethod
    def from_series(cls, row: pd.Series) -> "RequestRow":
        return cls(
            variable=str(row["variable"]),
            instrument=str(row["instrument"]),
            asset_class=str(row["asset_class"]),
            start_date=str(row["start_date"]),
            end_date=str(row["end_date"]),
            price_basis=str(row.get("price_basis") or "price_return"),
            frequency=str(row.get("frequency") or "1d"),
            timezone=str(row.get("timezone") or "Asia/Shanghai"),
            required=bool(row.get("required", True)),
            provider_preference=str(row.get("provider_preference") or "openbb,akshare"),
        )

    def provider_order(self) -> list[str]:
        return [p.strip().lower() for p in str(self.provider_preference).split(",") if p.strip()]


@dataclass
class FetchResult:
    frame: pd.DataFrame
    provider: str
    raw_symbol: str
    endpoint: str
    params: dict = field(default_factory=dict)
    extension_version: str = ""
    available_at_basis: str = "trading_day_close"
    license_scope: str = "provider_terms"
    notes: str = ""


class Provider(Protocol):
    name: str

    def fetch(self, req: RequestRow) -> FetchResult:  # pragma: no cover - protocol
        ...


def business_days_between(start: str, end: str) -> int:
    return int(np.busday_count(np.datetime64(start), np.datetime64(end))) + 1


def coverage_problem(frame: pd.DataFrame | None, start: str, end: str,
                     min_ratio: float = 0.5) -> str | None:
    """Return why a response is unusable for the requested span, or None if OK.

    Catches the failure mode seen with OpenBB/yfinance on CSI 300: the request
    succeeds but only the latest row comes back.
    """
    if frame is None or len(frame) == 0:
        return "empty response"
    if "close" not in frame.columns or "date" not in frame.columns:
        return "malformed response: missing date/close columns"
    f = frame.dropna(subset=["close"])
    if len(f) == 0:
        return "empty response (no valid close)"
    expected = business_days_between(start, end)
    need = max(1, math.ceil(min_ratio * expected))
    if len(f) < need:
        return f"coverage_insufficient: got {len(f)} rows, need >= {need} for {start}..{end}"
    dates = pd.to_datetime(f["date"])
    if dates.min().normalize() > pd.Timestamp(start) + pd.Timedelta(days=14) and expected > 30:
        return f"coverage_insufficient: series starts {dates.min().date()}, requested from {start}"
    if (pd.Timestamp(end) - dates.max().normalize()).days > 10:
        return f"coverage_insufficient: series ends {dates.max().date()}, requested through {end}"
    return None


def module_available(name: str) -> bool:
    try:
        return importlib.util.find_spec(name) is not None
    except (ImportError, ValueError):
        return False


def build_providers(names: list[str] | None = None) -> list[Provider]:
    from .akshare_provider import AkshareProvider
    from .openbb_provider import OpenBBProvider
    from .yfinance_provider import YFinanceProvider

    registry = {
        "openbb": OpenBBProvider,
        "akshare": AkshareProvider,
        "yfinance": YFinanceProvider,
    }
    out: list[Provider] = []
    for name in (names or ["openbb", "akshare", "yfinance"]):
        cls = registry.get(name)
        if cls is None:
            continue
        if not cls.available():
            continue
        out.append(cls())
    return out


def fetch_with_fallback(req: RequestRow, providers: list[Provider],
                        min_ratio: float = 0.5) -> tuple[FetchResult | None, list[dict]]:
    """Try providers in order; return the first result that passes coverage."""
    attempts: list[dict] = []
    for provider in providers:
        try:
            res = provider.fetch(req)
            if {"date", "close"}.issubset(res.frame.columns):
                frame = res.frame.copy()
                frame["date"] = pd.to_datetime(frame["date"]).dt.strftime("%Y-%m-%d")
                frame = frame.loc[frame["date"].between(req.start_date, req.end_date)].copy()
                if frame.date.duplicated().any():
                    raise ProviderError("duplicate_dates", req.instrument)
                prices = pd.to_numeric(frame["close"], errors="coerce")
                frame = frame.loc[np.isfinite(prices) & (prices > 0)].copy()
                res.frame = frame.sort_values("date").reset_index(drop=True)
            problem = coverage_problem(res.frame, req.start_date, req.end_date, min_ratio)
            if not problem and req.required and req.end_date not in set(res.frame["date"]):
                problem = f"missing_event_date: {req.end_date}"
            if problem:
                attempts.append({"provider": provider.name, "ok": False, "reason": problem})
                continue
            attempts.append({"provider": provider.name, "ok": True, "reason": ""})
            return res, attempts
        except ProviderError as exc:
            attempts.append({"provider": provider.name, "ok": False, "reason": f"{exc.kind}: {exc.message}"})
        except Exception as exc:  # noqa: BLE001 - any adapter failure falls through to the next provider
            attempts.append({"provider": provider.name, "ok": False,
                             "reason": f"error: {type(exc).__name__}: {str(exc)[:300]}"})
    return None, attempts


def fallback_note(attempts: list[dict], served_by: str) -> str:
    failed = [a for a in attempts if not a["ok"]]
    if not failed:
        return ""
    parts = [f"{a['provider']}: {a['reason']}" for a in failed]
    return "fallback -> " + served_by + " | " + "; ".join(parts)
