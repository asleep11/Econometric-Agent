"""Tonghuashun iFinD HTTP API, one session per user.

The refresh token lives only in process memory. It is never logged, snapshotted
or put into an exception message. The active session travels in a ContextVar, so
one user's account is never used for another user's request.
"""
from __future__ import annotations

import os
from contextlib import contextmanager
from contextvars import ContextVar

import pandas as pd

BASE = "https://quantapi.51ifind.com/api/v1/"


class IFindError(Exception):
    pass


def _post(url, headers=None, json=None, timeout=None):
    import httpx

    return httpx.post(url, headers=headers, json=json, timeout=timeout)


class Session:
    def __init__(self, refresh_token: str):
        self._refresh = refresh_token.strip()
        self._access = ""

    def __repr__(self) -> str:
        return "<iFinD session>"

    def _call(self, path: str, headers: dict, body: dict | None = None) -> dict:
        if os.environ.get("ECON_AGENT_NO_NETWORK"):
            raise IFindError("network disabled by ECON_AGENT_NO_NETWORK")
        try:
            resp = _post(BASE + path, headers={"Content-Type": "application/json", **headers},
                         json=body, timeout=40)
            data = resp.json()
        except Exception as exc:  # noqa: BLE001 - never surface request details
            raise IFindError(f"iFinD 请求失败（{type(exc).__name__}）") from None
        if not isinstance(data, dict) or data.get("errorcode") not in (0, None):
            code = data.get("errorcode") if isinstance(data, dict) else "?"
            raise IFindError(f"iFinD 返回错误码 {code}")
        return data

    def connect(self) -> None:
        if not self._refresh or not self._refresh.isascii():
            raise IFindError("refresh_token 格式不对")
        data = self._call("get_access_token", {"refresh_token": self._refresh})
        self._access = str((data.get("data") or {}).get("access_token") or "")
        if not self._access:
            raise IFindError("iFinD 未返回 access_token")

    def request(self, path: str, body: dict) -> dict:
        if not self._access:
            self.connect()
        try:
            return self._call(path, {"access_token": self._access}, body)
        except IFindError as exc:
            if not any(c in str(exc) for c in ("-1302", "-1303")):  # expired access token
                raise
            self.connect()
            return self._call(path, {"access_token": self._access}, body)

    def history(self, code: str, start: str, end: str, field: str = "close") -> pd.DataFrame:
        data = self.request("cmd_history_quotation",
                            {"codes": code, "indicators": field, "startdate": start, "enddate": end})
        try:
            t = data["tables"][0]
            return _frame(t["time"], t["table"][field])
        except (KeyError, IndexError, TypeError):
            raise IFindError(f"iFinD 没有返回 {code} 的 {field}") from None

    def history_multi(self, code: str, start: str, end: str, fields: list[str]) -> pd.DataFrame:
        """Several indicators in one cmd_history_quotation call.

        Returns a frame with `date` and one column per returned field (fields iFinD does
        not recognise for this security are simply absent). Column names are the iFinD
        indicator names, e.g. open/high/low/close/volume/amount/turnoverRatio/totalCapital/pb.
        """
        want = [f.strip() for f in fields if f and f.strip()]
        data = self.request("cmd_history_quotation",
                            {"codes": code, "indicators": ",".join(want), "startdate": start, "enddate": end})
        try:
            t = data["tables"][0]
            dates = pd.to_datetime(pd.Series(t["time"], dtype="object"), errors="coerce").dt.strftime("%Y-%m-%d")
            cols = {"date": dates}
            table = t.get("table") or {}
            for f in want:
                if f in table:
                    cols[f] = pd.to_numeric(pd.Series(table[f], dtype="object"), errors="coerce").astype(float)
        except (KeyError, IndexError, TypeError):
            raise IFindError(f"iFinD 没有返回 {code} 的历史行情") from None
        out = pd.DataFrame(cols)
        if "date" not in out or out.drop(columns=["date"]).empty:
            raise IFindError(f"iFinD 没有返回 {code} 的任何指标")
        return out.dropna(subset=["date"]).sort_values("date").drop_duplicates("date", keep="last").reset_index(drop=True)

    def edb(self, indicator: str, start: str, end: str) -> pd.DataFrame:
        data = self.request("edb_service", {"indicators": indicator, "startdate": start, "enddate": end})
        try:
            t = data["tables"][0]
            return _frame(t["time"], t["value"])
        except (KeyError, IndexError, TypeError):
            raise IFindError(f"iFinD EDB 没有返回指标 {indicator}") from None


def _frame(dates, values) -> pd.DataFrame:
    out = pd.DataFrame({"date": pd.to_datetime(pd.Series(dates, dtype="object"), errors="coerce").dt.strftime("%Y-%m-%d"),
                        "value": pd.to_numeric(pd.Series(values, dtype="object"), errors="coerce").astype(float)})
    out = out.dropna()
    if out.empty:
        raise IFindError("iFinD 返回空序列")
    return out.sort_values("date").drop_duplicates("date", keep="last").reset_index(drop=True)


_current: ContextVar[Session | None] = ContextVar("ifind_session", default=None)


def current() -> Session | None:
    return _current.get()


@contextmanager
def use(session: Session | None):
    token = _current.set(session)
    try:
        yield
    finally:
        _current.reset(token)
