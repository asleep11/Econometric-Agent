"""Build a firm × date liquidity panel for the policy_loans firms.

    python -m econ_agent.datahub.build_firm_panel --out snapshots/firm_panel.parquet --workers 1

Per firm: daily OHLCV+amount+turnover (akshare `stock_zh_a_hist_em`, unadjusted) merged with
daily total market cap and PB (akshare `stock_zh_valuation_baidu`), then the audited
variables from econ_agent.agent.variables. Results are cached per firm under
snapshots/panel_cache/ so a run can be resumed. Eastmoney throttles bursts: keep workers=1
and --sleep 2 unless you fetch through iFinD.
"""
from __future__ import annotations

import argparse
import datetime as dt
import time
from pathlib import Path

import numpy as np
import pandas as pd

VARIABLES = ("amihud_illiq", "cs_spread", "ar_spread", "zero_return_days", "turnover",
             "realized_vol", "size_ln_mv", "bm_ratio")
COLS = {"amihud_illiq": "Illiq", "cs_spread": "Spread_CS", "ar_spread": "Spread_AR",
        "zero_return_days": "Zeros", "turnover": "Turn", "realized_vol": "Vol",
        "size_ln_mv": "Size", "bm_ratio": "BM"}


def build_one(daily: pd.DataFrame, valuation: pd.DataFrame | None, window: int = 20) -> pd.DataFrame:
    """daily: date, open, high, low, close, volume, amount, turnover[, amplitude]
    valuation: date, market_cap_yi, pb   ->  firm-level daily variables (one row per date)."""
    from econ_agent.agent.variables import build_variable

    d = daily.copy()
    d["date"] = d["date"].astype(str).str[:10]
    d["value"] = pd.to_numeric(d["close"], errors="coerce")
    if valuation is not None and len(valuation):
        v = valuation.copy()
        v["date"] = v["date"].astype(str).str[:10]
        d = d.merge(v, on="date", how="left")
        d["market_cap"] = pd.to_numeric(d.get("market_cap_yi"), errors="coerce") * 1e8
        d["book_equity"] = d["market_cap"] / pd.to_numeric(d.get("pb"), errors="coerce").where(lambda s: s > 0)
    out = pd.DataFrame({"date": d["date"]})
    for var in VARIABLES:
        try:
            frame, _ = build_variable(d, var, window=window)
        except ValueError:
            continue
        out = out.merge(frame.rename(columns={"value": COLS[var]}), on="date", how="left")
    return out.dropna(subset=[c for c in out.columns if c != "date"], how="all").reset_index(drop=True)


def fetch_one(symbol: str, start: str, end: str) -> tuple[pd.DataFrame, pd.DataFrame | None]:
    import akshare as ak

    code = str(symbol).split(".")[0]
    hist = ak.stock_zh_a_hist_em(symbol=code, period="daily", start_date=start.replace("-", ""),
                                 end_date=end.replace("-", ""), adjust="")
    hist = hist.rename(columns={"日期": "date", "开盘": "open", "收盘": "close", "最高": "high", "最低": "low",
                                "成交量": "volume", "成交额": "amount", "换手率": "turnover", "振幅": "amplitude"})
    hist["date"] = pd.to_datetime(hist["date"]).dt.strftime("%Y-%m-%d")
    val = None
    try:
        m = ak.stock_zh_valuation_baidu(symbol=code, indicator="总市值", period="全部")
        b = ak.stock_zh_valuation_baidu(symbol=code, indicator="市净率", period="全部")
        val = m.rename(columns={"value": "market_cap_yi"}).merge(
            b.rename(columns={"value": "pb"}), on="date", how="outer")
    except Exception:  # noqa: BLE001 - valuation is optional; the gap stays visible
        val = None
    return hist, val


def main(argv=None) -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--loans", default="snapshots/policy_loans.csv")
    ap.add_argument("--out", default="snapshots/firm_panel.parquet")
    ap.add_argument("--cache", default="snapshots/panel_cache")
    ap.add_argument("--start", default="2024-06-01")
    ap.add_argument("--end", default=dt.date.today().isoformat())
    ap.add_argument("--sleep", type=float, default=2.0)
    ap.add_argument("--limit", type=int, default=0)
    ap.add_argument("--window", type=int, default=20)
    args = ap.parse_args(argv)

    loans = pd.read_csv(args.loans, dtype={"firm_id": str})
    firms = loans.groupby("firm_id")["announce_date"].min().rename("first_treat").reset_index()
    if args.limit:
        firms = firms.head(args.limit)
    cache = Path(args.cache)
    cache.mkdir(parents=True, exist_ok=True)
    frames = []
    for i, row in enumerate(firms.itertuples(), 1):
        f = cache / f"{row.firm_id}.csv"
        if not f.is_file():
            try:
                hist, val = fetch_one(row.firm_id, args.start, args.end)
                panel = build_one(hist, val, window=args.window)
                panel.to_csv(f, index=False, encoding="utf-8-sig")
            except Exception as exc:  # noqa: BLE001 - one firm must not stop the batch
                print(f"[{i}/{len(firms)}] {row.firm_id} failed: {type(exc).__name__}: {str(exc)[:80]}")
                time.sleep(args.sleep)
                continue
            time.sleep(args.sleep)
        p = pd.read_csv(f)
        p.insert(0, "firm_id", row.firm_id)
        p["first_treat"] = row.first_treat
        frames.append(p)
        if i % 25 == 0:
            print(f"[{i}/{len(firms)}] cached", flush=True)
    if not frames:
        print("no firm panels built")
        return 1
    panel = pd.concat(frames, ignore_index=True)
    panel["treated"] = (panel["date"] >= panel["first_treat"]).astype(int)
    panel.to_parquet(args.out, index=False)
    print(f"wrote {args.out}: rows={len(panel)} firms={panel.firm_id.nunique()} cols={list(panel.columns)}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
