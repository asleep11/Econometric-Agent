"""Deterministic descriptive and event-window analysis on hub series.

All numbers in the answer text come from these functions and are written to
results.json next to the data, so they can be recomputed from the snapshots.
"""
from __future__ import annotations

import math

import numpy as np
import pandas as pd

RATE_CATEGORIES = ("bond", "rates", "policy_rate")


def summarize(frame: pd.DataFrame, frequency: str) -> dict:
    f = frame.sort_values("date")
    last = f.iloc[-1]
    out = {"n": int(len(f)), "first_date": str(f["date"].iloc[0]), "last_date": str(last["date"]),
           "last": float(last["value"]), "min": float(f["value"].min()), "max": float(f["value"].max()),
           "mean": float(f["value"].mean())}
    if "period" in f.columns:
        out["last_period"] = str(last["period"])
    if len(f) >= 2:
        out["prev"] = float(f["value"].iloc[-2])
        out["change_last"] = float(last["value"] - f["value"].iloc[-2])
    lag = {"daily": 245, "monthly": 12, "quarterly": 4, "annual": 1}.get(frequency)
    if lag and len(f) > lag:
        out["change_1y"] = float(last["value"] - f["value"].iloc[-1 - lag])
    return out


def event_window(frame: pd.DataFrame, event_day: str, *, is_rate: bool,
                 horizons=(1, 5), est_days: int = 250) -> dict:
    """Change from the last close before `event_day` to h trading days later.

    For rates the change is in basis points, for prices in percent. The
    reference distribution is the same-horizon change over the `est_days`
    trading days before the event, used only to say how unusual the move was.
    """
    f = frame.sort_values("date").reset_index(drop=True)
    pre = f[f["date"] < event_day]
    post = f[f["date"] >= event_day]
    if pre.empty or post.empty:
        return {"ok": False, "reason": "事件日前后缺少观测"}
    base_idx = pre.index[-1]
    base = float(f.loc[base_idx, "value"])
    out = {"ok": True, "base_date": str(f.loc[base_idx, "date"]), "base": base,
           "unit": "bp" if is_rate else "%", "horizons": []}
    hist = f.loc[max(0, base_idx - est_days):base_idx, "value"].to_numpy(dtype=float)
    for h in horizons:
        j = base_idx + h
        if j >= len(f):
            out["horizons"].append({"h": h, "available": False})
            continue
        v = float(f.loc[j, "value"])
        chg = (v - base) * 100 if is_rate else (v / base - 1) * 100
        if len(hist) > h + 20:
            ref = (hist[h:] - hist[:-h]) * 100 if is_rate else (hist[h:] / hist[:-h] - 1) * 100
            sd = float(np.std(ref, ddof=1))
            pct = float((np.abs(ref) < abs(chg)).mean() * 100)
        else:
            sd, pct = math.nan, math.nan
        out["horizons"].append({"h": h, "available": True, "date": str(f.loc[j, "date"]), "value": v,
                                "change": chg, "ref_sd": sd, "abs_percentile": pct, "ref_n": int(max(len(hist) - h, 0))})
    return out


def regional_rank(cross: pd.DataFrame, region: str) -> dict | None:
    if cross is None or cross.empty:
        return None
    last = cross["period"].max()
    c = cross[cross["period"] == last].sort_values("value", ascending=False).reset_index(drop=True)
    hit = c.index[c["region"].str.contains(region.rstrip("省市"))]
    if len(hit) == 0:
        return None
    return {"period": last, "rank": int(hit[0]) + 1, "of": int(len(c)), "value": float(c.loc[hit[0], "value"]),
            "median": float(c["value"].median())}


def plot_series(results, path, *, event_day: str | None = None, title: str = "") -> str | None:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    plt.rcParams["font.sans-serif"] = ["Microsoft YaHei", "SimHei", "Noto Sans CJK SC", "DejaVu Sans"]
    plt.rcParams["axes.unicode_minus"] = False

    ok = [r for r in results if r.ok]
    if not ok:
        return None
    n = len(ok)
    fig, axes = plt.subplots(n, 1, figsize=(8.5, 2.4 * n + 0.6), sharex=False, squeeze=False)
    for ax, r in zip(axes[:, 0], ok):
        f = r.frame.sort_values("date")
        x = pd.to_datetime(f["date"])
        step = r.frequency == "event"
        if step:
            ax.step(x, f["value"], where="post", color="#3b5b92", lw=1.6)
        else:
            ax.plot(x, f["value"], color="#3b5b92", lw=1.3, marker="o" if len(f) < 40 else None, ms=3)
        if event_day:
            ax.axvline(pd.Timestamp(event_day), color="#b5452f", ls="--", lw=1)
        label = r.name + (f"（{r.region}）" if r.region else "")
        ax.set_title(f"{label} · {r.unit}", fontsize=10, loc="left")
        ax.grid(alpha=0.25)
        ax.tick_params(labelsize=8)
    if title:
        fig.suptitle(title, fontsize=11)
    fig.tight_layout()
    fig.savefig(path, dpi=110)
    plt.close(fig)
    return str(path)
