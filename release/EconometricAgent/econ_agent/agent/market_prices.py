"""Daily market data for the general research path."""

from ..providers import RequestRow, fetch_with_fallback
from ..providers.openbb_provider import OpenBBProvider
from ..providers.akshare_provider import AkshareProvider


def daily_prices(symbol, asset, start, end, provider):
    order = ["openbb", "akshare"] if provider == "auto" else [provider]
    req = RequestRow("close", symbol, asset, start, end, required=False, provider_preference=",".join(order))
    classes = {"openbb": OpenBBProvider, "akshare": AkshareProvider}
    trace = {"instrument": symbol, "start": start, "end": end, "attempts": []}
    for name in order:
        adapter = classes[name]
        if not adapter.available():
            trace["attempts"].append({"provider": name, "ok": False, "reason": "未安装或缺少扩展"})
            continue
        result, attempts = fetch_with_fallback(req, [adapter()])
        attempt = attempts[0]
        # Keep provider exception text (possibly including sensitive URLs) out of prompts.
        if not result:
            attempt["reason"] = attempt["reason"].split(":")[0][:64]
        trace["attempts"].append(attempt)
        if result:
            basis = (
                "指数收盘点位"
                if asset == "index"
                else ("仅拆股调整，不含分红" if name == "openbb" else "不复权，不含分红")
            )
            trace.update(
                provider=name,
                endpoint=result.endpoint,
                raw_symbol=result.raw_symbol,
                version=result.extension_version,
                basis=basis,
            )
            keep = ["date", "close"] + [
                c for c in ("open", "high", "low", "volume", "amount", "turnover", "amplitude", "pct_chg")
                if c in result.frame.columns
            ]
            frame = result.frame[keep].rename(columns={"close": "value"})
            return frame, trace
    return None, trace
