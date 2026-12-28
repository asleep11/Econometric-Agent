"""Minimal outbound HTTP helper for the data hub.

Only GET, only hosts on an allowlist, bounded size and timeout. Pages are data,
never instructions: callers store text, they do not act on it.
"""
from __future__ import annotations

import os
import re
import time
from urllib.parse import urlparse

USER_AGENT = "Mozilla/5.0 (compatible; econ-agent-datahub/0.8.0)"
MAX_BYTES = 8 * 1024 * 1024

# Suffix match on the hostname. gov.cn covers central and local governments.
ALLOWED_SUFFIXES = (
    "gov.cn",
    "federalreserve.gov",
    "stlouisfed.org",
    "worldbank.org",
    "pbc.gov.cn",
    "chinabond.com.cn",
    "stats.gov.cn",
    "npc.gov.cn",
)


class HttpBlocked(Exception):
    pass


def host_allowed(url: str) -> bool:
    try:
        parsed = urlparse(url)
    except ValueError:
        return False
    if parsed.scheme not in ("http", "https") or not parsed.hostname:
        return False
    host = parsed.hostname.lower().rstrip(".")
    return any(host == s or host.endswith("." + s) for s in ALLOWED_SUFFIXES)


def get(url: str, *, params: dict | None = None, timeout: float = 30.0, retries: int = 1):
    """GET an allowlisted URL. Returns an httpx.Response; raises on transport errors."""
    import httpx

    if not host_allowed(url):
        raise HttpBlocked(f"host not on allowlist: {urlparse(url).hostname}")
    if os.environ.get("ECON_AGENT_NO_NETWORK"):
        raise HttpBlocked("network disabled by ECON_AGENT_NO_NETWORK")
    last: Exception | None = None
    for attempt in range(retries + 1):
        try:
            with httpx.Client(headers={"User-Agent": USER_AGENT}, timeout=timeout,
                              follow_redirects=True, max_redirects=5) as client:
                resp = client.get(url, params=params)
            final = str(resp.url)
            if not host_allowed(final):
                raise HttpBlocked(f"redirected off allowlist: {urlparse(final).hostname}")
            if len(resp.content) > MAX_BYTES:
                raise HttpBlocked(f"response larger than {MAX_BYTES} bytes")
            return resp
        except HttpBlocked:
            raise
        except Exception as exc:  # noqa: BLE001 - retried, then surfaced to caller
            last = exc
            if attempt < retries:
                time.sleep(1.5)
    assert last is not None
    raise last


_TAG_RE = re.compile(r"<(script|style)[^>]*>.*?</\1>", re.S | re.I)


def html_to_text(html: str) -> str:
    text = _TAG_RE.sub(" ", html)
    text = re.sub(r"<br\s*/?>|</p>|</div>|</h\d>|</li>|</tr>", "\n", text, flags=re.I)
    text = re.sub(r"<[^>]+>", " ", text)
    for a, b in (("&nbsp;", " "), ("&ensp;", " "), ("&emsp;", " "), ("&lt;", "<"), ("&gt;", ">"),
                 ("&quot;", '"'), ("&#39;", "'"), ("&amp;", "&")):
        text = text.replace(a, b)
    text = re.sub(r"[ \t\u3000\xa0]+", " ", text)
    text = re.sub(r"\n\s*\n+", "\n\n", text)
    return text.strip()
