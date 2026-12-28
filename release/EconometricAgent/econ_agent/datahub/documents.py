"""Government document search: State Council policy library, local government
open-information portals (gkmlpt), and Federal Reserve monetary press releases.

Results are metadata plus the source URL. Full text is fetched only on request,
and is stored as data. Nothing in a document is ever executed or followed.
"""
from __future__ import annotations

import datetime as dt
import re

from . import http

GOV_SEARCH = "https://sousuo.www.gov.cn/search-gov/data"
GOV_CATS = {"gongwen": "国务院文件", "bumenfile": "部门文件", "otherfile": "政策解读", "gongbao": "国务院公报"}

# Local portals built on the gkmlpt open-information system (verified 2026-12-21).
# Keys are short region names users type. Other regions fall back to the gov.cn
# library filtered by region name.
GKMLPT_PORTALS = {
    "广东": "https://www.gd.gov.cn",
    "广州": "https://www.gz.gov.cn",
    "珠海": "https://www.zhuhai.gov.cn",
    "佛山": "https://www.foshan.gov.cn",
    "东莞": "https://www.dg.gov.cn",
    "惠州": "http://www.huizhou.gov.cn",
    "汕头": "https://www.shantou.gov.cn",
    "中山": "http://www.zs.gov.cn",
    "江门": "http://www.jiangmen.gov.cn",
}


def _clean(s) -> str:
    return re.sub(r"\s+", " ", re.sub(r"<[^>]+>", "", str(s or ""))).strip()


def _relevant(row: dict, terms: list[str]) -> bool:
    hay = row["title"] + row["summary"] + row["issuer"]
    return all(t in hay for t in terms)


def search_central(query: str, *, start: str | None = None, end: str | None = None,
                   limit: int = 10, title_only: bool = False) -> list[dict]:
    """Search the State Council policy library; keep only rows containing every query term."""
    terms = [t for t in re.split(r"\s+", query.strip()) if t]
    rows = _search_central_raw(" ".join(terms), start=start, end=end, limit=30, title_only=True)
    rows = [r for r in rows if _relevant(r, terms)]
    if len(rows) < limit and not title_only:
        more = _search_central_raw(" ".join(terms), start=start, end=end, limit=30, title_only=False)
        seen = {r["url"] for r in rows}
        rows += [r for r in more if r["url"] not in seen and _relevant(r, terms)]
    rows.sort(key=lambda r: r["date"], reverse=True)
    return rows[:limit]


def _search_central_raw(query: str, *, start: str | None = None, end: str | None = None,
                        limit: int = 10, title_only: bool = False) -> list[dict]:
    params = {"t": "zhengcelibrary", "q": query, "p": 1, "n": max(1, min(limit, 30)),
              "sort": "pubtime", "type": "gwyzcwjk"}
    if title_only:
        params["searchfield"] = "title"
    if start or end:
        params.update(timetype="timezd", mintime=start or "", maxtime=end or "")
    resp = http.get(GOV_SEARCH, params=params, timeout=30)
    data = resp.json().get("searchVO") or {}
    rows = []
    for cat, block in (data.get("catMap") or {}).items():
        for item in (block or {}).get("listVO") or []:
            date = str(item.get("pubtimeStr") or "").replace(".", "-")
            if start and date and date < start:
                continue
            if end and date and date > end:
                continue
            rows.append({
                "level": "中央",
                "category": GOV_CATS.get(cat, cat),
                "title": _clean(item.get("title")),
                "issuer": _clean(item.get("puborg") or item.get("source")),
                "doc_number": _clean(item.get("pcode") or item.get("wenhao")),
                "date": date,
                "summary": _clean(item.get("summary"))[:240],
                "url": item.get("url") or "",
                "source": "中国政府网政策文件库",
            })
    rows.sort(key=lambda r: r["date"], reverse=True)
    return rows[:limit]


def search_local(region: str, query: str = "", *, pages: int = 3, limit: int = 10,
                 start: str | None = None, end: str | None = None) -> list[dict]:
    base = GKMLPT_PORTALS.get(region)
    if base is None:
        # No dedicated portal: search the central library for documents naming the region.
        rows = search_central(f"{region} {query}".strip(), start=start, end=end, limit=limit * 2)
        return [dict(r, level="地方（经中央库检索）") for r in rows if region in (r["title"] + r["issuer"] + r["summary"])][:limit]
    rows = []
    terms = [t for t in re.split(r"\s+", query.strip()) if t]
    for page in range(1, pages + 1):
        resp = http.get(f"{base}/gkmlpt/api/all/0", params={"page": page}, timeout=30)
        for a in resp.json().get("articles") or []:
            title = _clean(a.get("title"))
            date = dt.datetime.fromtimestamp(int(a.get("date") or 0), dt.timezone(dt.timedelta(hours=8))).strftime("%Y-%m-%d")
            if terms and not all(t in title + _clean(a.get("classify_theme_name")) for t in terms):
                continue
            if (start and date < start) or (end and date > end):
                continue
            rows.append({
                "level": "地方",
                "category": _clean(a.get("classify_genre_name") or a.get("classify_main_name")),
                "title": title,
                "issuer": _clean(a.get("publisher")),
                "doc_number": _clean(a.get("document_number")),
                "date": date,
                "summary": _clean(a.get("classify_theme_name")),
                "url": a.get("url") or "",
                "source": f"{region}政府信息公开目录",
            })
        if len(rows) >= limit:
            break
    rows.sort(key=lambda r: r["date"], reverse=True)
    return rows[:limit]


def fed_press(*, start: str | None = None, end: str | None = None, limit: int = 20) -> list[dict]:
    resp = http.get("https://www.federalreserve.gov/feeds/press_monetary.xml", timeout=30)
    rows = []
    for block in re.findall(r"<item>(.*?)</item>", resp.text, re.S):
        def tag(name):
            m = re.search(rf"<{name}>(?:<!\[CDATA\[)?(.*?)(?:\]\]>)?</{name}>", block, re.S)
            return m.group(1).strip() if m else ""
        link = tag("link")
        m = re.search(r"monetary(\d{8})", link)
        date = f"{m.group(1)[:4]}-{m.group(1)[4:6]}-{m.group(1)[6:]}" if m else ""
        if (start and date and date < start) or (end and date and date > end):
            continue
        rows.append({"level": "美联储", "category": "货币政策新闻稿", "title": _clean(tag("title")),
                     "issuer": "Federal Reserve Board", "doc_number": "", "date": date,
                     "summary": _clean(tag("description"))[:240], "url": link, "source": "federalreserve.gov RSS"})
    return rows[:limit]


def fetch_text(url: str, max_chars: int = 20000) -> dict:
    resp = http.get(url, timeout=30)
    resp.encoding = resp.encoding or "utf-8"
    text = http.html_to_text(resp.text)
    m = re.search(r"<title>(.*?)</title>", resp.text, re.S | re.I)
    return {"url": str(resp.url), "status": resp.status_code, "title": _clean(m.group(1)) if m else "",
            "text": text[:max_chars], "truncated": len(text) > max_chars,
            "retrieved_at": dt.datetime.now(dt.timezone.utc).isoformat(timespec="seconds")}


def search(query: str, *, region: str | None = None, start: str | None = None,
           end: str | None = None, limit: int = 10, include_fed: bool = False) -> tuple[list[dict], list[dict]]:
    """Search every relevant document source. Returns (rows, attempts)."""
    rows, attempts = [], []
    jobs = [("中国政府网政策文件库", lambda: search_central(query, start=start, end=end, limit=limit))]
    if region:
        jobs.append((f"{region}地方政府", lambda: search_local(region, query, start=start, end=end, limit=limit)))
    if include_fed:
        jobs.append(("美联储新闻稿", lambda: fed_press(start=start, end=end, limit=limit)))
    for name, job in jobs:
        try:
            got = job()
            rows.extend(got)
            attempts.append({"source": name, "ok": True, "n": len(got), "reason": ""})
        except Exception as exc:  # noqa: BLE001
            attempts.append({"source": name, "ok": False, "n": 0, "reason": f"{type(exc).__name__}: {str(exc)[:160]}"})
    return rows, attempts
