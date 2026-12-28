"""Build snapshots/policy_loans.csv from CNINFO announcement full-text search.

Usage (network required):
    python -m econ_agent.datahub.build_policy_loans --out snapshots/policy_loans.csv

The search is title-level for the keywords below; rows are filtered to A-shares
(6-digit codes, HK excluded) and must mention both 贷款 and 回购/增持. `amount_cap_yi`
is parsed from the title when it states an amount (often it does not) and is left
empty otherwise — do not invent it. `disburse_date` is left empty: announcement dates
are commitment/disclosure dates, not disbursement dates.
"""
from __future__ import annotations

import argparse
import datetime as dt
import re
import time

import pandas as pd

SEARCH_URL = "http://www.cninfo.com.cn/new/fulltextSearch/full"
HEADERS = {"User-Agent": "Mozilla/5.0", "Referer": "http://www.cninfo.com.cn/", "Accept": "application/json"}
KEYWORDS = ("回购贷款", "增持贷款", "回购增持贷款")
COLUMNS = ["firm_id", "sec_name", "announce_date", "type", "amount_cap_yi", "bank",
           "disburse_date", "source_url", "announcement_id", "title"]

_BANKS = ("工商银行", "建设银行", "农业银行", "中国银行", "交通银行", "邮储银行", "招商银行", "中信银行",
          "兴业银行", "浦发银行", "民生银行", "光大银行", "华夏银行", "平安银行", "广发银行", "浙商银行",
          "北京银行", "上海银行", "江苏银行", "宁波银行", "南京银行", "杭州银行", "成都银行", "苏州银行",
          "重庆银行", "徽商银行", "长沙银行", "齐鲁银行", "青岛银行", "西安银行", "厦门银行", "郑州银行",
          "贵阳银行", "常熟银行", "紫金银行", "无锡银行", "张家港行", "青农商行", "渝农商行", "沪农商行",
          "国家开发银行", "进出口银行", "农业发展银行")
_AMOUNT = re.compile(r"(?:不超过|不高于|合计|总额)?\s*([0-9]+(?:\.[0-9]+)?)\s*亿元")
_SUFFIX = {"SHZB": "SH", "SHKCB": "SH", "SZZB": "SZ", "SZCY": "SZ", "BJS": "BJ"}


def _clean(s: str) -> str:
    return re.sub(r"<[^>]+>", "", s or "").strip()


def _fetch_page(keyword: str, page: int, start: str, end: str, timeout: float = 25.0) -> dict:
    import httpx

    params = {"searchkey": keyword, "sdate": start, "edate": end, "isfulltext": "false",
              "sortName": "pubdate", "sortType": "desc", "pageNum": page, "pageSize": 30}
    r = httpx.get(SEARCH_URL, params=params, headers=HEADERS, timeout=timeout, trust_env=False)
    r.raise_for_status()
    return r.json()


def fetch(start: str, end: str, keywords=KEYWORDS, sleep: float = 0.3) -> list[dict]:
    rows: dict[str, dict] = {}
    for kw in keywords:
        first = _fetch_page(kw, 1, start, end)
        total = int(first.get("totalAnnouncement") or 0)
        pages = max(1, min(int(first.get("totalpages") or 1), 200))
        items = list(first.get("announcements") or [])
        for p in range(2, pages + 1):
            if len(items) >= total:
                break
            time.sleep(sleep)
            items += list(_fetch_page(kw, p, start, end).get("announcements") or [])
        for a in items:
            if a.get("announcementId"):
                rows[str(a["announcementId"])] = a
        time.sleep(sleep)
    return list(rows.values())


def to_frame(items: list[dict]) -> pd.DataFrame:
    out = []
    for a in items:
        title = _clean(a.get("announcementTitle") or "")
        code = str(a.get("secCode") or "")
        col = str(a.get("pageColumn") or "")
        if not re.fullmatch(r"\d{6}", code) or col not in _SUFFIX:
            continue
        if "贷款" not in title or not ("回购" in title or "增持" in title):
            continue
        if "增持" in title and "回购" not in title:
            typ = "增持"
        elif "回购" in title and "增持" not in title:
            typ = "回购"
        else:
            typ = "回购增持"
        m = _AMOUNT.search(title)
        bank = next((b for b in _BANKS if b in title), "")
        ts = a.get("announcementTime")
        date = dt.datetime.fromtimestamp(int(ts) / 1000, tz=dt.timezone(dt.timedelta(hours=8))).strftime("%Y-%m-%d") if ts else ""
        out.append({
            "firm_id": f"{code}.{_SUFFIX[col]}",
            "sec_name": a.get("secName") or "",
            "announce_date": date,
            "type": typ,
            "amount_cap_yi": float(m.group(1)) if m else None,
            "bank": bank,
            "disburse_date": "",
            "source_url": "http://static.cninfo.com.cn/" + str(a.get("adjunctUrl") or ""),
            "announcement_id": str(a.get("announcementId")),
            "title": title,
        })
    df = pd.DataFrame(out, columns=COLUMNS)
    if df.empty:
        return df
    df = df.sort_values(["announce_date", "firm_id"]).drop_duplicates("announcement_id").reset_index(drop=True)
    first = df.groupby("firm_id")["announce_date"].transform("min")
    df["is_first"] = (df["announce_date"] == first).astype(int)
    return df


def _loan_amount_yi(text: str) -> float | None:
    """Loan amount (亿元) stated in the announcement text, if any.

    Looks for 贷款/借款/授信 followed by an amount in 万元 or 亿元. Returns None when the
    announcement states only a ratio (e.g. 不超过回购金额的 90%) or no amount.
    """
    t = re.sub(r"\s+", "", text or "").replace(",", "")
    m = re.search(r"(?:贷款|借款|授信)(?:金额|额度|总额|本金|款项)?[：:，,]?(?:不超过|不高于|合计不超过|合计|总计|为|均为)?"
                  r"[：:，,]?(?:人民币)?([0-9]+(?:\.[0-9]+)?)(万元|亿元)", t)
    if not m:
        return None
    v = float(m.group(1))
    return round(v / 1e4, 4) if m.group(2) == "万元" else round(v, 4)


def _pdf_text(url: str, timeout: float = 30.0, pages: int = 3) -> str:
    import io

    import httpx
    import pdfplumber

    r = httpx.get(url, headers={"User-Agent": "Mozilla/5.0"}, timeout=timeout, trust_env=False)
    r.raise_for_status()
    with pdfplumber.open(io.BytesIO(r.content)) as pdf:
        return "".join((p.extract_text() or "") for p in pdf.pages[:pages])


def fill_amounts_from_pdf(df: pd.DataFrame, cache_path: str = "snapshots/policy_loans_amounts.json",
                          workers: int = 8) -> pd.DataFrame:
    """Fill amount_cap_yi from announcement PDFs (first 3 pages), cached by announcement_id."""
    import json
    from concurrent.futures import ThreadPoolExecutor
    from pathlib import Path

    cache: dict[str, float | None] = {}
    p = Path(cache_path)
    if p.is_file():
        cache = json.loads(p.read_text(encoding="utf8"))
    todo = [r for r in df.itertuples() if str(r.announcement_id) not in cache]

    def work(row):
        try:
            return str(row.announcement_id), _loan_amount_yi(_pdf_text(row.source_url))
        except Exception:  # noqa: BLE001 - one bad PDF must not stop the batch
            return str(row.announcement_id), None

    if todo:
        with ThreadPoolExecutor(max_workers=workers) as ex:
            for k, v in ex.map(work, todo):
                cache[k] = v
        p.parent.mkdir(parents=True, exist_ok=True)
        p.write_text(json.dumps(cache, ensure_ascii=False), encoding="utf8")
    df = df.copy()
    pdf_amt = df["announcement_id"].astype(str).map(cache)
    df["amount_cap_yi"] = df["amount_cap_yi"].where(df["amount_cap_yi"].notna(), pd.to_numeric(pdf_amt, errors="coerce"))
    df["amount_source"] = ["pdf" if pd.notna(a) else ("title" if pd.notna(b) else "")
                           for a, b in zip(pd.to_numeric(pdf_amt, errors="coerce"), df["amount_cap_yi"])]
    return df


def main(argv=None) -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default="snapshots/policy_loans.csv")
    ap.add_argument("--start", default="2024-10-01")
    ap.add_argument("--end", default=dt.date.today().isoformat())
    ap.add_argument("--amount-from-pdf", action="store_true", help="fetch announcement PDFs and fill amount_cap_yi")
    ap.add_argument("--refresh", action="store_true", help="re-fetch the announcement list even if the CSV exists")
    args = ap.parse_args(argv)
    import os

    if args.amount_from_pdf and os.path.isfile(args.out) and not args.refresh:
        df = pd.read_csv(args.out, dtype={"firm_id": str})
    else:
        items = fetch(args.start, args.end)
        df = to_frame(items)
    if df.empty:
        print("no announcements matched")
        return 1
    if args.amount_from_pdf:
        df = fill_amounts_from_pdf(df)
    df.to_csv(args.out, index=False, encoding="utf-8-sig")
    print(f"wrote {args.out}: rows={len(df)} firms={df.firm_id.nunique()} "
          f"first={df.announce_date.min()} last={df.announce_date.max()}")
    print(df.type.value_counts().to_dict())
    print("amount parsed:", int(df.amount_cap_yi.notna().sum()), "bank parsed:", int((df.bank != "").sum()))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
