"""Deterministic verifier for external LLM commentary before displaying to users.

Blocks:
- Empty responses
- Any return/beta numeric claim when case is paused
- Decimal numbers not grounded in verified engine outputs
- Wrong event-day return sign (e.g. claiming 上涨 when actual_return < 0)
- Uncited dates not present in verified artifacts
- Causal assertions when identification is blocked
"""
from __future__ import annotations

import re
from typing import Any

from .. import schemas
from ..case import Case

_DEC_RE = re.compile(r"(?<![A-Za-z0-9_])([+-]?\d+\.\d+)(?![A-Za-z0-9_])")
_DATE_RE = re.compile(r"(?<!\d)(20\d{2}-\d{2}-\d{2})(?!\d)")
_URL_RE = re.compile(r"https?://\S+")

_NEG_MARKERS = ("不能", "不是", "无法", "并非", "不等于", "不代表", "不足以", "不可", "未", "没有", "不回答", "不认定", "不得")
_CAUSAL_PATTERNS = [
    r"完全由.{0,12}(新闻|公告|消息|事件|导致|造成|引发|驱动)",
    r"(新闻|公告|消息).{0,10}(导致|造成|引发|驱动|决定)了?",
    r"(证明|证实)了?因果",
    r"归因于.{0,8}(新闻|公告|消息)",
]
_COMMON_CONSTANTS = {
    0.0, 0.01, 0.05, 0.1, 0.10, 0.5, 0.9, 0.94, 0.95, 0.99,
    1.0, 2.0, 3.0, 4.0, 5.0, 10.0, 20.0, 40.0, 60.0, 90.0, 95.0, 99.0, 100.0, 120.0, 250.0, 252.0, 1.96,
}


def _extract_floats(text: str) -> list[float]:
    cleaned = _URL_RE.sub(" ", text)
    cleaned = _DATE_RE.sub(" ", cleaned)
    # Remove version tags like v0.2.0 or 0.2.0 inside identifiers
    cleaned = re.sub(r"v\d+\.\d+\.\d+", " ", cleaned, flags=re.IGNORECASE)
    vals: list[float] = []
    for m in _DEC_RE.finditer(cleaned):
        try:
            vals.append(float(m.group(1)))
        except ValueError:
            continue
    return vals


def _collect_allowed_numbers_and_dates(
    case: Case, engine_md: str, ext_results: dict[str, dict]
) -> tuple[list[float], set[str]]:
    allowed = list(_COMMON_CONSTANTS)
    texts = [engine_md]
    if case.report_path.exists():
        texts.append(case.report_path.read_text(encoding="utf-8"))
    if case.sensitivity_path.exists():
        texts.append(case.sensitivity_path.read_text(encoding="utf-8"))
    for res in (ext_results or {}).values():
        rpath = (res.get("artifacts") or {}).get("report")
        if rpath:
            from pathlib import Path

            p = Path(rpath)
            if p.exists():
                texts.append(p.read_text(encoding="utf-8"))
    if case.extended_dir.exists():
        for mp in case.extended_dir.glob("*_report.md"):
            texts.append(mp.read_text(encoding="utf-8"))

    dates: set[str] = set()
    cfg = case.load_config() if case.config_path.exists() else {}
    if cfg.get("event_date"):
        dates.add(str(cfg["event_date"]))

    for txt in texts:
        allowed.extend(_extract_floats(txt))
        for dm in _DATE_RE.finditer(txt):
            dates.add(dm.group(1))

    if case.ledger_path.exists():
        ldg = schemas.read_ledger(case.ledger_path)
        for col in schemas.LEDGER_NUMERIC_COLUMNS:
            if col in ldg.columns:
                for x in ldg[col].dropna().tolist():
                    fx = float(x)
                    allowed.append(fx)
                    allowed.append(fx * 100.0)
        for col in ("sample_start", "sample_end", "event_date"):
            if col in ldg.columns:
                dates.update(str(v) for v in ldg[col].dropna().tolist() if v)
    return allowed, dates


def verify_llm_narration(
    llm_text: str,
    *,
    case: Case,
    engine_md: str,
    ext_results: dict[str, dict] | None = None,
    paused_reason: str | None = None,
) -> dict[str, Any]:
    """Verify external LLM prose against verified engine artifacts before display."""
    text = str(llm_text or "").strip()
    if not text:
        return {"ok": False, "reason": "empty_llm_output"}

    # Split into sentences/clauses for negation-aware checks
    clauses = [c.strip() for c in re.split(r"[。！？；\n]+", text) if c.strip()]

    if paused_reason:
        if re.search(r"[+-]?\d+(?:\.\d+)?\s*%", text):
            return {"ok": False, "reason": "numeric_claim_while_paused"}
        return {"ok": True, "reason": "ok_paused_explanation"}

    did_res = (ext_results or {}).get("did")
    did_supported = bool(did_res and did_res.get("identification_verdict") == "conditional_did_supported")

    # 1. Causal boundary check
    if not did_supported:
        for cl in clauses:
            if any(neg in cl for neg in _NEG_MARKERS):
                continue
            for pat in _CAUSAL_PATTERNS:
                m = re.search(pat, cl)
                if m:
                    return {"ok": False, "reason": "causal_overclaim（违反非因果边界约束）"}

    # 2. Grounded numbers & dates check
    allowed_nums, allowed_dates = _collect_allowed_numbers_and_dates(case, engine_md, ext_results or {})
    cleaned = _URL_RE.sub(" ", text)
    for dm in _DATE_RE.finditer(cleaned):
        d = dm.group(1)
        if allowed_dates and d not in allowed_dates:
            return {"ok": False, "reason": f"unverified_date: {d}"}

    for val in _extract_floats(cleaned):
        if not any(abs(abs(val) - abs(ref)) <= 0.025 for ref in allowed_nums):
            return {"ok": False, "reason": "unverified_number（包含未在引擎产物中出现的数值）"}

    # 3. Return sign consistency check against adopted main run
    cfg = case.load_config() if case.config_path.exists() else {}
    stock_name = str(cfg.get("stock_name") or "")
    if case.ledger_path.exists():
        ldg = schemas.read_ledger(case.ledger_path)
        ad = ldg[ldg["adopted"] & (ldg["status"] == "ok") & (ldg["event_date"] == str(cfg.get("event_date")))]
        if not ad.empty:
            actual_r = float(ad.iloc[-1]["actual_return"])
            subj = r"(?:个股|股价|当日|当天|收)" + (f"|{re.escape(stock_name)}" if stock_name else "")
            for cl in clauses:
                if any(neg in cl for neg in _NEG_MARKERS) or "如果" in cl or "假设" in cl or "行业" in cl:
                    continue
                if actual_r < -1e-4 and re.search(rf"(?:{subj}).{{0,8}}(?:上涨|收涨|大涨|涨了)", cl):
                    return {"ok": False, "reason": f"sign_conflict: 实际收益为负 ({actual_r*100:+.2f}%)，但模型称上涨"}
                if actual_r > 1e-4 and re.search(rf"(?:{subj}).{{0,8}}(?:下跌|收跌|大跌|跌了)", cl):
                    return {"ok": False, "reason": f"sign_conflict: 实际收益为正 ({actual_r*100:+.2f}%)，但模型称下跌"}

    return {"ok": True, "reason": "verified"}
