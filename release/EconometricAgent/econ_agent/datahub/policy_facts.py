"""Policy fact cards: verified, sourced timelines for Chinese policy tools.

The chat agent's policy statements used to come from model memory. This module
loads `policy_facts.yaml` (dated facts + scale statistics, each with a source)
so that dates, parameters and amounts in an answer can be traced to a card id
(`pf_*` / `st_*`) instead of being recalled.
"""
from __future__ import annotations

import re
from pathlib import Path

import yaml

_PATH = Path(__file__).with_name("policy_facts.yaml")


def _load() -> dict:
    with _PATH.open(encoding="utf8") as fh:
        data = yaml.safe_load(fh) or {}
    data.setdefault("topics", [])
    data.setdefault("facts", [])
    data.setdefault("stats", [])
    return data


def topic_ids() -> list[str]:
    return [t["id"] for t in _load()["topics"]]


def _match_topic(data: dict, topic: str | None, query: str | None) -> str | None:
    text = " ".join(x for x in (topic, query) if x)
    if not text:
        return None
    for t in data["topics"]:
        names = [t.get("id", ""), t.get("name", ""), *t.get("aliases", [])]
        if any(n and n in text for n in names):
            return t["id"]
    return None


def _hit(obj: dict, q: str) -> bool:
    blob = " ".join(
        str(v) for v in obj.values() if isinstance(v, (str, int, float))
    ) + " " + " ".join(str(v) for v in (obj.get("params") or {}).items())
    return q in blob


def search(topic: str | None = None, query: str | None = None,
           start: str | None = None, end: str | None = None) -> dict:
    """Return fact cards and scale statistics matching a topic or free-text query.

    Results are sorted by date; `is_first_announcement` / `is_launch` mark the two
    dates that an event study must keep apart.
    """
    data = _load()
    tid = _match_topic(data, topic, query)
    if (topic or query) and tid is None:
        return {"topic": None, "topic_name": "", "available_topics": {t["id"]: t.get("name", t["id"]) for t in data["topics"]},
                "count": 0, "facts": [], "stats": [],
                "note": "未匹配到主题；未收录的事实请写 [待核验]。"}
    facts = [f for f in data["facts"] if tid is None or f.get("topic") == tid]
    stats = [s for s in data["stats"] if tid is None or s.get("topic") == tid]
    q = (query or "").strip()
    if q and q not in (tid or ""):
        narrowed = [f for f in facts if _hit(f, q)] or facts
        facts = narrowed
    if start:
        facts = [f for f in facts if str(f.get("date", "")) >= start]
        stats = [s for s in stats if str(s.get("as_of", "")) >= start]
    if end:
        facts = [f for f in facts if str(f.get("date", "")) <= end]
        stats = [s for s in stats if str(s.get("as_of", "")) <= end]
    facts = sorted(facts, key=lambda f: str(f.get("date")))
    stats = sorted(stats, key=lambda s: str(s.get("as_of")))
    topic_names = {t["id"]: t.get("name", t["id"]) for t in data["topics"]}
    out_facts = []
    for f in facts:
        f = dict(f)
        f["date"] = str(f.get("date"))
        out_facts.append({
            **f,
            "is_first_announcement": f.get("kind") == "announcement",
            "is_launch": f.get("kind") == "launch",
        })
    out_stats = [{**s, "as_of": str(s.get("as_of"))} for s in stats]
    return {
        "topic": tid,
        "topic_name": topic_names.get(tid, "") if tid else "",
        "available_topics": topic_names,
        "count": len(out_facts),
        "facts": out_facts,
        "stats": out_stats,
        "note": "时间线只能引用本结果中的 id 与日期；未收录的日期写 [待核验]，不得凭记忆补。"
                " stats 的 scope 区分公告上限/签约/发放/意向，不得合并成一个“规模”。",
    }


def known_ids() -> set[str]:
    data = _load()
    return {str(x["id"]) for x in data["facts"]} | {str(x["id"]) for x in data["stats"]}


_ID_RE = re.compile(r"\b(pf_[a-z0-9_]+|st_[a-z0-9_]+)\b")


def cited_ids(text: str) -> list[str]:
    """Card ids that appear in an answer (used by the evidence check)."""
    return list(dict.fromkeys(_ID_RE.findall(text or "")))
