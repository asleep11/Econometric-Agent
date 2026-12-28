"""Bridge between the chat orchestrator and the data hub.

v0.7.2: the orchestrator builds exactly one plan per turn (`plan_turn`) and
hands that same object to `answer`, which passes it unchanged to research.run.
Conversation context is kept per conversation_id in a small in-process store;
it holds only structured slots, never credentials or document text.
"""
from __future__ import annotations

import asyncio
import queue
import re
import threading
import time
from collections import OrderedDict
from pathlib import Path

from . import research
from .catalog import BY_KEY
from .planner import EXEC_TASKS, Plan, describe, make_plan

__all__ = ["make_plan", "plan_turn", "applicable", "answer", "STORE", "describe", "clarify"]

_CONV_RE = re.compile(r"^[A-Za-z0-9_.:-]{1,80}$")


class ContextStore:
    """Per-conversation structured slots with LRU and age limits."""

    def __init__(self, max_items: int = 500, ttl_s: int = 6 * 3600):
        self._d: OrderedDict[str, tuple[float, dict]] = OrderedDict()
        self._lock = threading.Lock()
        self.max_items, self.ttl_s = max_items, ttl_s

    @staticmethod
    def valid(cid) -> bool:
        return isinstance(cid, str) and bool(_CONV_RE.fullmatch(cid))

    def get(self, cid: str | None) -> dict | None:
        if not self.valid(cid):
            return None
        with self._lock:
            hit = self._d.get(cid)
            if not hit or time.time() - hit[0] > self.ttl_s:
                self._d.pop(cid, None)
                return None
            self._d.move_to_end(cid)
            return dict(hit[1])

    def put(self, cid: str | None, slots: dict) -> None:
        if not self.valid(cid):
            return
        with self._lock:
            self._d[cid] = (time.time(), dict(slots))
            self._d.move_to_end(cid)
            while len(self._d) > self.max_items:
                self._d.popitem(last=False)

    def clear(self, cid: str | None) -> None:
        if self.valid(cid):
            with self._lock:
                self._d.pop(cid, None)


STORE = ContextStore()


def plan_turn(message: str, conversation_id: str | None, *, proposal: dict | None = None,
              client_context: dict | None = None) -> Plan:
    """The single planning call for one chat turn."""
    ctx = STORE.get(conversation_id) if conversation_id else None
    if ctx is None and client_context:
        ctx = _sanitize_context(client_context)
    plan = make_plan(message, context=ctx, proposal=proposal)
    if plan.input_error:
        return plan  # invalid input never overwrites the last valid state
    if conversation_id and (plan.task != "lookup" or plan.variables or plan.event or plan.documents or plan.edb):
        STORE.put(conversation_id, plan.slots)
    return plan


def _sanitize_context(c: dict) -> dict | None:
    """Accept a client-sent context only through the same slot whitelist and types."""
    from .planner import MAX_EDB, SLOT_KEYS, TASKS, parse_edb
    if not isinstance(c, dict):
        return None
    out = {}
    for k, v in c.items():
        if k not in SLOT_KEYS and k != "gaps":
            continue
        if k in ("year", "month", "tenor") and isinstance(v, int):
            out[k] = v
        elif k == "task" and v in TASKS:
            out[k] = v
        elif k in ("subject",) and v in ("fed", "lpr", "rrr"):
            out[k] = v
        elif k == "claimed" and v in ("cut", "hike", "hold"):
            out[k] = v
        elif k == "issuer" and v in ("CN", "US"):
            out[k] = v
        elif k == "indicators" and isinstance(v, list):
            out[k] = [x for x in v if isinstance(x, str) and x in BY_KEY]
        elif k == "edb" and isinstance(v, list):
            # Same format check as the question text; a client cannot inject anything but an ID shape.
            out[k] = [i for x in v if isinstance(x, str) for i in parse_edb("ifind_edb:" + x)][:MAX_EDB]
        elif k in ("asset",) and v == "bond":
            out[k] = v
        elif k in ("latest", "documents", "pair") and isinstance(v, bool):
            out[k] = v
    return out or None


def applicable(plan: Plan) -> bool:
    return bool(plan.variables or plan.documents or plan.event or plan.edb)


def _offline_note(plan: Plan) -> str:
    items = [BY_KEY[k].name + (f"（{plan.region}）" if BY_KEY[k].regional else "") for k in plan.variables]
    extra = []
    if plan.event:
        extra.append({"fed": "核实美联储决议", "lpr": "核实 LPR 调整", "rrr": "核实降准"}[plan.event["subject"]])
    if plan.documents:
        extra.append("检索中央与地方政府文件")
    parts = ("获取 " + "、".join(items)) if items else ""
    todo = "；".join(p for p in [parts, *extra] if p)
    head = (f"**数据计划** 当前为「离线快照复算」，没有联网，本地也没有覆盖研究区间的快照。切换到「🌐 联网取数」后会自动{todo}，"
            f"研究区间 {plan.study_start} 至 {plan.study_end}，失败的来源会自动换下一个。")
    if plan.edb:
        head += ("\n\niFinD EDB（" + "、".join(plan.edb) + "）不能离线取数，需要联网并连接 iFinD 账户；"
                 "iFinD 数据不写入共享快照。")
    return head


async def answer(plan: Plan, project_root: Path, *, offline: bool, emit_stage) -> dict:
    """Execute a validated plan. Returns {"md", "ok", "status", "run_id"}."""
    if offline:
        from .hub import load_matching
        if not any(load_matching(project_root, k, plan.region if BY_KEY[k].regional else None,
                                 plan.start, plan.end)[0] for k in plan.required_variables or plan.variables):
            emit_stage("hub", "paused", "离线模式 · 未联网取数")
            return {"md": _offline_note(plan), "ok": False, "status": "unavailable", "run_id": None}
    q: queue.Queue = queue.Queue()

    def progress(stage, status, detail):
        q.put((stage, status, detail))

    task = asyncio.create_task(asyncio.to_thread(research.run, plan.question, project_root, offline=offline,
                                                 plan=plan, progress=progress))
    while not task.done():
        await asyncio.sleep(0.2)
        while not q.empty():
            s, st, d = q.get_nowait()
            emit_stage("hub_" + s, st, d)
    while not q.empty():
        s, st, d = q.get_nowait()
        emit_stage("hub_" + s, st, d)
    try:
        out = task.result()
    except Exception as exc:  # noqa: BLE001
        emit_stage("hub", "warning", f"联网取数失败：{type(exc).__name__}")
        return {"md": f"联网取数失败（{type(exc).__name__}: {str(exc)[:200]}），未做分析。", "ok": False,
                "status": "unavailable", "run_id": None}
    st = out["status"]
    label = {"complete": "已回答", "partial": "部分完成", "unavailable": "核心数据不可用"}[st]
    emit_stage("hub", "done" if st == "complete" else "warning", f"{label} · hub_runs/{out['run_id']}")
    return {"md": out["answer"], "ok": out["ok"], "status": st, "run_id": out["run_id"]}


def clarify(plan: Plan) -> str:
    """Ask only for the fields that are missing, and say what is already understood."""
    known = describe(plan)
    lines = []
    if known and known != "研究问题":
        lines.append("已理解：" + known + "。")
    lines.append("还需要：" + "；".join(plan.missing) + "。")
    lines.append("直接回复缺的条件即可，例如「2026 12月 10年期 中国」，已确认的条件会保留。")
    return "\n\n".join(lines)


def is_exec(plan: Plan) -> bool:
    return plan.task in EXEC_TASKS
