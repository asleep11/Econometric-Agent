"""Chat glue for the v0.8 research agent: routing decision, memory per conversation."""
from __future__ import annotations

import re
import threading
import time
from collections import OrderedDict

from .tool_llm import supports_agent

_STOCK_RE = re.compile(r"跌了|涨了|跌幅|涨幅|归因", re.I)


class Memory:
    def __init__(self, n=500, ttl=6 * 3600):
        self._d: OrderedDict[str, tuple[float, list[str]]] = OrderedDict()
        self._lock = threading.Lock()
        self.n, self.ttl = n, ttl

    def get(self, cid) -> str:
        if not cid:
            return ""
        with self._lock:
            hit = self._d.get(cid)
            if not hit or time.time() - hit[0] > self.ttl:
                self._d.pop(cid, None)
                return ""
            return "\n---\n".join(hit[1][-3:])

    def add(self, cid, text: str):
        if not cid:
            return
        with self._lock:
            items = (self._d.get(cid) or (0, []))[1] + [text]
            self._d[cid] = (time.time(), items[-3:])
            self._d.move_to_end(cid)
            while len(self._d) > self.n:
                self._d.popitem(last=False)

    def clear(self, cid):
        with self._lock:
            self._d.pop(cid, None)


MEMORY = Memory()


def use_agent(cfg, *, message: str, parsed: dict, kind: str, ima_options, panel_input,
              active_case_id: str | None = None) -> bool:
    """The agent handles everything except: no capable model; panel, literature (ima) and paper flows, which have
    their own reviewed pipelines; and single-stock attribution turns, which the dedicated engine answers with its
    case files (including short follow-ups about the active case)."""
    if not supports_agent(cfg) or panel_input or ima_options:
        return False
    if kind in ("paper", "file"):
        return False
    if re.search(r"策略|回测|择时|自主研究|自主编程|模拟|横截面|滚动回归",message):
        return True
    if parsed.get("stock") and parsed.get("event_date"):
        return False
    if parsed.get("stock") and (_STOCK_RE.search(message) or active_case_id):
        return False
    if active_case_id and not parsed.get("stock") and len(message) <= 16 and not re.search(
            r"美联储|国债|债|利率|CPI|GDP|汇率|指数|期货|政策|文件|模型|shock|冲击", message, re.I):
        return False  # short follow-up about the open stock case
    return True
