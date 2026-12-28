"""One graph per request. Tools are case-bound and never accept paths from a model."""

from pathlib import Path
from typing import TypedDict
from uuid import uuid4

from langchain.tools import tool
from langgraph.graph import StateGraph, START, END
from langgraph.config import get_stream_writer
from langgraph.checkpoint.sqlite.aio import AsyncSqliteSaver

from .. import review


class ResearchState(TypedDict, total=False):
    run_id: str
    parsed: dict
    route: str
    case_id: str
    case_note: str
    followup: bool
    pause: str | None
    snapshot: str
    news: dict | None
    market_summary: str
    extensions: list[str]
    data_auditor: dict
    compute_verifier: dict
    method_reviewer: dict
    reviewed: bool
    batch: str
    design: list[dict]


def emit(event):
    get_stream_writer()(event)


def skill_tool(name, case, fn):
    """Use bundled skill descriptions lazily, binding only developer-supplied callables."""
    path = (
        Path(__file__).resolve().parents[2] / ".claude" / "skills" / name / "SKILL.md"
    )
    description = fn.__doc__ or name
    if path.is_file():
        header = path.read_text(encoding="utf-8").split("---", 2)
        if len(header) == 3:
            description = next(
                (
                    line.partition(":")[2].strip()
                    for line in header[1].splitlines()
                    if line.startswith("description:")
                ),
                description,
            )

    @tool(name, description=description)
    def invoke_case() -> dict:
        return fn(case)

    return invoke_case


def build_graph(
    classify,
    panel_check,
    panel_run,
    literature,
    read_papers,
    propose,
    challenge,
    design,
    plan,
    acquire,
    check_sample,
    compute,
    resolve,
    judge,
    respond,
):
    g = StateGraph(ResearchState)
    for name, node in [
        ("classify", classify),
        ("panel_check", panel_check),
        ("panel_run", panel_run),
        ("literature", literature),
        ("read_papers", read_papers),
        ("propose", propose),
        ("challenge", challenge),
        ("design", design),
        ("plan", plan),
        ("acquire", acquire),
        ("check_sample", check_sample),
        ("estimate", compute),
        ("judge", judge),
        ("respond", respond),
    ]:
        g.add_node(name, node)

    def route(state):
        return state["route"]

    def audit(state):
        emit(
            {
                "type": "stage",
                "stage": "review",
                "status": "running",
                "detail": "并行复核数据、计算与识别假设",
            }
        )
        return {}

    def reviewer(key, fn, label):
        async def run(state: ResearchState):
            try:
                result = await skill_tool(key, resolve(state), fn).ainvoke({})
                if (
                    not isinstance(result.get("blocking"), int)
                    or not isinstance(result.get("findings"), list)
                    or not result.get("verdict")
                ):
                    raise ValueError("incomplete reviewer response")
            except Exception as exc:
                result = {
                    "agent": key.replace("_", "-"),
                    "blocking": 1,
                    "verdict": "复核未完成",
                    "findings": [
                        {
                            "severity": "blocking",
                            "claim": label + "检查中断",
                            "stage": "review",
                            "evidence": type(exc).__name__,
                        }
                    ],
                }
            emit(
                {
                    "type": "stage",
                    "stage": key,
                    "status": "warning" if result["blocking"] else "done",
                    "detail": f"{label} · {result['blocking']} 个阻塞项",
                }
            )
            return {key: result}

        return run

    g.add_node("audit", audit)
    g.add_edge(START, "classify")
    g.add_conditional_edges(
        "classify",
        route,
        {
            "stop": END,
            "complete": END,
            "partial": END,
            "plan": "plan",
            "literature": "literature",
            "panel_check": "panel_check",
        },
    )
    g.add_conditional_edges(
        "panel_check",
        route,
        {"paused": END, "panel_run": "panel_run", "literature": "literature"},
    )
    g.add_edge("panel_run", END)
    g.add_conditional_edges("literature", route, ["design", "read_papers"])
    g.add_conditional_edges("read_papers", route, ["design", "propose"])
    g.add_conditional_edges("propose", route, ["challenge", "design"])
    g.add_conditional_edges("challenge", route, ["propose", "design"])
    g.add_conditional_edges(
        "design",
        route,
        {"stop": END, "complete": END,
            "partial": END, "plan": "plan", "panel_run": "panel_run"},
    )
    g.add_conditional_edges("plan", route, ["audit", "respond", "acquire"])
    g.add_edge("acquire", "check_sample")
    g.add_conditional_edges("check_sample", route, ["estimate", "respond"])
    g.add_edge("estimate", "audit")
    branches = []
    for key, fn, label in [
        ("data_auditor", review.audit_data, "数据来源与时间"),
        ("compute_verifier", review.verify_compute, "独立复算"),
        ("method_reviewer", review.review_methods, "方法与表述"),
    ]:
        name = "run_" + key
        branches.append(name)
        g.add_node(name, reviewer(key, fn, label))
        g.add_edge("audit", name)
    g.add_edge(branches, "judge")
    g.add_edge("judge", "respond")
    g.add_edge("respond", END)
    return g


async def execute_graph(root, builder, active_case_id):
    run_id = uuid4().hex
    folder = root / ".research"
    folder.mkdir(exist_ok=True)
    config = {"configurable": {"thread_id": run_id}, "recursion_limit": 24}
    async with AsyncSqliteSaver.from_conn_string(
        str(folder / "checkpoints.sqlite")
    ) as saver:
        graph = builder.compile(checkpointer=saver)
        async for event in graph.astream(
            {"run_id": run_id}, config, stream_mode="custom"
        ):
            yield {**event, "run_id": run_id}
        final = (await graph.aget_state(config)).values
    yield {
        "type": "done",
        "run_id": run_id,
        "case_id": final.get("case_id"),
        "status": final["route"],
    }


async def run_summary(root, run_id):
    """Return only the non-secret progress fields from the last committed step."""
    path = root / ".research" / "checkpoints.sqlite"
    if not path.is_file():
        return None
    async with AsyncSqliteSaver.from_conn_string(str(path)) as saver:
        item = await saver.aget_tuple({"configurable": {"thread_id": run_id}})
        if item is None:
            return None
        state = item.checkpoint["channel_values"]
        status = state.get("route")
        return {
            "run_id": run_id,
            "case_id": state.get("case_id"),
            "status": status
            if status in {"complete", "paused", "stop"}
            else "incomplete",
            "step": item.metadata.get("step"),
            "snapshot": state.get("snapshot"),
            "batch": state.get("batch"),
            "reviewed": bool(state.get("reviewed")),
            "tasks": state.get("parsed", {}).get("tasks", []),
        }
