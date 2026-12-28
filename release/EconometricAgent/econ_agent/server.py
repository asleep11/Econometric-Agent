"""Starlette REST + SSE web server for the Econometric Agent HTML chat interface."""
from __future__ import annotations

import asyncio
import json
import os
import re
from pathlib import Path
from typing import Any

import uvicorn
from starlette.applications import Starlette
from starlette.middleware.cors import CORSMiddleware
from starlette.requests import Request
from starlette.responses import FileResponse, JSONResponse, Response, StreamingResponse
from starlette.routing import Mount, Route
from starlette.staticfiles import StaticFiles

from . import ifind_web
from .expert import web as expert_web
from .datahub import ifind
from . import __version__, integrate, models, news, packaging, report, review, schemas, validate
from .agent import PROVIDER_PRESETS, ModelConfig, list_remote_models, test_connection
from .agent.literature import automatic_options, available_libraries, search as search_literature
from .agent.workflow import run_summary
from .agent.intake import MODES
from .datahub import chat as hub_chat
from .agent.orchestrator import parse_user_request, run_chat_stream
from .case import Case
from .estimate import PipelinePaused
from .providers import module_available
from .providers.openbb_provider import OpenBBProvider
from .validity import inspect_case_validity

_SAFE_ID_RE = re.compile(r"^[A-Za-z0-9._-]+$")
_STATIC_DIR = Path(__file__).parent / "web" / "static"


def _safe_case(project_root: Path, case_id: str) -> Case | None:
    if not case_id or not _SAFE_ID_RE.fullmatch(case_id) or ".." in case_id:
        return None
    p = (project_root / "cases" / case_id).resolve()
    if p.parent != (project_root / "cases").resolve() or not p.exists():
        return None
    return Case(p)


def _read_text_safe(path: Path) -> str:
    return path.read_text(encoding="utf-8") if path.exists() else ""


def build_case_payload(case: Case) -> dict[str, Any]:
    cfg = case.load_config()
    st = case.read_json(case.data_status_path) if case.data_status_path.exists() else {}
    auto_rev = case.read_json(case.auto_review_path) if case.auto_review_path.exists() else None
    news_m = case.read_json(case.news_manifest_path) if case.news_manifest_path.exists() else None
    validity = inspect_case_validity(case)

    deliverable_ok = bool(validity["deliverable_valid"])
    if deliverable_ok:
        figures = sorted(p.name for p in case.figures_dir.glob("*.png")) if case.figures_dir.exists() else []
        ext_reports = {}
        if case.extended_dir.exists():
            for mp in sorted(case.extended_dir.glob("*_report.md")):
                ext_reports[mp.stem.replace("_report", "")] = _read_text_safe(mp)
        m = validity.get("adopted_row")
        main_summary = None
        if m is not None:
            main_summary = {
                "run_id": str(m["run_id"]),
                "snapshot_id": str(m["snapshot_id"]),
                "beta": float(m["beta"]),
                "actual_return": float(m["actual_return"]),
                "benchmark_contribution": float(m["benchmark_contribution"]),
                "unexplained_return": float(m["unexplained_return"]),
                "p_value": float(m["p_value"]),
                "n": int(m["n"]),
            }
        report_md = _read_text_safe(case.report_path)
        sensitivity_md = _read_text_safe(case.sensitivity_path)
    else:
        figures = []
        ext_reports = {}
        main_summary = None
        reason_txt = "; ".join(validity["reasons"]) or "状态暂停或与当前参数不一致"
        report_md = (
            f"# ⛔ 当前案例处于暂停、过期或复核阻塞状态（{cfg.get('case_id', case.root.name)}）\n\n"
            f"- 当前配置事件日：`{cfg.get('event_date')}`\n"
            f"- 当前价格口径：`{cfg.get('price_basis')}`\n"
            f"- 状态：`{st.get('status_label', '未就绪')}`（`{st.get('status', 'pause')}`）\n"
            f"- 原因：`{reason_txt}`\n\n"
            "> 按停机与防误导规则，旧批次报告、摘要与图表已隐藏；历史运行记录仍可在「模型台账」中按原事件日与批次编号追溯。"
        )
        sensitivity_md = ""

    return {
        "case_id": cfg.get("case_id", case.root.name),
        "stock_name": cfg.get("stock_name", "个股"),
        "market_name": cfg.get("market_name", "沪深300"),
        "industry_name": cfg.get("industry_name", "行业指数"),
        "event_date": cfg.get("event_date"),
        "price_basis": cfg.get("price_basis"),
        "main_window": cfg.get("main_window"),
        "status": st.get("status", "unknown"),
        "status_label": st.get("status_label", "未知"),
        "deliverable_valid": deliverable_ok,
        "validity_reasons": validity["reasons"],
        "data_status": st,
        "news_manifest": news_m,
        "main_summary": main_summary,
        "figures": figures,
        "auto_review": auto_rev,
        "artifacts": {
            "report.md": report_md,
            "sensitivity.md": sensitivity_md,
            "data_checks.md": _read_text_safe(case.data_checks_path),
            "review_report.md": _read_text_safe(case.review_report_path),
            "research_spec.md": _read_text_safe(case.research_spec_path),
            "identification.md": _read_text_safe(case.identification_path),
            "specification_ledger.csv": _read_text_safe(case.ledger_path),
            "data_manifest.csv": _read_text_safe(case.manifest_path),
            "events_aligned.csv": _read_text_safe(case.events_aligned_path),
            "inputs/events.csv": _read_text_safe(case.events_input_path),
        },
        "extended_reports": ext_reports,
    }


def _list_cases(project_root: Path) -> list[dict]:
    cases_dir = project_root / "cases"
    if not cases_dir.exists():
        return []
    out = []
    for p in sorted(cases_dir.iterdir()):
        if not p.is_dir() or not (p / "case_config.json").exists():
            continue
        c = Case(p)
        cfg = c.load_config()
        st = c.read_json(c.data_status_path) if c.data_status_path.exists() else {}
        out.append({
            "case_id": cfg.get("case_id", p.name),
            "stock_name": cfg.get("stock_name", p.name),
            "event_date": cfg.get("event_date"),
            "main_window": cfg.get("main_window"),
            "price_basis": cfg.get("price_basis"),
            "status": st.get("status", "unknown"),
            "status_label": st.get("status_label", "未运行"),
        })
    return out


def _sync_or_invalidate_extended(case: Case, is_paused: bool) -> None:
    if not case.extended_dir.exists():
        return
    if is_paused:
        for p in case.extended_dir.glob("*"):
            if p.is_file():
                p.unlink()
        return
    for name, fn in (
        ("describe", models.run_descriptive_analysis),
        ("forecast", models.run_volatility_forecast),
        ("did", models.run_causal_event_study),
        ("var", models.run_var_for_case),
    ):
        jp = case.extended_dir / f"{name}.json"
        if jp.exists():
            try:
                fn(case)
            except Exception:  # noqa: BLE001
                jp.unlink(missing_ok=True)
                (case.extended_dir / f"{name}_report.md").unlink(missing_ok=True)


def create_app(project_root: Path | None = None) -> Starlette:
    root = Path(project_root or ".").resolve()

    bundled_models_path = root / "config" / "bundled_models.json"

    # A project uses shared case files. Serialize chat writes in this web process.
    chat_lock = asyncio.Lock()

    async def locked_chat(**kwargs):
        session = kwargs.pop("ifind_session", None)
        async with chat_lock:
            with ifind.use(session):
                async for event in run_chat_stream(**kwargs):
                    yield event

    async def api_run(request: Request) -> Response:
        key=request.path_params["run_id"]
        info=await run_summary(root,key) if re.fullmatch("[a-f0-9]{32}",key) else None
        if not info:
            return JSONResponse({"error":"run not found"},status_code=404)
        return JSONResponse(info)

    async def index(request: Request) -> Response:
        idx = _STATIC_DIR / "index.html"
        return FileResponse(idx, media_type="text/html; charset=utf-8")

    async def api_health(request: Request) -> Response:
        return JSONResponse({
            "ok": True,
            "version": __version__,
            "orchestrator": "LangGraph",
            "providers": {
                "openbb": OpenBBProvider.available(),
                "akshare": module_available("akshare"),
                "yfinance": module_available("yfinance"),
            },
            "cases_count": len(_list_cases(root)),
        })

    async def api_hub_figure(request: Request) -> Response:
        run_id = request.path_params["run_id"]
        if not _SAFE_ID_RE.fullmatch(run_id) or not run_id.startswith("hub_"):
            return JSONResponse({"error": "invalid run"}, status_code=404)
        base = (root / "hub_runs").resolve()
        fpath = (base / run_id / "figures" / "series.png").resolve()
        if base not in fpath.parents or not fpath.exists():
            return JSONResponse({"error": "figure not found"}, status_code=404)
        return FileResponse(fpath, media_type="image/png", headers={"Cache-Control": "no-cache"})

    async def api_agent_figure(request: Request) -> Response:
        run_id, fid = request.path_params["run_id"], request.path_params["fid"]
        if not re.fullmatch(r"(?:agent|daily|hub)_\d{8}_\d{6}_[0-9a-f]{6}", run_id) or not re.fullmatch(r"f\d{1,3}", fid):
            return JSONResponse({"error": "invalid figure"}, status_code=404)
        base = (root / "hub_runs").resolve()
        fpath = (base / run_id / "figures" / f"{fid}.png").resolve()
        if base not in fpath.parents or not fpath.exists():
            return JSONResponse({"error": "figure not found"}, status_code=404)
        return FileResponse(fpath, media_type="image/png", headers={"Cache-Control": "no-cache"})

    async def api_hub_catalog(request: Request) -> Response:
        from .datahub import catalog as hub_catalog
        q = request.query_params.get("q", "")
        return JSONResponse({"variables": [
            {"key": v.key, "name": v.name, "category": v.category, "frequency": v.frequency, "unit": v.unit,
             "regional": v.regional, "sources": [s.label for s in v.sources]}
            for v in hub_catalog.search(q)]})

    async def api_presets(request: Request) -> Response:
        return JSONResponse({"presets": PROVIDER_PRESETS})

    async def api_get_bundled_models(request: Request) -> Response:
        if not bundled_models_path.exists():
            return JSONResponse({"ok": True, "exists": False, "models": [], "active_model_id": "builtin"})
        try:
            data = json.loads(bundled_models_path.read_text(encoding="utf-8"))
            models_list = data.get("models") if isinstance(data.get("models"), list) else []
            active_id = str(data.get("active_model_id") or (models_list[0].get("id") if models_list else "builtin"))
            return JSONResponse({"ok": True, "exists": True, "models": models_list, "active_model_id": active_id})
        except Exception as exc:  # noqa: BLE001
            return JSONResponse({"ok": False, "exists": True, "models": [], "active_model_id": "builtin", "error": str(exc)}, status_code=500)

    async def api_save_bundled_models(request: Request) -> Response:
        body = await request.json()
        raw_models = body.get("models") if isinstance(body.get("models"), list) else []
        clean_models: list[dict[str, Any]] = []
        for m in raw_models:
            mc = ModelConfig.from_dict(m)
            if mc.protocol == "builtin" or mc.id == "builtin":
                continue
            clean_models.append({
                "id": mc.id,
                "name": mc.name,
                "protocol": mc.protocol,
                "base_url": mc.base_url,
                "api_key": mc.api_key,
                "model": mc.model,
                "temperature": mc.temperature,
                "extra_headers": mc.extra_headers,
            })
        active_id = str(body.get("active_model_id") or (clean_models[0]["id"] if clean_models else "builtin"))
        bundled_models_path.parent.mkdir(parents=True, exist_ok=True)
        bundled_models_path.write_text(
            json.dumps({"models": clean_models, "active_model_id": active_id}, ensure_ascii=False, indent=2),
            encoding="utf-8",
        )
        return JSONResponse({"ok": True, "exists": True, "count": len(clean_models), "path": "config/bundled_models.json"})

    async def api_delete_bundled_models(request: Request) -> Response:
        bundled_models_path.unlink(missing_ok=True)
        return JSONResponse({"ok": True, "exists": False})

    async def api_test_model(request: Request) -> Response:
        body = await request.json()
        cfg = ModelConfig.from_dict(body.get("model_config") or body)
        res = await test_connection(cfg)
        return JSONResponse(res)

    async def api_fetch_models(request: Request) -> Response:
        body = await request.json()
        cfg = ModelConfig.from_dict(body.get("model_config") or body)
        try:
            items = await list_remote_models(cfg)
            return JSONResponse({"ok": True, "models": items})
        except Exception as exc:  # noqa: BLE001
            return JSONResponse({"ok": False, "models": [], "error": f"{type(exc).__name__}: {str(exc)[:280]}"}, status_code=200)

    async def api_cases(request: Request) -> Response:
        return JSONResponse({"cases": _list_cases(root)})

    async def api_case_detail(request: Request) -> Response:
        case = _safe_case(root, request.path_params["case_id"])
        if case is None:
            return JSONResponse({"error": "case not found"}, status_code=404)
        return JSONResponse(build_case_payload(case))

    async def api_case_figure(request: Request) -> Response:
        case = _safe_case(root, request.path_params["case_id"])
        fname = request.path_params["filename"]
        if case is None or not _SAFE_ID_RE.fullmatch(fname) or not fname.endswith(".png"):
            return JSONResponse({"error": "invalid figure path"}, status_code=404)
        validity = inspect_case_validity(case)
        if not validity["deliverable_valid"]:
            return JSONResponse(
                {"error": "case paused, stale, or review blocked; figures unavailable", "reasons": validity["reasons"]},
                status_code=409,
            )
        fpath = (case.figures_dir / fname).resolve()
        if fpath.parent != case.figures_dir.resolve() or not fpath.exists():
            return JSONResponse({"error": "figure not found"}, status_code=404)
        return FileResponse(fpath, media_type="image/png", headers={"Cache-Control": "no-cache"})

    async def api_add_event(request: Request) -> Response:
        case = _safe_case(root, request.path_params["case_id"])
        if case is None:
            return JSONResponse({"error": "case not found"}, status_code=404)
        body = await request.json()
        try:
            added = news.add_manual_event(
                case,
                title=body.get("title", ""),
                first_public_at=body.get("first_public_at", ""),
                timezone_name=body.get("timezone", "Asia/Shanghai"),
                source=body.get("source", "manual"),
                source_url=body.get("source_url", ""),
            )
        except ValueError as exc:
            return JSONResponse({"error": str(exc)}, status_code=400)

        if body.get("rerun", True) and case.manifest_path.exists():
            await asyncio.to_thread(integrate.run_integrate, case)
            st = await asyncio.to_thread(validate.run_validate, case)
            is_paused = st["status"] == schemas.STATUS_PAUSE
            await asyncio.to_thread(_sync_or_invalidate_extended, case, is_paused)
            if not is_paused and case.ledger_path.exists():
                await asyncio.to_thread(report.run_report, case)
                await asyncio.to_thread(review.run_full_review, case, preserve_existing=True)

        return JSONResponse({"ok": True, "added": added, "case_data": build_case_payload(case)})

    async def api_review_case(request: Request) -> Response:
        case = _safe_case(root, request.path_params["case_id"])
        if case is None:
            return JSONResponse({"error": "case not found"}, status_code=404)
        out = await asyncio.to_thread(review.run_full_review, case, preserve_existing=True)
        return JSONResponse({"ok": True, "review": out, "case_data": build_case_payload(case)})

    async def api_package_case(request: Request) -> Response:
        case = _safe_case(root, request.path_params["case_id"])
        if case is None:
            return JSONResponse({"error": "case not found"}, status_code=404)
        try:
            zpath = await asyncio.to_thread(packaging.build_replication_package, case)
        except PipelinePaused as exc:
            return JSONResponse({"error": str(exc)}, status_code=409)
        return FileResponse(zpath, media_type="application/zip", filename=zpath.name)

    async def _chat_request(request: Request):
        """Shared validation for /api/chat and /api/chat/stream. Returns kwargs or a JSONResponse."""
        try:
            body = await request.json()
        except Exception:  # noqa: BLE001
            return JSONResponse({"error": "invalid JSON body"}, status_code=400)
        if not isinstance(body, dict):
            return JSONResponse({"error": "invalid JSON body"}, status_code=400)
        message = str(body.get("message") or "").strip()
        if not message:
            return JSONResponse({"error": "message is required"}, status_code=400)
        mode = body.get("mode", "daily")
        if not isinstance(mode, str) or mode not in MODES:
            return JSONResponse({"error":"invalid mode"},status_code=400)
        ima_options=automatic_options(request,body.pop("ima",None))
        if isinstance(ima_options,JSONResponse):
            return ima_options
        if mode=="deep" and ima_options and not ima_options.get("panel"):
            raw=body.get("_proposal_parameters",{})
            if not isinstance(raw,dict):
                return JSONResponse({"error":"研究选项无效"},400)
            for k in ["zh","en","library"]:
                if not isinstance(raw.get(k,""),str) or len(raw.get(k,""))>(512 if k=="library" else 80):
                    return JSONResponse({"error":"检索词或知识库参数无效"},400)
            if raw.get("zh"):
                ima_options["terms"]={"zh":raw["zh"],"en":raw.get("en","")}
            if raw.get("library") and not ima_options.get("pdfs"):
                ima_options["selected_id"]=raw["library"]
        history = body.get("history") or []
        if not isinstance(history, list):
            history = []
        mcfg = ModelConfig.from_dict(body.get("model_config"))
        active_case = body.get("active_case_id")
        if active_case is not None and (not isinstance(active_case,str) or (active_case and _safe_case(root,active_case) is None)):
            return JSONResponse({"error":"invalid active_case_id"},status_code=400)
        conv = body.get("conversation_id")
        if conv is not None and not hub_chat.STORE.valid(conv):
            return JSONResponse({"error":"invalid conversation_id"},status_code=400)
        if body.get("reset_context") and conv:
            hub_chat.STORE.clear(conv)
            from .agent.agent_chat import MEMORY
            MEMORY.clear(conv)
        ctx = body.get("context") if isinstance(body.get("context"), dict) else None
        return dict(project_root=root, message=message, history=history, model_config=mcfg,
                    ima_options=ima_options, mode=mode, active_case_id=active_case,
                    offline=bool(body.get("offline", True)), case_payload_builder=build_case_payload,
                    conversation_id=conv, client_context=ctx,
                    ifind_session=ifind_web.session_for(request))

    def _business_status(route, planning):
        """complete / partial / needs_input / unavailable / invalid, stable across both endpoints."""
        if planning and planning.get("status"):
            return planning["status"]
        return {"complete": "complete", "partial": "partial", "paused": "unavailable"}.get(route, "needs_input" if route == "stop" else route)

    async def api_chat_stream(request: Request) -> Response:
        kw = await _chat_request(request)
        if isinstance(kw, JSONResponse):
            return kw

        async def event_gen():
            planning = None
            try:
                async for ev in locked_chat(**kw):
                    if ev.get("type") == "planning":
                        planning = ev
                    if ev.get("type") == "done":
                        ev = {**ev, "route": ev.get("status"), "result": _business_status(ev.get("status"), planning),
                              "conversation_id": kw["conversation_id"]}
                    yield f"data: {json.dumps(ev, ensure_ascii=False, default=str)}\n\n"
            except Exception as exc:  # noqa: BLE001 - always end the stream with a recoverable message
                msg = f"处理失败（{type(exc).__name__}），请修改问题后重试。"
                yield f"data: {json.dumps({'type':'token','text':msg}, ensure_ascii=False)}\n\n"
                yield f"data: {json.dumps({'type':'done','status':'stop','route':'stop','result':'error'})}\n\n"

        return StreamingResponse(
            event_gen(),
            media_type="text/event-stream",
            headers={"Cache-Control": "no-cache", "X-Accel-Buffering": "no"},
        )

    async def api_chat(request: Request) -> Response:
        kw = await _chat_request(request)
        if isinstance(kw, JSONResponse):
            return kw
        pre = parse_user_request(kw["message"], active_case_id=kw["active_case_id"], project_root=root, offline=kw["offline"])
        if pre.get("input_error"):
            return JSONResponse({"error": pre["input_error"], "result": "invalid"}, status_code=400)

        stages = []
        tokens = []
        case_data = None
        evidence = None
        planning = None
        final_case_id = None
        run_id = status = None
        try:
            async for ev in locked_chat(**kw):
                if ev["type"] == "stage":
                    stages.append(ev)
                elif ev["type"] == "planning":
                    planning = ev
                elif ev["type"] == "token":
                    tokens.append(ev["text"])
                elif ev["type"] == "literature":
                    evidence = ev["evidence"]
                elif ev["type"] == "artifacts":
                    case_data = ev["case_data"]
                    final_case_id = ev["case_id"]
                elif ev["type"] == "done":
                    run_id, status = ev.get("run_id"), ev.get("status")
                    final_case_id = ev.get("case_id") or final_case_id
        except Exception as exc:  # noqa: BLE001
            return JSONResponse({"error": f"处理失败（{type(exc).__name__}），请修改问题后重试。", "result": "error",
                                 "reply": "".join(tokens), "stages": stages}, status_code=422)

        return JSONResponse({
            "run_id": run_id, "status": status, "route": status, "result": _business_status(status, planning),
            "planning":planning, "conversation_id": kw["conversation_id"],
            "literature":evidence,
            "reply": "".join(tokens),
            "stages": stages,
            "case_id": final_case_id,
            "case_data": case_data,
        })

    async def research_data(request):
        from .agent.literature import is_local
        from .datahub.collect import collect
        if not is_local(request):
            return JSONResponse({"error":"仅支持本机页面"},403)
        try:
            body=await request.json()
            if not isinstance(body,dict) or body.get("online") is not True or not isinstance(body.get("question"),str) or not 0<len(body["question"].strip())<=4000:
                raise ValueError()
        except ValueError:
            return JSONResponse({"error":"请开启联网取数并输入问题，最多 4000 字"},400)
        summary,token=await collect(body["question"],root,lambda *a:None)
        return JSONResponse({"summary":summary,"token":token},headers={"Cache-Control":"no-store"})

    async def research_zip(request):
        token=request.path_params["token"]
        if not re.fullmatch("[0-9a-f]{32}",token):
            return Response(status_code=404)
        directory=root/"hub_runs"/"public_data"
        path=directory/(token+".zip")
        if not path.is_file() or path.is_symlink() or root not in path.resolve().parents:
            return Response(status_code=404)
        return FileResponse(path,media_type="application/zip",filename="research_"+token[:8]+".zip",headers={"Cache-Control":"no-store"})

    routes = [
        Route("/api/research-data",research_data,methods=["POST"]),
        Route("/api/research-data/{token}",research_zip,methods=["GET"]),
        Route("/", index, methods=["GET"]),
        Route("/api/runs/{run_id}", api_run, methods=["GET"]),
        Route("/api/ima/libraries", available_libraries, methods=["POST"]),
        Route("/api/ima/search", search_literature, methods=["POST"]),
        Route("/api/health", api_health, methods=["GET"]),
        *ifind_web.routes,
        *expert_web.routes(root),
        Route("/api/models/presets", api_presets, methods=["GET"]),
        Route("/api/models/bundled", api_get_bundled_models, methods=["GET"]),
        Route("/api/models/bundled", api_save_bundled_models, methods=["POST"]),
        Route("/api/models/bundled", api_delete_bundled_models, methods=["DELETE"]),
        Route("/api/models/test", api_test_model, methods=["POST"]),
        Route("/api/models/fetch-list", api_fetch_models, methods=["POST"]),
        Route("/api/cases", api_cases, methods=["GET"]),
        Route("/api/cases/{case_id}", api_case_detail, methods=["GET"]),
        Route("/api/cases/{case_id}/figures/{filename}", api_case_figure, methods=["GET"]),
        Route("/api/cases/{case_id}/events", api_add_event, methods=["POST"]),
        Route("/api/cases/{case_id}/review", api_review_case, methods=["POST"]),
        Route("/api/cases/{case_id}/package", api_package_case, methods=["GET"]),
        Route("/api/hub/catalog", api_hub_catalog, methods=["GET"]),
        Route("/api/hub/{run_id}/figure", api_hub_figure, methods=["GET"]),
        Route("/api/hub/{run_id}/figure/{fid}", api_agent_figure, methods=["GET"]),
        Route("/api/chat/stream", api_chat_stream, methods=["POST"]),
        Route("/api/chat", api_chat, methods=["POST"]),
        Mount("/static", app=StaticFiles(directory=str(_STATIC_DIR)), name="static"),
    ]
    app = Starlette(routes=routes)
    app.add_middleware(CORSMiddleware, allow_origin_regex=r"https?://(127\.0\.0\.1|localhost)(:\d+)?",
                       allow_methods=["*"], allow_headers=["*"])
    return app


def run_server(*, host: str = "127.0.0.1", port: int = 8765, project_root: Path | None = None) -> None:
    # OpenBB installs signal handlers on first import. Do this before starting worker threads.
    if OpenBBProvider.available():
        print("Initializing OpenBB on main thread ...", flush=True)
        try:
            from openbb import obb
            if not all(map(callable, (obb.equity.price.historical, obb.index.price.historical))):
                raise RuntimeError("missing daily price routes")
        except Exception as exc:
            print(f"OpenBB initialization failed ({type(exc).__name__}). Fallback providers remain available.", flush=True)
    app = create_app(project_root=project_root)
    # Reserve the socket through startup. Never stop another running service.
    listener = None
    if host=="127.0.0.1" and os.getenv("ECON_AUTO_BROWSER")=="1":
        import socket
        listener = socket.socket()
        try:
            listener.bind((host,port))
        except OSError as exc:
            import errno
            if exc.errno != errno.EADDRINUSE and getattr(exc,"winerror",None) != 10048:
                listener.close()
                raise
            print(f"Port {port} busy, selecting a free local port.")
            listener.bind((host,0))
        port = listener.getsockname()[1]
    print(f"Econometric Agent Web UI: http://{host}:{port}",flush=True)
    if os.getenv("ECON_AUTO_BROWSER") == "1" and host == "127.0.0.1":
        import threading
        import time
        import webbrowser
        import http.client

        def open_when_ready():
            for _ in range(120):
                connection = http.client.HTTPConnection(host, port, timeout=1)
                try:
                    connection.request("GET", "/api/health")
                    info = json.loads(connection.getresponse().read())
                    if info.get("version") == __version__:
                        webbrowser.open(f"http://{host}:{port}/")
                        return
                except (OSError, ValueError, http.client.HTTPException):
                    pass
                finally:
                    connection.close()
                time.sleep(0.5)

        threading.Thread(target=open_when_ready, daemon=True).start()
    if listener is None:
        uvicorn.run(app, host=host, port=port, log_level="info")
    else:
        with listener:
            uvicorn.Server(uvicorn.Config(app,host=host,port=port)).run(sockets=[listener])
