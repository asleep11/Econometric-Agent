"""Local-only endpoints for expert mode."""
from __future__ import annotations

import asyncio
import base64
import json

from starlette.responses import JSONResponse
from starlette.routing import Route

from ..agent.llm_client import ModelConfig, chat_complete
from ..ifind_web import _local
from . import core, review

LIMIT = 20 * 1024 * 1024


def routes(root):
    async def body_of(request):
        if not _local(request) or request.headers.get("origin") is None:
            raise PermissionError
        raw = await request.body()
        if len(raw) > LIMIT * 2:
            raise core.GateError("文件超过 20 MiB")
        data = json.loads(raw)
        if not isinstance(data, dict):
            raise core.GateError("请求无效")
        return data

    def guarded(handler):
        async def wrapped(request):
            try:
                return JSONResponse(await handler(await body_of(request)))
            except PermissionError:
                return JSONResponse({"error": "仅支持本机页面"}, 403)
            except core.GateError as exc:
                return JSONResponse({"error": str(exc)}, 400)
            except (ValueError, KeyError, TypeError):
                return JSONResponse({"error": "请求或数据格式不对"}, 400)
        return wrapped

    async def prepare(body):
        raw = base64.b64decode(body["data"], validate=True)
        if len(raw) > LIMIT:
            raise core.GateError("文件超过 20 MiB")
        frame = await asyncio.to_thread(core.read_table, raw, str(body.get("filename") or ""))
        return await asyncio.to_thread(core.prepare, root, frame, body["design"])

    async def run(body):
        res = await asyncio.to_thread(core.execute, root, body["project_id"], body["design_hash"])
        report = (core.folder(root, body["project_id"]) / "report.md").read_text(encoding="utf-8")
        return {**res, "report": report}

    async def model_review(body):
        cfg = ModelConfig.from_dict(body.get("model_config"))
        if cfg.protocol == "builtin" or not cfg.model:
            raise core.GateError("请先在主页面配置一个模型")

        async def ask(system, user):
            return await chat_complete(cfg, [{"role": "system", "content": system}, {"role": "user", "content": user}])

        return await review.external(root, body["project_id"], ask)

    return [Route("/api/expert/prepare", guarded(prepare), methods=["POST"]),
            Route("/api/expert/run", guarded(run), methods=["POST"]),
            Route("/api/expert/review", guarded(model_review), methods=["POST"])]
