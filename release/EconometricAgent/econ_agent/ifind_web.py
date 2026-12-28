"""Web endpoints for a user's own iFinD account. Local, same-origin only."""
from __future__ import annotations

import asyncio
import secrets
from collections import OrderedDict

from starlette.requests import Request
from starlette.responses import JSONResponse
from starlette.routing import Route

from .datahub import ifind

COOKIE = "ea_ifind"
_SESSIONS: OrderedDict[str, ifind.Session] = OrderedDict()


def _same_origin(request: Request) -> bool:
    origin = request.headers.get("origin")
    return origin is None or origin == str(request.base_url).rstrip("/")


def _local(request: Request) -> bool:
    return bool(request.client and request.client.host in ("127.0.0.1", "::1")
                and request.url.hostname in ("127.0.0.1", "localhost", "::1") and _same_origin(request))


def session_for(request: Request) -> ifind.Session | None:
    return _SESSIONS.get(request.cookies.get(COOKIE, "")) if _local(request) else None


async def status(request: Request):
    return JSONResponse({"connected": session_for(request) is not None})


async def connect(request: Request):
    if not _local(request) or request.headers.get("origin") is None:
        return JSONResponse({"error": "仅支持本机页面"}, 403)
    try:
        token = (await request.json()).get("refresh_token")
    except Exception:  # noqa: BLE001
        token = None
    if not isinstance(token, str) or not 0 < len(token.strip()) <= 2000:
        return JSONResponse({"error": "请填写 refresh_token"}, 400)
    session = ifind.Session(token)
    try:
        await asyncio.to_thread(session.connect)
    except ifind.IFindError as exc:
        return JSONResponse({"error": str(exc)}, 400)
    _SESSIONS.pop(request.cookies.get(COOKIE, ""), None)
    sid = secrets.token_urlsafe(32)
    _SESSIONS[sid] = session
    while len(_SESSIONS) > 100:
        _SESSIONS.popitem(last=False)
    response = JSONResponse({"connected": True})
    response.set_cookie(COOKIE, sid, httponly=True, samesite="strict", path="/")
    return response


async def disconnect(request: Request):
    if not _local(request):
        return JSONResponse({"error": "仅支持本机页面"}, 403)
    _SESSIONS.pop(request.cookies.get(COOKIE, ""), None)
    response = JSONResponse({"connected": False})
    response.delete_cookie(COOKIE, path="/")
    return response


routes = [
    Route("/api/ifind/status", status, methods=["GET"]),
    Route("/api/ifind/connect", connect, methods=["POST"]),
    Route("/api/ifind/disconnect", disconnect, methods=["POST"]),
]
