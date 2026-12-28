"""Tool-calling transport for the research agent.

One neutral message format is used inside the agent:
  {"role": "system"|"user", "content": str}
  {"role": "assistant", "content": str, "tool_calls": [{"id", "name", "arguments": dict}]}
  {"role": "tool", "tool_call_id": str, "name": str, "content": str}

`call_model` converts to the provider's native tool protocol (OpenAI-compatible,
which covers DeepSeek/Qwen/Kimi/GLM/SiliconFlow/OpenRouter/Ollama, and Anthropic).
Models or gateways without native tool support fall back to a JSON protocol:
the model replies with {"tool": name, "arguments": {...}} or {"final": "..."}.
"""
from __future__ import annotations

import json
import re
import uuid

import httpx

from .llm_client import ModelConfig, _anthropic_endpoint, _build_headers, _openai_endpoint


class ToolsUnsupported(Exception):
    pass


def _openai_messages(msgs: list[dict]) -> list[dict]:
    out = []
    for m in msgs:
        if m["role"] == "assistant" and m.get("tool_calls"):
            out.append({"role": "assistant", "content": m.get("content") or "",
                        "tool_calls": [{"id": c["id"], "type": "function",
                                        "function": {"name": c["name"],
                                                     "arguments": json.dumps(c["arguments"], ensure_ascii=False)}}
                                       for c in m["tool_calls"]]})
        elif m["role"] == "tool":
            out.append({"role": "tool", "tool_call_id": m["tool_call_id"], "content": m["content"]})
        else:
            out.append({"role": m["role"], "content": m.get("content") or ""})
    return out


def _anthropic_messages(msgs: list[dict]) -> tuple[str, list[dict]]:
    system = "\n\n".join(m["content"] for m in msgs if m["role"] == "system")
    out: list[dict] = []
    for m in msgs:
        if m["role"] == "system":
            continue
        if m["role"] == "assistant":
            blocks = [{"type": "text", "text": m["content"]}] if m.get("content") else []
            blocks += [{"type": "tool_use", "id": c["id"], "name": c["name"], "input": c["arguments"]}
                       for c in m.get("tool_calls") or []]
            out.append({"role": "assistant", "content": blocks or [{"type": "text", "text": "…"}]})
        elif m["role"] == "tool":
            block = {"type": "tool_result", "tool_use_id": m["tool_call_id"], "content": m["content"]}
            if out and out[-1]["role"] == "user" and isinstance(out[-1]["content"], list) \
                    and out[-1]["content"] and out[-1]["content"][0].get("type") == "tool_result":
                out[-1]["content"].append(block)
            else:
                out.append({"role": "user", "content": [block]})
        else:
            out.append({"role": "user", "content": m["content"]})
    return system, out


def _parse_args(raw) -> dict:
    if isinstance(raw, dict):
        return raw
    try:
        v = json.loads(raw or "{}")
        return v if isinstance(v, dict) else {}
    except (TypeError, ValueError):
        return {"__invalid_json__": str(raw)[:200]}


async def _post(url: str, headers: dict, payload: dict, timeout: float) -> dict:
    async with httpx.AsyncClient(timeout=timeout, follow_redirects=False) as client:
        resp = await client.post(url, headers=headers, json=payload)
    if resp.status_code >= 400:
        body = resp.text[:400]
        if resp.status_code in (400, 404, 422) and re.search(r"tool|function", body, re.I):
            raise ToolsUnsupported(body)
        raise RuntimeError(f"HTTP {resp.status_code}: {body}")
    return resp.json()


async def call_native(cfg: ModelConfig, msgs: list[dict], tools: list[dict], *,
                      max_tokens: int = 2400, timeout: float = 90.0) -> dict:
    """Return {"content": str, "tool_calls": [...], "usage": {...}} using native tools."""
    headers = _build_headers(cfg)
    if cfg.protocol == "openai":
        payload = {"model": cfg.model, "messages": _openai_messages(msgs), "temperature": cfg.temperature,
                   "max_tokens": max_tokens, "stream": False,
                   "tools": [{"type": "function", "function": t} for t in tools], "tool_choice": "auto"}
        data = await _post(_openai_endpoint(cfg.base_url, "/chat/completions"), headers, payload, timeout)
        ch = (data.get("choices") or [{}])[0]
        msg = ch.get("message") or {}
        calls = [{"id": c.get("id") or uuid.uuid4().hex[:12], "name": (c.get("function") or {}).get("name", ""),
                  "arguments": _parse_args((c.get("function") or {}).get("arguments"))}
                 for c in msg.get("tool_calls") or []]
        return {"content": str(msg.get("content") or ""), "tool_calls": calls, "usage": data.get("usage") or {},
                "finish_reason": ch.get("finish_reason")}
    if cfg.protocol == "anthropic":
        system, conv = _anthropic_messages(msgs)
        payload = {"model": cfg.model, "messages": conv, "max_tokens": max_tokens, "temperature": cfg.temperature,
                   "tools": [{"name": t["name"], "description": t["description"], "input_schema": t["parameters"]}
                             for t in tools]}
        if system:
            payload["system"] = system
        data = await _post(_anthropic_endpoint(cfg.base_url, "/v1/messages"), headers, payload, timeout)
        text = "".join(b.get("text", "") for b in data.get("content") or [] if b.get("type") == "text")
        calls = [{"id": b["id"], "name": b["name"], "arguments": b.get("input") or {}}
                 for b in data.get("content") or [] if b.get("type") == "tool_use"]
        stop = data.get("stop_reason")
        return {"content": text, "tool_calls": calls, "usage": data.get("usage") or {},
                "finish_reason": "length" if stop == "max_tokens" else stop}
    raise ToolsUnsupported(f"protocol {cfg.protocol} has no native tool adapter")


_JSON_PROTOCOL = """

【工具调用协议】你不能直接调用函数。每次回复只输出一个 JSON 对象，不要输出其他文字：
- 调用工具：{"tool": "工具名", "arguments": {...}}
- 结束并回答用户：{"final": "给用户的完整回答（Markdown）"}
可用工具（JSON Schema）：
"""


def _flatten_for_json(msgs: list[dict], tools: list[dict]) -> list[dict]:
    spec = json.dumps([{"name": t["name"], "description": t["description"], "parameters": t["parameters"]}
                       for t in tools], ensure_ascii=False)
    out = []
    for m in msgs:
        if m["role"] == "system":
            out.append({"role": "system", "content": m["content"] + _JSON_PROTOCOL + spec})
        elif m["role"] == "assistant":
            if m.get("tool_calls"):
                c = m["tool_calls"][0]
                out.append({"role": "assistant", "content": json.dumps({"tool": c["name"], "arguments": c["arguments"]},
                                                                      ensure_ascii=False)})
            else:
                out.append({"role": "assistant", "content": m.get("content") or ""})
        elif m["role"] == "tool":
            out.append({"role": "user", "content": f"工具 {m['name']} 返回：{m['content']}"})
        else:
            out.append(m)
    return out


def parse_json_reply(text: str) -> dict:
    t = text.strip().removeprefix("```json").removeprefix("```").removesuffix("```").strip()
    m = re.search(r"\{.*\}", t, re.S)
    if not m:
        return {"content": text, "tool_calls": []}
    try:
        obj = json.loads(m.group(0))
    except ValueError:
        return {"content": text, "tool_calls": []}
    if isinstance(obj, dict) and isinstance(obj.get("tool"), str):
        args = obj.get("arguments") if isinstance(obj.get("arguments"), dict) else {}
        return {"content": "", "tool_calls": [{"id": uuid.uuid4().hex[:12], "name": obj["tool"], "arguments": args}]}
    if isinstance(obj, dict) and isinstance(obj.get("final"), str):
        return {"content": obj["final"], "tool_calls": []}
    return {"content": text, "tool_calls": []}


async def call_json(cfg: ModelConfig, msgs: list[dict], tools: list[dict], *, max_tokens: int = 2400,
                    timeout: float = 90.0) -> dict:
    from . import llm_client
    text = await llm_client.chat_complete(cfg, _flatten_for_json(msgs, tools), max_tokens=max_tokens, timeout=timeout)
    out = parse_json_reply(text)
    out["usage"] = {}
    out.setdefault("finish_reason", None)
    return out


async def call_model(cfg: ModelConfig, msgs: list[dict], tools: list[dict], *, state: dict, **kw) -> dict:
    """Native tools first; remember per-run if the endpoint rejects them and switch to JSON."""
    if not state.get("json_mode"):
        try:
            return await call_native(cfg, msgs, tools, **kw)
        except ToolsUnsupported:
            state["json_mode"] = True
    return await call_json(cfg, msgs, tools, **kw)


def supports_agent(cfg: ModelConfig) -> bool:
    return cfg.protocol in ("openai", "anthropic", "gemini") and bool(cfg.model)
