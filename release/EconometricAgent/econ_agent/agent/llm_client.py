"""Multi-protocol LLM API client supporting OpenAI-compatible, Anthropic, and Gemini endpoints."""
from __future__ import annotations

import json
import time
from collections.abc import AsyncIterator
from dataclasses import dataclass, field
from typing import Any

import httpx

PROVIDER_PRESETS: list[dict[str, Any]] = [
    {
        "id": "openai",
        "name": "OpenAI",
        "protocol": "openai",
        "base_url": "https://api.openai.com/v1",
        "models": ["gpt-4.1-mini", "gpt-4o", "gpt-4o-mini", "o4-mini"],
        "requires_key": True,
        "hint": "官方 OpenAI 接口（也适用于兼容中转站）",
    },
    {
        "id": "deepseek",
        "name": "DeepSeek",
        "protocol": "openai",
        "base_url": "https://api.deepseek.com/v1",
        "models": ["deepseek-chat", "deepseek-reasoner"],
        "requires_key": True,
        "hint": "DeepSeek 官方 API（OpenAI 兼容）",
    },
    {
        "id": "qwen",
        "name": "通义千问 (DashScope)",
        "protocol": "openai",
        "base_url": "https://dashscope.aliyuncs.com/compatible-mode/v1",
        "models": ["qwen-plus", "qwen-max", "qwen-turbo"],
        "requires_key": True,
        "hint": "阿里云百炼 OpenAI 兼容模式",
    },
    {
        "id": "kimi",
        "name": "Kimi (Moonshot)",
        "protocol": "openai",
        "base_url": "https://api.moonshot.cn/v1",
        "models": ["moonshot-v1-32k", "moonshot-v1-8k"],
        "requires_key": True,
        "hint": "月之暗面开放平台",
    },
    {
        "id": "zhipu",
        "name": "智谱 GLM",
        "protocol": "openai",
        "base_url": "https://open.bigmodel.cn/api/paas/v4",
        "models": ["glm-4-plus", "glm-4-flash"],
        "requires_key": True,
        "hint": "智谱开放平台 API",
    },
    {
        "id": "siliconflow",
        "name": "SiliconFlow (硅基流动)",
        "protocol": "openai",
        "base_url": "https://api.siliconflow.cn/v1",
        "models": ["deepseek-ai/DeepSeek-V3", "Qwen/Qwen2.5-72B-Instruct"],
        "requires_key": True,
        "hint": "多开源模型聚合 API",
    },
    {
        "id": "openrouter",
        "name": "OpenRouter",
        "protocol": "openai",
        "base_url": "https://openrouter.ai/api/v1",
        "models": ["anthropic/claude-3.7-sonnet", "openai/gpt-4o", "google/gemini-2.5-flash"],
        "requires_key": True,
        "hint": "统一聚合国际主流大模型",
    },
    {
        "id": "anthropic",
        "name": "Anthropic Claude",
        "protocol": "anthropic",
        "base_url": "https://api.anthropic.com",
        "models": ["claude-sonnet-4-5", "claude-3-7-sonnet-latest", "claude-3-5-haiku-latest"],
        "requires_key": True,
        "hint": "原生 Anthropic /v1/messages 接口",
    },
    {
        "id": "gemini",
        "name": "Google Gemini",
        "protocol": "gemini",
        "base_url": "https://generativelanguage.googleapis.com",
        "models": ["gemini-2.5-flash", "gemini-2.5-pro"],
        "requires_key": True,
        "hint": "原生 Gemini generateContent 接口",
    },
    {
        "id": "ollama",
        "name": "Ollama 本地模型",
        "protocol": "openai",
        "base_url": "http://127.0.0.1:11434/v1",
        "models": ["qwen2.5:14b", "llama3.1:8b", "deepseek-r1:14b"],
        "requires_key": False,
        "hint": "本机 Ollama（无需 API Key）",
    },
    {
        "id": "custom",
        "name": "自定义 API 接口",
        "protocol": "openai",
        "base_url": "",
        "models": [],
        "requires_key": False,
        "hint": "任意兼容 OpenAI / Anthropic / Gemini 的私有端点或 vLLM",
    },
]


@dataclass
class ModelConfig:
    id: str = "builtin"
    name: str = "内置确定性计量引擎"
    protocol: str = "builtin"  # builtin | openai | anthropic | gemini
    base_url: str = ""
    api_key: str = ""
    model: str = ""
    temperature: float = 0.2
    extra_headers: dict[str, str] = field(default_factory=dict)

    @classmethod
    def from_dict(cls, data: dict | None) -> "ModelConfig":
        if not data:
            return cls()
        headers = data.get("extra_headers") or {}
        if isinstance(headers, str):
            try:
                headers = json.loads(headers) if headers.strip() else {}
            except json.JSONDecodeError:
                headers = {}
        try:
            temp = float(data.get("temperature", 0.2))
        except (TypeError, ValueError):
            temp = 0.2
        return cls(
            id=str(data.get("id") or "custom"),
            name=str(data.get("name") or data.get("model") or "自定义模型"),
            protocol=str(data.get("protocol") or "builtin").strip().lower(),
            base_url=str(data.get("base_url") or "").strip(),
            api_key=str(data.get("api_key") or "").strip(),
            model=str(data.get("model") or "").strip(),
            temperature=max(0.0, min(2.0, temp)),
            extra_headers={str(k): str(v) for k, v in headers.items() if str(k).strip()},
        )


def _openai_endpoint(base_url: str, suffix: str) -> str:
    b = base_url.rstrip("/")
    for full_tail in ("/chat/completions", "/models"):
        if b.endswith(full_tail):
            b = b[: -len(full_tail)]
    if not b:
        raise ValueError("base_url is required for OpenAI-compatible provider")
    if suffix == "/models" and b.endswith("/v1"):
        return f"{b}/models"
    if suffix == "/chat/completions":
        return f"{b}/chat/completions"
    return f"{b}{suffix}"


def _anthropic_endpoint(base_url: str, suffix: str) -> str:
    b = (base_url or "https://api.anthropic.com").rstrip("/")
    if b.endswith("/v1/messages"):
        b = b[: -len("/v1/messages")]
    elif b.endswith("/v1"):
        b = b[:-3]
    return f"{b}{suffix}"


def _gemini_endpoint(base_url: str, model: str, action: str, api_key: str, *, sse: bool = False) -> str:
    b = (base_url or "https://generativelanguage.googleapis.com").rstrip("/")
    if "/v1beta" in b:
        root = b.split("/v1beta")[0]
    else:
        root = b
    if action == "models":
        return f"{root}/v1beta/models?key={api_key}"
    alt = "&alt=sse" if sse else ""
    m = model.removeprefix("models/")
    return f"{root}/v1beta/models/{m}:{action}?key={api_key}{alt}"


def _split_system_messages(messages: list[dict]) -> tuple[str, list[dict]]:
    sys_parts = []
    conv = []
    for m in messages:
        role = str(m.get("role") or "user")
        content = str(m.get("content") or "")
        if role == "system":
            sys_parts.append(content)
        else:
            conv.append({"role": role, "content": content})
    return "\n\n".join(sys_parts), conv


def _build_headers(cfg: ModelConfig) -> dict[str, str]:
    headers = {"Content-Type": "application/json", **cfg.extra_headers}
    if cfg.protocol == "openai":
        if cfg.api_key:
            headers.setdefault("Authorization", f"Bearer {cfg.api_key}")
    elif cfg.protocol == "anthropic":
        if cfg.api_key:
            headers.setdefault("x-api-key", cfg.api_key)
        headers.setdefault("anthropic-version", "2023-06-01")
    return headers


def _build_payload(cfg: ModelConfig, messages: list[dict], *, stream: bool, max_tokens: int = 2048) -> dict:
    if cfg.protocol == "openai":
        return {
            "model": cfg.model,
            "messages": messages,
            "temperature": cfg.temperature,
            "stream": stream,
            "max_tokens": max_tokens,
        }
    if cfg.protocol == "anthropic":
        sys_txt, conv = _split_system_messages(messages)
        body: dict[str, Any] = {
            "model": cfg.model,
            "messages": conv,
            "max_tokens": max_tokens,
            "temperature": cfg.temperature,
            "stream": stream,
        }
        if sys_txt:
            body["system"] = sys_txt
        return body
    if cfg.protocol == "gemini":
        sys_txt, conv = _split_system_messages(messages)
        contents = [
            {"role": "model" if m["role"] == "assistant" else "user", "parts": [{"text": m["content"]}]}
            for m in conv
        ]
        body = {
            "contents": contents,
            "generationConfig": {"temperature": cfg.temperature, "maxOutputTokens": max_tokens},
        }
        if sys_txt:
            body["systemInstruction"] = {"parts": [{"text": sys_txt}]}
        return body
    raise ValueError(f"unsupported protocol: {cfg.protocol}")


def _extract_non_stream_text(protocol: str, data: dict) -> str:
    if protocol == "openai":
        choices = data.get("choices") or []
        if not choices:
            return ""
        msg = choices[0].get("message") or {}
        return str(msg.get("content") or "")
    if protocol == "anthropic":
        parts = data.get("content") or []
        return "".join(str(p.get("text") or "") for p in parts if p.get("type") == "text")
    if protocol == "gemini":
        cands = data.get("candidates") or []
        if not cands:
            return ""
        parts = ((cands[0].get("content") or {}).get("parts")) or []
        return "".join(str(p.get("text") or "") for p in parts)
    return ""


async def list_remote_models(cfg: ModelConfig) -> list[str]:
    """Fetch available model IDs from the configured endpoint via backend proxy."""
    if cfg.protocol == "builtin":
        return ["builtin-deterministic-v1"]
    headers = _build_headers(cfg)
    if cfg.protocol == "openai":
        url = _openai_endpoint(cfg.base_url, "/models")
    elif cfg.protocol == "anthropic":
        url = _anthropic_endpoint(cfg.base_url, "/v1/models")
    elif cfg.protocol == "gemini":
        url = _gemini_endpoint(cfg.base_url, "", "models", cfg.api_key)
    else:
        raise ValueError(f"unsupported protocol: {cfg.protocol}")

    async with httpx.AsyncClient(timeout=15.0, follow_redirects=True) as client:
        resp = await client.get(url, headers=headers)
        resp.raise_for_status()
        data = resp.json()

    out: list[str] = []
    if cfg.protocol in ("openai", "anthropic"):
        for item in data.get("data") or []:
            mid = item.get("id")
            if mid:
                out.append(str(mid))
    elif cfg.protocol == "gemini":
        for item in data.get("models") or []:
            name = str(item.get("name") or "").removeprefix("models/")
            if name:
                out.append(name)
    return sorted(set(out))


async def chat_complete(cfg: ModelConfig, messages: list[dict], *,
                        max_tokens: int = 2048, timeout: float = 60.0) -> str:
    if cfg.protocol == "builtin":
        return "（内置确定性计量引擎模式，无外部 LLM 调用。）"
    if not cfg.model:
        raise ValueError("model name is required")
    headers = _build_headers(cfg)
    payload = _build_payload(cfg, messages, stream=False, max_tokens=max_tokens)
    if cfg.protocol == "openai":
        url = _openai_endpoint(cfg.base_url, "/chat/completions")
    elif cfg.protocol == "anthropic":
        url = _anthropic_endpoint(cfg.base_url, "/v1/messages")
    elif cfg.protocol == "gemini":
        url = _gemini_endpoint(cfg.base_url, cfg.model, "generateContent", cfg.api_key, sse=False)
    else:
        raise ValueError(f"unsupported protocol: {cfg.protocol}")

    async with httpx.AsyncClient(timeout=timeout, follow_redirects=False) as client:
        resp = await client.post(url, headers=headers, json=payload)
        if resp.status_code >= 400:
            raise RuntimeError(f"HTTP {resp.status_code}: {resp.text[:320]}")
        data = resp.json()
    text = _extract_non_stream_text(cfg.protocol, data)
    if not text.strip():
        raise RuntimeError("EmptyResponseError: 接口返回空文本内容")
    return text


async def chat_stream(cfg: ModelConfig, messages: list[dict], *,
                      max_tokens: int = 2048, timeout: float = 90.0) -> AsyncIterator[str]:
    if cfg.protocol == "builtin":
        yield "（内置确定性计量引擎模式）"
        return
    if not cfg.model:
        raise ValueError("model name is required")
    headers = _build_headers(cfg)
    payload = _build_payload(cfg, messages, stream=True, max_tokens=max_tokens)
    if cfg.protocol == "openai":
        url = _openai_endpoint(cfg.base_url, "/chat/completions")
    elif cfg.protocol == "anthropic":
        url = _anthropic_endpoint(cfg.base_url, "/v1/messages")
    elif cfg.protocol == "gemini":
        url = _gemini_endpoint(cfg.base_url, cfg.model, "streamGenerateContent", cfg.api_key, sse=True)
    else:
        raise ValueError(f"unsupported protocol: {cfg.protocol}")

    async with httpx.AsyncClient(timeout=timeout, follow_redirects=True) as client:
        async with client.stream("POST", url, headers=headers, json=payload) as resp:
            if resp.status_code >= 400:
                body = (await resp.aread()).decode("utf-8", errors="replace")
                raise RuntimeError(f"HTTP {resp.status_code}: {body[:320]}")
            async for line in resp.aiter_lines():
                if not line or not line.startswith("data:"):
                    continue
                raw = line[5:].strip()
                if not raw or raw == "[DONE]":
                    continue
                try:
                    evt = json.loads(raw)
                except json.JSONDecodeError:
                    continue
                if cfg.protocol == "openai":
                    choices = evt.get("choices") or []
                    if choices:
                        delta = choices[0].get("delta") or {}
                        txt = delta.get("content")
                        if txt:
                            yield str(txt)
                elif cfg.protocol == "anthropic":
                    if evt.get("type") == "content_block_delta":
                        delta = evt.get("delta") or {}
                        if delta.get("type") == "text_delta" and delta.get("text"):
                            yield str(delta["text"])
                elif cfg.protocol == "gemini":
                    cands = evt.get("candidates") or []
                    if cands:
                        parts = ((cands[0].get("content") or {}).get("parts")) or []
                        for p in parts:
                            if p.get("text"):
                                yield str(p["text"])


async def test_connection(cfg: ModelConfig) -> dict:
    if cfg.protocol == "builtin":
        return {"ok": True, "latency_ms": 0, "reply_preview": "内置确定性计量引擎已就绪（无需 API Key）", "error": ""}
    t0 = time.perf_counter()
    try:
        reply = await chat_complete(
            cfg,
            [{"role": "user", "content": "请只回复：OK"}],
            max_tokens=32,
            timeout=20.0,
        )
        ms = int((time.perf_counter() - t0) * 1000)
        return {"ok": True, "latency_ms": ms, "reply_preview": reply.strip()[:120], "error": ""}
    except Exception as exc:  # noqa: BLE001
        ms = int((time.perf_counter() - t0) * 1000)
        return {"ok": False, "latency_ms": ms, "reply_preview": "", "error": f"{type(exc).__name__}: {str(exc)[:300]}"}
