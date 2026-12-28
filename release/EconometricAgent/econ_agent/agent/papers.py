"""Process only explicitly requested PDFs. No persistent document or signed URL cache."""

import asyncio
import base64
import json
import os
import re
import subprocess
import sys
from pathlib import Path
from urllib.parse import urlsplit

import httpx
from . import ima
from .research_design import METHODS, CUES

LIMIT = 12 * 1024 * 1024
DOMAINS = ("ima.qq.com", "ima.tencent.com", "myqcloud.com", "qcloud.com", "qpic.cn")
METHOD = re.compile(
    r"识别策略|识别假设|研究设计|实证模型|回归模型|稳健性|对照组|identification|empirical strateg|methodology|control group|robustness|regression",
    re.I,
)


def read_pdf(data):
    if len(data) > LIMIT or not data.startswith(b"%PDF-"):
        raise ValueError()
    env = {
        k: v
        for k, v in os.environ.items()
        if k.upper() in {"SYSTEMROOT", "TEMP", "TMP", "PATH", "LANG"}
    }
    r = subprocess.run(
        [sys.executable, "-I", str(Path(__file__).with_name("pdf_worker.py"))],
        input=data,
        stdout=subprocess.PIPE,
        stderr=subprocess.DEVNULL,
        timeout=16,
        check=True,
        env=env,
    )
    return json.loads(r.stdout)


class PaperError(ValueError):
    """Only use static, credential-free messages here."""


def pdf_proxy():
    # Reuse only the local HTTP proxy explicitly enabled for the Node client.
    proxy = os.getenv("HTTPS_PROXY", os.getenv("https_proxy", "")).strip()
    if os.getenv("NODE_USE_ENV_PROXY") == "1" and re.fullmatch(
        r"http://(?:127[.]0[.]0[.]1|localhost):[0-9]{1,5}/?", proxy, re.I
    ):
        return proxy
    return None


async def fetch_pdf(info):
    obj = info.get("url_info") or {}
    url = obj.get("url", "")
    if not url:
        raise PaperError("ima 未提供原文链接，可能是笔记或该条目不开放下载")
    parsed = urlsplit(url)
    host = parsed.hostname or ""
    if (
        parsed.scheme != "https"
        or parsed.port not in (None, 443)
        or parsed.username is not None
        or not re.fullmatch(r"[a-z0-9.-]+", host)
        or not any(host == d or host.endswith("." + d) for d in DOMAINS)
    ):
        raise PaperError("原文链接不在允许的 HTTPS 下载范围内")
    headers = {
        k: v
        for k, v in (obj.get("headers") or {}).items()
        if k.lower()
        in {"authorization", "x-cos-security-token", "referer", "user-agent"}
    }
    buf = bytearray()
    async with httpx.AsyncClient(
        timeout=12, follow_redirects=False, trust_env=False, proxy=pdf_proxy()
    ) as client:
        async with client.stream("GET", url, headers=headers) as r:
            if r.status_code != 200:
                raise PaperError(f"下载返回 HTTP {r.status_code}，未取得 PDF")
            async for chunk in r.aiter_bytes(65536):
                if len(buf) + len(chunk) > LIMIT:
                    raise PaperError("PDF 超过 12 MiB")
                buf.extend(chunk)
    return bytes(buf)


def excerpts(pages, tasks, topic=None):
    patterns = [re.compile(METHODS[t][3], re.I) for t in tasks if t in METHODS]
    ranked = []
    for page, text in pages:
        if re.match(r"^(references|bibliography|参考文献)\b", text, re.I):
            continue
        candidates = []
        for offset in range(0, len(text), 620):
            part = text[offset : offset + 820]
            score = 4 * sum(bool(p.search(part)) for p in patterns) + min(
                len(METHOD.findall(part)), 3
            )
            if topic:
                score += min(5,sum(t.casefold() in part.casefold() for t in topic))
                if re.search(r"摘要|主要发现|研究发现|实证结果|结论|机制分析|abstract|we find|main results|conclusion",part,re.I):
                    score += 3
            tags = [n for n, p in CUES if re.search(p, part, re.I)]
            if score or tags:
                candidates.append(
                    (score + len(tags), {"page": page, "text": part, "tags": tags})
                )
        if candidates:
            ranked.append(max(candidates, key=lambda x: x[0]))
    return [x[1] for x in sorted(ranked, key=lambda x: -x[0])[:3]]


async def load(rows, options, tasks):
    targets = []
    if options.get("pdfs"):
        targets = [
            (f"P{i}", item["name"], item["data"], None)
            for i, item in enumerate(options["pdfs"], 1)
        ]
    else:
        seen = set()
        for offset in range(max((len(r["items"]) for r in rows), default=0)):
            for i, row in enumerate(rows, 1):
                if row["task"] == "background" or len(row["items"]) <= offset:
                    continue
                hit = row["items"][offset]
                key = hit.get("_media")
                if key and key not in seen:
                    targets.append((f"{i}.{offset + 1}", hit["title"], None, key))
                    seen.add(key)

    async def single(ref, title, encoded, media):
        doc = {"ref": ref, "title": title, "passages": []}
        step = "读取文件"
        try:
            if encoded:
                data = base64.b64decode(encoded, validate=True)
            else:
                step = "获取原文链接"
                info = await asyncio.to_thread(
                    ima._query, "get_media_info", {"media_id": media}
                )
                step = "下载 PDF"
                data = await asyncio.wait_for(fetch_pdf(info), timeout=20)
            step = "解析 PDF"
            if not data.startswith(b"%PDF-"):
                raise PaperError("文件没有 PDF 标头，可能是网页或其他格式")
            pages = await asyncio.to_thread(read_pdf, data)
            if not pages:
                raise PaperError("PDF 没有提取到文字，扫描件需先做 OCR")
            step = "筛选段落"
            doc["passages"] = excerpts(pages, tasks, options.get("topic"))
            doc["status"] = (
                f"已提取 {len(pages)} 页文本"
                if doc["passages"]
                else "已提取文本，但没有段落匹配主题或研究方法"
            )
        except PaperError as exc:
            doc["status"] = str(exc)
        except ima.ImaError as exc:
            doc["status"] = step + "失败，" + ima.diagnostic(exc)
        except (TimeoutError, httpx.TimeoutException, subprocess.TimeoutExpired):
            doc["status"] = step + "超时"
        except httpx.RequestError:
            doc["status"] = "下载连接失败，请检查网络及代理"
        except subprocess.CalledProcessError:
            doc["status"] = "PDF 解析失败，请检查加密、页数（最多 150 页）和 pypdf 安装"
        except Exception:
            doc["status"] = step + "失败"
        return doc

    token = ima.credentials.set((options.get("client", ""), options.get("key", "")))
    try:
        return await asyncio.gather(*(single(*t) for t in targets[:2]))
    finally:
        ima.credentials.reset(token)
