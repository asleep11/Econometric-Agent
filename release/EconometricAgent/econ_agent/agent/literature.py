"""Local-only read-only search. No chat history, model calls or checkpoint storage."""

import asyncio
from starlette.responses import JSONResponse
from . import ima as _ima
from .ima import mapping, diagnostic, ima_libraries, ima_search, credentials

SOURCES = {
    "cn": "经济研究期刊-合集",
    "en": "英文顶刊完整论文",
    "bank": "八大顶级投行研报 VIP",
    "semi": "SemiAnalysis 研报库",
}


def normalized(s):
    return "".join(s.split()).casefold()


async def lookup(source, query):
    name = SOURCES[source]
    try:
        page = await ima_libraries.ainvoke({"query": name.split()[0]})
        matches = [
            row for row in page["items"] if normalized(row["name"]) == normalized(name)
        ]
        if len(matches) != 1:
            return {
                "source": name,
                "status": "库名重复，已停止"
                if matches
                else "接口未列出匹配的库，请检查名称和权限",
            }
        key = matches[0]["id"]
        if not key:
            raise ValueError()
        result = await ima_search.ainvoke(
            {"knowledge_base_id": str(key), "query": query}
        )
        hits = [
            {
                "_media": str(x.get("media_id") or "")[:512],
                "title": str(x.get("title") or "")[:220],
                "snippet": str(x.get("highlight_content") or "")[:450],
            }
            for x in result["items"][:6]
        ]
        return {
            "source": name,
            "status": "可检索" if hits else "可访问，本页无匹配",
            "hits": hits,
        }
    except FileNotFoundError:
        status = "请先安装 Node.js 18 或更高版本"
    except Exception as exc:
        status = diagnostic(exc)
    return {"source": name, "status": status}


def is_local(request):
    host = request.url.hostname
    return not (
        not request.client
        or request.client.host not in ("127.0.0.1", "::1")
        or host not in ("127.0.0.1", "localhost", "::1")
        or request.headers.get("origin") != str(request.base_url).rstrip("/")
        or request.headers.get("x-ima-read") != "1"
    )


def automatic_options(request, data):
    if data is None:
        return None
    if not is_local(request):
        return JSONResponse({"error": "仅允许本机授权"}, 403)
    if not isinstance(data, dict) or data.get("once") is not True:
        return JSONResponse({"error": "缺少单次授权"}, 400)
    deep = data.get("readPapers") is True
    study_only = data.get("designOnly") is True
    share = deep and data.get("modelConsent") is True
    panel_input = None
    if "panel" in data:
        from .execution import options

        try:
            panel_input = options(data["panel"])
        except ValueError as exc:
            return JSONResponse({"error": str(exc)}, 400)
        if study_only:
            return JSONResponse({"error": "仅设计模式不能执行面板"}, 400)
        if panel_input["method"] != "reviewed":
            return dict(panel=panel_input, deep=False, share=False, sources=[])
        if not share:
            return JSONResponse({"error": "审稿执行需要原文提取和本次模型授权"}, 400)
    pdfs = data.get("pdfs", [])
    if pdfs:
        if (
            not deep
            or not isinstance(pdfs, list)
            or len(pdfs) > 2
            or any(
                not isinstance(x, dict)
                or not isinstance(x.get("name"), str)
                or len(x["name"]) > 240
                or not isinstance(x.get("data"), str)
                or not 0 < len(x["data"]) <= 16777216
                for x in pdfs
            )
        ):
            return JSONResponse({"error": "限两篇 PDF，每篇最多 12 MiB"}, 400)
        return dict(
            panel=panel_input,
            pdfs=pdfs,
            study_only=study_only,
            deep=True,
            share=share,
            sources=[],
        )
    src = data.get("sources")
    if (
        not isinstance(src, list)
        or not 1 <= len(src) <= 4
        or not all(isinstance(s, str) and s in SOURCES for s in src)
    ):
        return JSONResponse({"error": "来源无效"}, 400)
    fields = [data.get(k) for k in ("client", "key")]
    local_journals_only = set(src).issubset({"cn", "en"})
    using_local = (
        local_journals_only
        and _ima.local_credentials_available()
        and all((v is None or (isinstance(v, str) and not v.strip())) for v in fields)
    )
    if not using_local and not all(
        isinstance(v, str)
        and v.strip()
        and len(v) <= 512
        and all(ord(c) >= 32 for c in v)
        for v in fields
    ):
        return JSONResponse({"error": "凭证无效"}, 400)
    return dict(
        panel=panel_input,
        study_only=study_only,
        deep=deep,
        share=share,
        client="" if using_local else fields[0].strip(),
        key="" if using_local else fields[1].strip(),
        local_credentials=using_local,
        sources=list(dict.fromkeys(src)),
    )


async def search(request):
    if not is_local(request):
        return JSONResponse({"error": "请从本机网页发起检索"}, 403)
    data = await request.json()
    if not isinstance(data, dict):
        return JSONResponse({"error": "参数错误"}, 400)
    sources = data.get("sources")
    selected = data.get("library","")
    if not isinstance(selected,str) or len(selected)>512:
        return JSONResponse({"error":"库 ID 无效"},400)
    if selected:
        sources=["cn"]
    if (
        not isinstance(sources, list)
        or not 1 <= len(sources) <= 4
        or not all(isinstance(s, str) and s in SOURCES for s in sources)
    ):
        return JSONResponse({"error": "请选择共享库"}, 400)
    fields = [data.get(k, "") for k in ("client", "key", "query", "english")]
    if not all(
        isinstance(s, str) and len(s) <= 512 and not any(ord(c) < 32 for c in s)
        for s in fields
    ):
        return JSONResponse({"error": "输入格式错误"}, 400)
    client, key, query, english = map(str.strip, fields)
    local_journals_only = (not selected) and set(sources).issubset({"cn", "en"})
    using_local = local_journals_only and (not client and not key) and _ima.local_credentials_available()
    if (not using_local and (not client or not key)) or not query or len(query) > 100 or len(english) > 100:
        return JSONResponse({"error": "请填写两项凭证和检索词，关键词限 100 字"}, 400)
    token = credentials.set(None if using_local else (client, key))
    try:
        if selected:
            try:
                result=await ima_search.ainvoke({"knowledge_base_id":selected,"query":query})
                hits=[{"title":str(x.get("title") or "未标注标题")[:220],"snippet":str(x.get("highlight_content") or "")[:450]} for x in result["items"][:6]]
                return JSONResponse({"results":[{"source":"所选库","status":"可检索" if hits else "请求成功，本页无匹配","hits":hits}]},headers={"Cache-Control":"no-store"})
            except Exception as exc:
                return JSONResponse({"error":diagnostic(exc)},502)
        results = await asyncio.gather(
            *(
                lookup(s, english if s in ("en", "semi") and english else query)
                for s in dict.fromkeys(sources)
            )
        )
        for row in results:
            for hit in row.get("hits", []):
                hit.pop("_media", None)
        return JSONResponse({"results": results}, headers={"Cache-Control": "no-store"})
    finally:
        credentials.reset(token)

async def available_libraries(request):
    """Validate a local, user-initiated IMA connection without sending a research question."""
    if not is_local(request):
        return JSONResponse({"error":"仅允许本机授权"},403)
    try:
        body=await request.json()
        if not isinstance(body,dict) or body.get("once") is not True:
            raise ValueError()
        pair=tuple(body[k].strip() for k in ("client","key"))
        if not all(0<len(x)<=512 and x.isprintable() for x in pair):
            raise ValueError()
    except Exception:
        return JSONResponse({"error":"请填写有效的 Client ID 和 API Key"},400)
    spec=(body.get("idPath",""),body.get("namePath",""))
    if not all(isinstance(x,str) and len(x)<=400 for x in spec):
        return JSONResponse({"error":"字段无效"},400)
    mtoken=mapping.set(spec)
    token=credentials.set(pair)
    try:
        query, cursor = body.get("query",""), body.get("cursor","")
        if not isinstance(query,str) or len(query)>100 or not isinstance(cursor,str) or len(cursor)>4096:
            return JSONResponse({"error":"库名或分页参数无效"},400)
        page=await asyncio.wait_for(ima_libraries.ainvoke({"query":query.strip(),"cursor":cursor}),48)
        items=[{"id":str(x["id"]),"name":str(x["name"])} for x in page["items"] if x.get("id") and x.get("name")]
        nxt=page.get("cursor","")
        return JSONResponse({"paths":page.get("paths",[]),"items":items,"more":bool(nxt),"cursor":nxt,"raw":page.get("raw",len(items)),"arrays":page.get("arrays",0)},headers={"Cache-Control":"no-store"})
    except Exception as exc:
        return JSONResponse({"error":diagnostic(exc)},502)
    finally:
        credentials.reset(token)
        mapping.reset(mtoken)
