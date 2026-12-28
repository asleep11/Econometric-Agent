"""Explicit read-only IMA tools. No implicit lookup on an ordinary chat request."""

import getpass
from contextvars import ContextVar
import json
import re
import os
from pathlib import Path
import shutil
import subprocess
from langchain.tools import tool

credentials = ContextVar("ima_credentials", default=None)
SCRIPT = Path(__file__).resolve().parents[2] / ".claude/skills/ima-skill/ima_api.cjs"
LOCAL_JOURNAL_LIBS = {
    "cn": (os.environ.get("IMA_KB_CN", "").strip(), "经济研究期刊-合集"),
    "en": (os.environ.get("IMA_KB_EN", "").strip(), "英文顶刊完整论文"),
}
_YEAR_RE = re.compile(r"(?:^|[_\-\s(（])((?:19|20)\d{2})(?:$|[_\-\s)）])")


def _safe_is_file(path: Path) -> bool:
    try:
        return path.is_file()
    except OSError:
        return False


def local_credentials_available() -> bool:
    """Return True when IMA credentials are configured locally via env or ~/.config/ima/."""
    has_id = bool(
        os.getenv("IMA_CLIENT_ID")
        or os.getenv("IMA_OPENAPI_CLIENTID")
        or _safe_is_file(Path.home() / ".config/ima/client_id")
    )
    has_key = bool(
        os.getenv("IMA_API_KEY")
        or os.getenv("IMA_OPENAPI_APIKEY")
        or _safe_is_file(Path.home() / ".config/ima/api_key")
    )
    return has_id and has_key


def search_local_journals(
    query: str,
    english: str = "",
    sources: tuple[str, ...] = ("cn", "en"),
    max_year: int | None = None,
    limit: int = 8,
) -> dict:
    """Read-only localized search strictly scoped to Chinese & English journal libraries (cn/en)."""
    allowed = [s for s in dict.fromkeys(sources) if s in LOCAL_JOURNAL_LIBS]
    if not allowed:
        raise ValueError("仅支持检索中英文刊物（cn / en），不触碰其他知识库")
    if not local_credentials_available() and not credentials.get():
        raise RuntimeError("未找到本机 IMA 凭证（~/.config/ima/client_id 与 api_key）")
    q_cn = str(query or "").strip()
    q_en = str(english or "").strip() or q_cn
    if not q_cn and not q_en:
        raise ValueError("请输入检索关键词")
    groups = []
    for src in allowed:
        kb_id, kb_name = LOCAL_JOURNAL_LIBS[src]
        if not kb_id:
            raise ValueError(f"请在本机设置 IMA_KB_{src.upper()}，并重新启动服务。")
        term = q_en if src == "en" else q_cn
        if not term:
            continue
        page = ima_search.invoke({"knowledge_base_id": kb_id, "query": term})
        raw_items = page.get("items") or []
        hits = []
        note = ""
        for item in raw_items:
            title = str(item.get("title") or "")[:220]
            m = _YEAR_RE.search(title)
            year = int(m.group(1)) if m else None
            if max_year is not None and src == "en" and year is not None and year > max_year:
                continue
            hits.append(
                {
                    "title": title,
                    "year": year,
                    "media_id": str(item.get("media_id") or "")[:128],
                    "snippet": str(item.get("highlight_content") or "")[:450],
                }
            )
            if len(hits) >= max(1, min(int(limit), 15)):
                break
        if max_year is not None and src == "cn":
            note = "中文期刊库标题普遍不含年份，未按年份过滤"
        groups.append(
            {
                "source": src,
                "library": kb_name,
                "query": term,
                "total_returned": len(raw_items),
                "hits": hits,
                "note": note,
            }
        )
    return {"groups": groups, "scope": "cn/en journals only (localized)"}


class ImaError(RuntimeError):
    def __init__(self, message, code):
        super().__init__(message)
        self.code = code if type(code) is int else None


def diagnostic(exc):
    if str(exc) in ("ima 搜索记录字段未识别","ima 搜索返回了未识别的列表","ima 响应格式异常"):
        return str(exc)
    if isinstance(exc, FileNotFoundError):
        return "未找到 Node.js，请检查本机安装"
    if isinstance(exc, TimeoutError) or "请求超时" in str(exc):
        return "ima 请求超时"
    if isinstance(exc, ImaError) and exc.code is not None:
        return f"ima 调用失败，错误码 {exc.code}"
    return "ima 调用异常，请检查网络及脚本"


mapping = ContextVar("ima_mapping", default=("", ""))


def flatten(record, prefix="", depth=0):
    if depth > 7:
        return
    if isinstance(record, str) and record.strip().startswith(("{","[")):
        try:
            record = json.loads(record)
        except (ValueError, RecursionError):
            return
    if isinstance(record, list) and len(record)==1:
        yield from flatten(record[0],prefix,depth+1)
    if not isinstance(record,dict):
        return
    for k,v in record.items():
        if not re.fullmatch(r"[A-Za-z_][A-Za-z0-9_]{0,47}",k) or re.search(
            r"token|secret|credential|password|api_?key|cookie|authorization|signature|client_?id",k,re.I):
            continue
        path=prefix+"."+k if prefix else k
        if isinstance(v,(list,dict)) or (isinstance(v,str) and v.strip().startswith(("{","["))):
            yield from flatten(v,path,depth+1)
        elif type(v) in (str,int) and 0<len(str(v).strip())<=512 and str(v).isprintable():
            yield path,str(v).strip()


def choose(fields,manual,kind):
    if manual:
        return fields.get(manual)
    choices={}
    for path,value in fields.items():
        parts=path.lower().replace("_","").split(".")
        if any(re.search("owner|creator|author|member|user|avatar|folder|media|document|operator|admin",p) for p in parts):
            continue
        leaf=parts[-1]
        explicit=("knowledgebase","kb","wiki","base","library","knowledge","space")
        suffix=("id",) if kind=="id" else ("name","title","displayname")
        if leaf in [x+y for x in explicit for y in suffix]:
            rank=0
        elif leaf in suffix:
            rank=1 if any(x in ("kb","kbinfo","wiki","wikiinfo","knowledgebase","knowledgebaseinfo","baseinfo") for x in parts[:-1]) else (2 if len(parts)==1 else 3)
        else:
            continue
        choices.setdefault((rank,next(i for i,y in enumerate(suffix) if leaf.endswith(y))),set()).add(value)
    if choices:
        best=choices[min(choices)]
        if len(best)==1:
            return next(iter(best))


def library_page(data):
    rows = []
    for field in ("info_list", "knowledge_base_list", "knowledge_base_info_list", "infoList", "knowledgeBaseList", "items", "list"):
        if isinstance(data.get(field), list) and data[field]:
            rows = data[field]
            break
    items,paths=[],set()
    id_path,name_path=mapping.get()
    for row in rows:
        fields=dict(flatten(row))
        paths.update(fields)
        key=choose(fields,id_path,"id")
        name=choose(fields,name_path,"name")
        if key and (name or id_path):
            items.append({"id":key,"name":name or f"未命名库 {len(items)+1}"})
    cursor = data.get("next_cursor", data.get("nextCursor"))
    end = data.get("is_end", data.get("isEnd"))
    more = end not in (True, "true", 1, "1") and type(cursor) in (str,int) and str(cursor)
    return {"paths":sorted(paths)[:100], "items": items, "cursor": more or "", "raw":len(rows), "arrays":sum(isinstance(v,list) for v in data.values())}


def _query(action, body):
    if action not in ("search_knowledge_base", "search_knowledge", "get_media_info"):
        raise ValueError("仅支持检索")
    env = os.environ.copy()
    if credentials.get():
        env["IMA_CLIENT_ID"], env["IMA_API_KEY"] = credentials.get()
    env["IMA_BASE_URL"] = "https://ima.qq.com"
    env.pop("IMA_LAST_CHECK_FILE", None)
    env.pop("IMA_SKILL_VERSION", None)
    try:
        res = subprocess.run(
            ["node", str(SCRIPT), "openapi/wiki/v1/" + action, json.dumps(body)],
            env=env,
            timeout=45,
            capture_output=True,
            encoding="utf-8",
            check=False,
        )
    except subprocess.TimeoutExpired:
        raise RuntimeError("ima 请求超时，请稍后重试。") from None
    try:
        data = json.loads(res.stderr if res.returncode else res.stdout)
    except ValueError:
        raise RuntimeError("ima 未返回有效 JSON，请检查 Node.js 和网络。") from None
    if res.returncode or data.get("code") != 0:
        raise ImaError(data.get("msg") or "ima 请求失败", data.get("code"))
    result = data.get("data") or {}
    if action == "search_knowledge_base":
        return library_page(result)
    if action == "get_media_info":
        return result
    return search_page(result)


def search_page(result):
    if not isinstance(result,dict):
        raise RuntimeError("ima 响应格式异常")
    names=("info_list","infoList","knowledge_list","knowledgeList","items","results","list")
    rows=next((result[k] for k in names if isinstance(result.get(k),list) and result[k]),[])
    if not rows and any(isinstance(v,list) and v for k,v in result.items() if k not in names):
        raise RuntimeError("ima 搜索返回了未识别的列表")
    items=[]
    for x in rows:
        if not isinstance(x,dict):
            continue
        fields=[x]+[x[k] for k in ("knowledge_info","knowledgeInfo","media_info","mediaInfo","info","knowledge") if isinstance(x.get(k),dict)]
        def pick(*keys):
            return next((str(y[k]) for y in fields for k in keys if type(y.get(k)) in (str,int) and y[k]),"")
        title=pick("title","name","file_name","fileName")
        media=pick("media_id","mediaId")
        if title or media:
            items.append(dict(title=title,media_id=media,highlight_content=pick("highlight_content","highlightContent")))
    if rows and not items:
        raise RuntimeError("ima 搜索记录字段未识别")
    cursor=result.get("next_cursor") or result.get("nextCursor") or ""
    if result.get("is_end",result.get("isEnd")) in (True,"true",1,"1"):
        cursor=""
    return {"items":items,"cursor":str(cursor)}


@tool
def ima_libraries(query: str = "", cursor: str = "") -> dict:
    """按名称查找可访问的 ima 知识库。"""
    return _query("search_knowledge_base", dict(query=query, cursor=cursor, limit=20))


@tool
def ima_search(knowledge_base_id: str, query: str, cursor: str = "") -> dict:
    """仅在指定 ima 库检索标题和匹配片段，结果不代表已核验全文。"""
    if not knowledge_base_id.strip() or not query.strip():
        raise ValueError("请指定知识库并输入关键词")
    seen=set()
    for _ in range(3):
        seen.add(cursor)
        page=_query("search_knowledge",dict(knowledge_base_id=knowledge_base_id,query=query,cursor=cursor))
        cursor=page.get("cursor","")
        if page["items"] or not cursor or cursor in seen:
            break
    return page


def main():
    if (
        not shutil.which("node")
        or int(
            subprocess.check_output(
                ["node", "-p", "process.versions.node.split('.')[0]"], text=True
            )
        )
        < 18
    ):
        raise RuntimeError("请先安装 Node.js 18 或更高版本。")
    print(
        "ima 1.1.10 · 只读检索。凭证可在 https://ima.qq.com/agent-interface 获取。临时输入仅对本次进程有效。"
    )
    for key, alias, file, label in [
        ("IMA_CLIENT_ID", "IMA_OPENAPI_CLIENTID", "client_id", "Client ID"),
        ("IMA_API_KEY", "IMA_OPENAPI_APIKEY", "api_key", "API Key"),
    ]:
        if not (
            os.getenv(key)
            or os.getenv(alias)
            or (Path.home() / ".config/ima" / file).is_file()
        ):
            val = getpass.getpass(label + "（输入隐藏，留空退出）> ").strip()
            if not val:
                return
            os.environ[key] = val
    keyword = input("知识库名称（留空列出可访问库）> ").strip()
    cursor = ""
    while True:
        page = ima_libraries.invoke({"query": keyword, "cursor": cursor})
        items = page["items"]
        if not items:
            print("未找到可访问的知识库，请检查名称与授权。")
            return
        for i, row in enumerate(items, 1):
            print(i, row.get("name", ""))
        choice = input("输入库序号，n 翻页，回车退出 > ").strip()
        if choice == "n" and page["cursor"]:
            cursor = page["cursor"]
            continue
        if not choice.isdecimal() or not 1 <= int(choice) <= len(items):
            return
        library = items[int(choice) - 1]["id"]
        break
    while True:
        query = input("论文关键词（回车退出）> ").strip()
        if not query:
            return
        cursor = ""
        while True:
            result = ima_search.invoke(
                {"query": query, "knowledge_base_id": str(library), "cursor": cursor}
            )
            print("本页匹配", len(result["items"]), "条")
            for hit in result["items"]:
                print(hit.get("title", ""), hit.get("highlight_content", "")[:350])
            cursor = result["cursor"]
            if not cursor or input("n 翻页，回车换关键词 > ").strip() != "n":
                break


if __name__ == "__main__":
    try:
        main()
    except (RuntimeError, ValueError, OSError, EOFError, KeyboardInterrupt) as exc:
        print(str(exc))
        raise SystemExit(1)
