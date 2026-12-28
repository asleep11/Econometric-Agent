import json
import pytest
from test_auto_ima import client,headers,opts
from econ_agent.agent import proposal,ima,literature,papers
from econ_agent.agent.llm_client import ModelConfig

MC={"model":"mock","protocol":"openai","base_url":"https://mock.local/v1"}
PRO={"message":"政府化债周期对国企融资行为的约束","model_config":MC,"mode":"deep","offline":True}
OPT={**opts,"sources":["cn"],"readPapers":True,"modelConsent":True}

def draft(ref=""):
    return json.dumps({k:k+"完整内容"+(ref if k=="文献与研究缺口" else "") for k in proposal.FIELDS},ensure_ascii=False)

def test_ima_first(tmp_path,monkeypatch):
    events=[]
    async def lookup(src,q):
        assert ima.credentials.get()==(OPT["client"],OPT["key"])
        assert q=="债务置换"
        events.append("lookup")
        return dict(hits=[{"title":"融资研究","_media":"m1","snippet":"NOT_A_SOURCE"}])
    async def load(rows,options,tasks):
        assert rows[0]["items"][0]["_media"]=="m1"
        events.append("read")
        return [dict(title="融资研究",passages=[dict(page=8,text="EVIDENCE_ONLY")])]
    async def ask(cfg,msgs,**kw):
        txt=msgs[-1]["content"]
        assert "NOT_A_SOURCE" not in txt and OPT["key"] not in txt
        if "来源摘录" not in txt:
            events.append("terms")
            return '{"zh":"债务置换","en":"local debt"}'
        assert "EVIDENCE_ONLY" in txt
        events.append("review" if "待核初稿" in txt else "draft")
        return draft("[S1]")
    monkeypatch.setattr(literature,"lookup",lookup)
    monkeypatch.setattr(papers,"load",load)
    monkeypatch.setattr(proposal.llm_client,"chat_complete",ask)
    r=client(tmp_path).post("/api/chat",json={**PRO,"ima":OPT},headers=headers).json()
    assert events==["terms","lookup","read","draft","review"],r
    assert r["result"]=="complete" and "PDF 第 8 页" in r["reply"]
    assert not ima.credentials.get()
    for f in tmp_path.rglob("*"):
        if f.is_file():
            assert OPT["key"].encode() not in f.read_bytes()
            assert b"EVIDENCE_ONLY" not in f.read_bytes()

def test_no_consent(tmp_path,monkeypatch):
    async def fail(*a,**kw):
        pytest.fail("unexpected outbound")
    monkeypatch.setattr(proposal.llm_client,"chat_complete",fail)
    monkeypatch.setattr(literature,"lookup",fail)
    r=client(tmp_path).post("/api/chat",json={**PRO,"ima":{**OPT,"modelConsent":False}},headers=headers).json()
    assert "未授权" in r["reply"]

def test_no_evidence(tmp_path,monkeypatch):
    async def ask(*a,**kw):return draft()
    monkeypatch.setattr(proposal.llm_client,"chat_complete",ask)
    r=client(tmp_path).post("/api/chat/stream",json=PRO)
    assert "预期贡献与局限" in r.text and "未取得可引用文献" in r.text and '"partial"' in r.text

def test_access(tmp_path,monkeypatch):
    def query(action,body):
        assert action=="search_knowledge_base"
        assert ima.credentials.get()==(OPT["client"],OPT["key"])
        return {"items":[{"id":"abc","name":"个人论文","private":1}]}
    monkeypatch.setattr(ima,"_query",query)
    c=client(tmp_path)
    assert c.post("/api/ima/libraries",json=OPT).status_code==403
    r=c.post("/api/ima/libraries",json=OPT,headers=headers)
    assert r.json()["items"]==[dict(id="abc",name="个人论文")]

def test_bad_reference():
    for text in ["[S99]","Smith (2024)","[1]"]:
        with pytest.raises(ValueError):proposal.validate(draft(text),{})

def test_missing_document(tmp_path,monkeypatch):
    async def fail(*a,**kw):pytest.fail("no model needed")
    async def lookup(src,q):return dict(hits=[])
    monkeypatch.setattr(proposal.llm_client,"chat_complete",fail)
    monkeypatch.setattr(literature,"lookup",lookup)
    r=client(tmp_path).post("/api/chat",headers=headers,json={**PRO,"ima":OPT,"_proposal_parameters":{"zh":"债务置换"}}).json()
    assert "未找到" in r["reply"] and r["result"]=="partial"

def test_pdf_page_and_custom_library(tmp_path,monkeypatch):
    from io import BytesIO
    from pypdf import PdfWriter
    from pypdf.generic import NameObject, DictionaryObject, DecodedStreamObject
    output=BytesIO()
    pdf=PdfWriter()
    pdf.add_blank_page(width=600,height=800)
    page=pdf.add_blank_page(width=600,height=800)
    font=DictionaryObject({NameObject("/Type"):NameObject("/Font"),NameObject("/Subtype"):NameObject("/Type1"),NameObject("/BaseFont"):NameObject("/Helvetica")})
    page[NameObject("/Resources")]=DictionaryObject({NameObject("/Font"):DictionaryObject({NameObject("/F1"):font})})
    stream=DecodedStreamObject()
    stream.set_data(b"BT /F1 12 Tf 40 740 Td (Abstract: We find a financing mechanism in these data.) Tj ET")
    page[NameObject("/Contents")]=pdf._add_object(stream)
    pdf.write(output)
    def query(action,body):
        if action=="search_knowledge":
            assert body["knowledge_base_id"]=="personal-abc"
            return {"items":[{"title":"Example","media_id":"pdf1"}]}
        assert action=="get_media_info" and body["media_id"]=="pdf1"
        return {"url_info":{"url":"private-url"}}
    async def fetch(info):return output.getvalue()
    async def ask(cfg,msgs,**kw):
        assert "private-url" not in str(msgs)
        assert "financing mechanism" in msgs[-1]["content"]
        return draft("[S1]")
    monkeypatch.setattr(ima,"_query",query)
    monkeypatch.setattr(papers,"fetch_pdf",fetch)
    monkeypatch.setattr(proposal.llm_client,"chat_complete",ask)
    r=client(tmp_path).post("/api/chat",headers=headers,json={**PRO,"ima":OPT,"_proposal_parameters":{"zh":"融资行为","library":"personal-abc"}}).json()
    assert "PDF 第 2 页" in r["reply"],r
