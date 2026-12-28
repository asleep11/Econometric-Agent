import asyncio, base64, io, json
import pytest
from matplotlib.figure import Figure
from econ_agent.agent import designer, ima, literature, papers, llm_client
from test_auto_ima import client, headers, opts

QUOTE = "Our identification strategy uses parallel trends"


def pdf():
    fig = Figure(figsize=(10, 2))
    fig.text(0.01, 0.6, QUOTE + " with a control group.")
    out = io.BytesIO()
    fig.savefig(out, format="pdf")
    return out.getvalue()


def request():
    return dict(
        message="如何用多期双重差分评估分期实施政策？",
        offline=True,
        model_config=dict(
            protocol="openai",
            model="mock",
            base_url="https://mock.invalid",
            api_key="dummy-secret",
        ),
        ima={
            "once": True,
            "readPapers": True,
            "modelConsent": True,
            "pdfs": [{"name": "local.pdf", "data": base64.b64encode(pdf()).decode()}],
        },
    )


def proposal():
    return {
        "preferred": 1,
        "reason": "适配分期处理",
        "check": "pretrend",
        "candidates": [
            {
                "method": method,
                "target": "组别效应",
                "assumptions": "平行趋势",
                "requirements": "面板数据",
                "risk": "预期效应",
                "evidence": [
                    {
                        "ref": "P1",
                        "page": 1,
                        "quote": QUOTE,
                        "interpretation": "核实平行趋势",
                    }
                ],
            }
            for method in ["分组估计", "交互加权"]
        ],
    }


@pytest.mark.parametrize(
    "votes,expected",
    [
        (["revise", "accept"], "accept"),
        (["block"], "block"),
        (["revise", "revise"], "revise"),
    ],
)
def test_design_review(tmp_path, monkeypatch, votes, expected):
    calls = []

    async def fake(cfg, msgs, **kw):
        calls.append(msgs)
        assert len(msgs) == 2 and "dummy-secret" not in str(msgs)
        if len(calls) % 2:
            return json.dumps(proposal())
        return json.dumps(
            dict(
                verdict=votes[len(calls) // 2 - 1],
                objection="样本不足",
                alternative="同期政策",
                action="增加检验",
            )
        )

    monkeypatch.setattr(llm_client, "chat_complete", fake)
    data = client(tmp_path).post("/api/chat", headers=headers, json=request()).json()
    rec = data["literature"]["research"]
    assert data["status"] == "stop" and rec["status"] == expected
    assert len(calls) == 2 * len(votes)
    assert len(rec["rounds"]) == len(votes)
    if len(votes) > 1:
        assert "样本不足" in calls[2][-1]["content"]
    for f in (tmp_path / ".research").glob("*"):
        assert (
            QUOTE.encode() not in f.read_bytes()
            and b"dummy-secret" not in f.read_bytes()
        )


def test_quote_rejection(tmp_path, monkeypatch):
    async def wrong(*a, **kw):
        bad = proposal()
        bad["candidates"][0]["evidence"][0]["page"] = 2
        return json.dumps(bad)

    monkeypatch.setattr(llm_client, "chat_complete", wrong)
    rec = (
        client(tmp_path)
        .post("/api/chat", headers=headers, json=request())
        .json()["literature"]["research"]
    )
    assert rec["status"] == "invalid" and not rec["rounds"]


def test_local_only(tmp_path, monkeypatch):
    async def forbidden(*a, **kw):
        pytest.fail("no remote model or ima allowed")

    for module, name in [(llm_client, "chat_complete"), (literature, "lookup")]:
        monkeypatch.setattr(module, name, forbidden)
    data = request()
    data["ima"]["modelConsent"] = False
    r = client(tmp_path).post("/api/chat", headers=headers, json=data).json()
    rec = r["literature"]["research"]
    assert rec["status"] == "local" and QUOTE in rec["docs"][0]["passages"][0]["text"]


def test_ima_pdf(tmp_path, monkeypatch):
    raw = pdf()

    async def lookup(src, term):
        return {
            "source": src,
            "hits": [
                {"_media": "secret-media", "title": "双重差分", "snippet": "双重差分"}
            ],
            "status": "ok",
        }

    def media(action, body):
        assert action == "get_media_info" and body["media_id"] == "secret-media"
        assert ima.credentials.get() == ("mock-client", "fake-key-not-saved")
        return {"url_info": {"url": "https://ima.qq.com/test?signature=secret-url"}}

    async def get(info):
        return raw

    monkeypatch.setattr(literature, "lookup", lookup)
    monkeypatch.setattr(ima, "_query", media)
    monkeypatch.setattr(papers, "fetch_pdf", get)
    data = request()
    data["ima"] = {**opts, "readPapers": True}
    r = client(tmp_path).post("/api/chat", headers=headers, json=data)
    assert "secret-media" not in r.text and "secret-url" not in r.text
    assert len(r.json()["literature"]["research"]["docs"]) == 1


def test_deny_non_pdf_or_untrusted_url():
    with pytest.raises(ValueError):
        papers.read_pdf(b"not a pdf")
    for url in [
        "http://ima.qq.com/a",
        "https://localhost/test",
        "https://myqcloud.com.example.org/test",
    ]:
        with pytest.raises(ValueError):
            asyncio.run(papers.fetch_pdf({"url_info": {"url": url}}))


def test_only_design_does_not_create_stock_case(tmp_path, monkeypatch):
    data = request()
    data["message"] = "请比较两篇论文的识别策略"
    data["ima"].update(designOnly=True, modelConsent=False)
    r = client(tmp_path).post("/api/chat", headers=headers, json=data).json()
    assert r["status"] == "complete" and not (tmp_path / "cases").exists()
    assert r["literature"]["research"]["status"] == "local"
    assert r["case_data"] is None


def test_only_approved_diagnostics():
    decisions = [{"task": "attribution", "cues": []}]
    rec = {"rounds": [{"plan": {"check": "industry"}}]}
    designer.apply(decisions, {**rec, "status": "block"})
    assert decisions[0]["cues"] == []
    designer.apply(decisions, {**rec, "status": "accept"})
    assert decisions[0]["cues"] == ["行业基准"]
