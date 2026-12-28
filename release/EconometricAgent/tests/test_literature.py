import json
from types import SimpleNamespace
from starlette.testclient import TestClient
from econ_agent.server import create_app
from econ_agent.agent import ima

HEAD = {"origin": "http://127.0.0.1:8765", "x-ima-read": "1"}
BODY = {
    "sources": ["cn", "en", "bank", "semi"],
    "client": "demo",
    "key": "dummy-key",
    "query": "双重差分",
    "english": "DID",
}


def test_ima_web(tmp_path, monkeypatch):
    def fake(args, **kwargs):
        assert kwargs["env"]["IMA_API_KEY"] == "dummy-key"
        req = json.loads(args[-1])
        if "limit" in req:
            names = {
                "经济研究期刊-合集": "经济研究期刊-合集",
                "英文顶刊完整论文": "英文顶刊完整论文",
                "SemiAnalysis": "SemiAnalysis研报库",
            }
            items = (
                [{"name": names[req["query"]], "id": "test"}]
                if req["query"] in names
                else []
            )
        elif req["query"] == "DID":
            items = [{"title": "A", "highlight_content": "B"}]
        else:
            items = []
        return SimpleNamespace(
            returncode=0, stdout=json.dumps({"code": 0, "data": {"info_list": items}})
        )

    monkeypatch.setattr(ima.subprocess, "run", fake)
    client = TestClient(
        create_app(tmp_path), base_url=HEAD["origin"], client=("127.0.0.1", 5000)
    )
    url = "/api/ima/search"
    assert client.post(url, json=BODY).status_code == 403
    assert (
        client.post(
            url, json={**BODY, "sources": ["personal"]}, headers=HEAD
        ).status_code
        == 400
    )
    r = client.post(url, json=BODY, headers=HEAD)
    assert r.status_code == 200 and "dummy-key" not in r.text
    a, b, c, d = r.json()["results"]
    assert (
        "无匹配" in a["status"]
        and b["hits"][0]["snippet"] == "B"
        and "未列出" in c["status"]
        and d["hits"]
    )
    assert not (tmp_path / ".research").exists()
