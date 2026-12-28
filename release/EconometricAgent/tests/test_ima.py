import json
from types import SimpleNamespace
import pytest
from econ_agent.agent import ima


def test_ima_scope(monkeypatch):
    def fake(args, **kwargs):
        assert kwargs["env"]["IMA_BASE_URL"] == "https://ima.qq.com"
        assert "test-secret" not in str(args)
        assert args[2] == "openapi/wiki/v1/search_knowledge"
        assert json.loads(args[-1])["query"] == "政策评估"
        return SimpleNamespace(
            returncode=0, stdout='{"code":0,"data":{"info_list":[{"title":"example"}]}}'
        )

    monkeypatch.setenv("IMA_API_KEY", "test-secret")
    monkeypatch.setenv("IMA_BASE_URL", "https://example.invalid")
    monkeypatch.setattr(ima.subprocess, "run", fake)
    assert (
        ima.ima_search.invoke({"query": "政策评估", "knowledge_base_id": "a"})["items"][
            0
        ]["title"]
        == "example"
    )
    with pytest.raises(ValueError):
        ima._query("add_knowledge", {})


def test_ima_denied(monkeypatch):
    monkeypatch.setattr(
        ima.subprocess,
        "run",
        lambda *a, **kw: SimpleNamespace(
            returncode=0, stdout='{"code":110030,"msg":"无权限"}'
        ),
    )
    with pytest.raises(RuntimeError, match="无权限"):
        ima.ima_libraries.invoke({})
