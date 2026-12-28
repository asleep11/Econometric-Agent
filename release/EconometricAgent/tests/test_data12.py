import io, json, zipfile, hashlib
from pathlib import Path
from types import SimpleNamespace
import pandas as pd
import pytest
from econ_agent.datahub import collect as c
from test_auto_ima import client,headers

def test_topics():
    a,b,j,_=c.plan("2020-2025 湖北化债、国企融资行为")
    assert (a,b)==("2020-01-01","2025-12-31")
    assert {("local",""),("lgfv",""),("region_gdp","湖北省"),("region_fiscal_rev","湖北省"),("cn_new_loans",""),("lpr_1y","")}<=set(j)
    j=c.plan("中际旭创财报和动量，沪铜、中证500股指期货")[2]
    assert {("price","300308"),("balance","300308"),("future","IC0"),("copper","")}<=set(j)
    with pytest.raises(ValueError):
        c.plan("2025-2020 化债")
    assert ("price","000300") not in c.plan("000300.SH")[2]

def test_adapters(monkeypatch):
    def report(symbol, indicator):
        assert symbol=="sz300308"
        return pd.DataFrame({"报告日":["20241231"],"负债合计":[2],"资产总计":[4]})
    def bond(**kw):
        return pd.DataFrame({"债券名称":["甲城投集团","乙电子"],"公告日期":["2024-02-01"]*2,"发行起始日":["2024-02-02"]*2})
    monkeypatch.setattr(c,"_ak",lambda:SimpleNamespace(stock_financial_report_sina=report,bond_local_government_issue_cninfo=bond,bond_corporate_issue_cninfo=bond))
    def load(k,arg=""):
        return c.pull((k,arg),"2024-01-01","2024-12-31")[0]
    assert load("balance","300308").debt_asset_ratio.iloc[0]==0.5
    assert len(load("lgfv"))==1 and len(load("local"))==2

def test_api(tmp_path,monkeypatch):
    monkeypatch.delenv("ECON_AGENT_NO_NETWORK",raising=False)
    price=pd.DataFrame({"date":pd.date_range("2024-01-01",periods=80).strftime("%Y-%m-%d"),"close":range(100,180)})
    def fetch(job,a,b):
        if job[0]=="copper":
            raise TimeoutError()
        return c.factors(price),"测试行情","元"
    monkeypatch.setattr(c,"pull",fetch)
    app=client(tmp_path)
    url="/api/research-data"
    payload=dict(online=True,question="2024 300308 动量和沪铜")
    assert app.post(url,json=payload).status_code==403
    assert app.post(url,headers=headers,json=dict(payload,online=False)).status_code==400
    assert not app.post(url,headers=headers,json=dict(payload,question="离线 300308")).json()["token"]
    r=app.post(url,headers=headers,json=payload).json()
    assert "1/2" in r["summary"] and "超时" in r["summary"]
    with zipfile.ZipFile(io.BytesIO(app.get(url+"/"+r["token"]).content)) as z:
        meta=json.loads(z.read("manifest.json"))
        buf=z.read("price_300308.csv")
        assert hashlib.sha256(buf).hexdigest()==meta["results"][0]["sha256"]
        f=pd.read_csv(io.BytesIO(buf))
        assert f.momentum_20.iloc[20]==pytest.approx(0.2)
        assert f.momentum_60.isna().sum()==60
    assert app.get(url+"/bad").status_code==404

def test_proposal_data(tmp_path,monkeypatch):
    from test_proposal11 import PRO,draft
    from econ_agent.agent import proposal
    monkeypatch.delenv("ECON_AGENT_NO_NETWORK",raising=False)
    async def call(cfg,msgs,**kw):
        assert "本机取数核验" in msgs[-1]["content"] and "测试来源" in msgs[-1]["content"]
        return draft()
    monkeypatch.setattr(proposal.llm_client,"chat_complete",call)
    monkeypatch.setattr(c,"pull",lambda *a:(pd.DataFrame({"date":["2024-03-01"],"value":[1.0]}),"测试来源","点"))
    r=client(tmp_path).post("/api/chat",json=dict(PRO,message="2024年沪深300",offline=False)).json()
    assert "样本与变量" in r["reply"] and "测试来源" in r["reply"] and r["planning"]["archive"],r

def test_market_adapter(monkeypatch):
    def history(symbol,start_date,end_date,adjust):
        assert symbol=="300308" and adjust=="qfq"
        return pd.DataFrame({"日期":["2024-01-02","2024-01-03"],"收盘":[50,51]})
    monkeypatch.setattr(c,"_ak",lambda:SimpleNamespace(stock_zh_a_hist_em=history))
    f,source,_=c.pull(("price","300308"),"2024-01-01","2024-02-01")
    assert f.return_1d.iloc[1]==pytest.approx(.02) and "东方财富" in source
