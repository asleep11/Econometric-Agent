import json
import shutil
import subprocess
import sys
from pathlib import Path

import pandas as pd
import pytest
from econ_agent.agent.tools import Toolbox
from econ_agent.agent import research_agent
from econ_agent.agent.replay import evaluate

def execute(tb,code,series=None):
    return tb.run("run_python",dict(code=code,series=series or [],objective="test",check="assert"))

def test_real_series_and_replay(tmp_path):
    root=Path(__file__).resolve().parents[1]
    tb=Toolbox(root,tmp_path,offline=True)
    assert tb.run("get_series",dict(id="index:sh000905",start="2010-01-01",end="2026-12-22"))["ok"]
    code="""
import datetime
x=data['s1']
p=x['value']
days=x['date']
g={}
for i in range(1,len(p)):
    k=datetime.date.fromisoformat(days[i]).weekday()
    g.setdefault(k,[]).append(100*(p[i]/p[i-1]-1))
assert sum(len(v) for v in g.values())==len(p)-1
{'metrics':{'Monday':sum(g[0])/len(g[0]),'Friday':sum(g[4])/len(g[4])},
 'curves':{'change':dict(date=days[1:],value=[100*(p[i]/p[i-1]-1) for i in range(1,len(p))],unit='%')}}
"""
    result=execute(tb,code,["s1"])
    assert result["ok"],result
    s=pd.read_csv(root/"examples/CSI500.csv",index_col="date",parse_dates=True).value
    means=s.pct_change().groupby(s.index.weekday).mean()*100
    assert result["metrics"]==pytest.approx({"Monday":means[0],"Friday":means[4]})
    assert result["outputs"]["change"]=="s2"
    assert tb.run("describe",dict(series="s2"))["ok"]
    folder=tmp_path/result["analysis"]
    assert "Replay OK" in subprocess.check_output([sys.executable,str(folder/"replay.py")],text=True)
    (folder/"result.json").write_text("{}")
    assert subprocess.run([sys.executable,str(folder/"replay.py")]).returncode!=0

def test_independent_simulation(tmp_path):
    tb=Toolbox(tmp_path,tmp_path/"jobs",offline=True)
    program="""
import random
random.seed(22)
def estimate(n):
    count=0
    for _ in range(n):
        if random.random()**2+random.random()**2 < 1:
            count+=1
    return 4*count/n
a=estimate(10000)
assert 3<a<3.3
dict(metrics={'approx':a})
"""
    assert execute(tb,program)["ok"]
    assert not execute(tb,"assert False\n{'metrics':{'wrong':1}}")["ok"]
    assert not execute(tb,"{'metrics':{'x':1},'curves':{'a':{'date':['2023-02-01'],'value':[]}}}")["ok"]

@pytest.mark.parametrize("s",["open('unknown')","import os\nos.getenv('HOME')","import socket","import subprocess","1/0","{'metrics':{}}"])
def test_limits(s):
    with pytest.raises(Exception):
        evaluate(s+"\n{'metrics':{'x':1}}" if not s.startswith("{") else s,{})

def test_original_question_runs_generated_program(tmp_path,monkeypatch):
    from test_auto_ima import client
    shutil.copytree(Path(__file__).resolve().parents[1]/"examples",tmp_path/"examples")
    steps=[
        ("read_skill",{"name":"devils-advocate"}),
        ("get_series",dict(id="index:sh000905",start="2010-01-01",end="2026-12-22")),
        ("run_python",dict(series=["s1"],code="1/0",objective="test",check="test")),
        ("run_python",dict(series=["s1"],code="""d=data['s1']['date']
p=data['s1']['value']
m=[i for i in range(len(d)-1) if d[i][:7]!=d[i+1][:7]]
r=[]
for a,b in zip(m[3:-1],m[4:]):
    if p[a] < min(p[a-3:a]):
        r.append(p[b+1]/p[a+1]-1)
assert len(r)>0
{'metrics':{'observations':len(r),'average':sum(r)/len(r)}}""",objective="条件持有期研究",check="有效观测数") )]
    async def model(cfg,msgs,tools,**kw):
        assert "monthly_backtest" not in {t["name"] for t in tools}
        if steps:
            n,args=steps.pop(0)
            if n=="run_python" and not steps:
                assert "ZeroDivision" in msgs[-1]["content"]
            return dict(content="",tool_calls=[dict(id=str(len(steps)),name=n,arguments=args)])
        r=json.loads(msgs[-1]["content"])
        assert r["ok"],r
        return dict(content=f"条件成立的月份共有 {r['metrics']['observations']} 个，未扣成本。")
    monkeypatch.setattr(research_agent,"call_model",model)
    question="探究中证500 月度交易策略"
    c=client(tmp_path)
    assert c.post("/api/chat",json={"message":question,"offline":True}).json()["result"]=="needs_input"
    r=c.post("/api/chat",json={"message":question,"offline":True,"model_config":{"protocol":"openai","model":"mock","base_url":"https://mock.local/v1"}}).json()
    assert r["result"]=="complete" and "条件成立" in r["reply"],r
    folder=next((tmp_path/"hub_runs").glob("agent_*"))
    assert (folder/"analysis_3/failure.json").is_file()
    assert (folder/"analysis_4/manifest.json").is_file()

def test_api_protocol_for_unseen_question(tmp_path,monkeypatch):
    from test_auto_ima import client
    from econ_agent.agent import tool_llm
    async def post(url,headers,payload,timeout):
        last=payload['messages'][-1]
        assert 'run_python' in [x['function']['name'] for x in payload['tools']]
        if last['role']=='user':
            args=dict(series=[],objective="均匀分布的离散样本中位数绝对偏差",check="与手算中位数对比",
                      code="import statistics\nx=list(range(1,102))\nm=statistics.median(x)\nassert m==51\ndict(metrics=dict(mad=statistics.median([abs(i-m) for i in x])))")
            msg={"tool_calls":[dict(id='c1',type='function',function=dict(name='run_python',arguments=json.dumps(args)))]}
        else:
            assert last['tool_call_id']=='c1'
            assert json.loads(last["content"])["metrics"]["mad"]==25
            msg=dict(content="样本的中位数绝对偏差为 25。")
        return {"choices":[{"message":msg}]}
    monkeypatch.setattr(tool_llm,"_post",post)
    response=client(tmp_path).post("/api/chat/stream",json={"message":"计算从一到一百零一这些整数的中位数绝对偏差",
        "model_config":{"model":"mock","protocol":"openai","base_url":"https://mock.local/v1"},"offline":True})
    events=[json.loads(s[6:]) for s in response.text.splitlines() if s.startswith("data: ")]
    assert events[-1]["result"]=="complete" and "偏差为 25" in response.text
