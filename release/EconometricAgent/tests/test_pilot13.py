import json,io,zipfile
import numpy as np
import pandas as pd
import pytest
from econ_agent.datahub import collect as c,pilot as p
from test_auto_ima import client


def check(q,frames,ok=True):
    text,archive,success=p.run(q,{k+".csv":c.safe_csv(f) for k,f in frames.items()})
    assert success==ok,text
    info=json.loads(archive['pilot.json'])
    sample=pd.read_csv(io.BytesIO(archive['pilot_sample.csv'])) if 'pilot_sample.csv' in archive else None
    return info,sample


def test_debt():
    rng=np.random.default_rng(1)
    t=pd.date_range('2018-01-01',periods=84,freq='MS')
    x=rng.uniform(100,5000,len(t))
    y=3000+0.45*np.roll(x,1)+rng.normal(0,500,len(x))
    debt=pd.DataFrame(dict(date=t,债券名称=['x'+str(i) for i in range(len(t))],实际发行总量=x))
    frames={'local':pd.concat([debt,debt]),'cn_new_loans':pd.DataFrame(dict(date=t,value=y))}
    info,s=check("湖北化债对国企融资影响",frames)
    assert len(s)==71
    np.testing.assert_allclose(s.x,(x[12:-1]-x[:-13])/1000)
    np.testing.assert_allclose(s.y,(y[13:]-y[1:-12])/1000)
    stats=info["statistics"]
    assert stats['beta']==pytest.approx(np.polyfit(s.x,s.y,1)[0])
    i=s[s.period==stats["most_influential"]].index[0]
    assert stats['leave_one_out']==pytest.approx(np.polyfit(s.x.drop(i),s.y.drop(i),1)[0])
    frames["local"]=debt.drop(30)
    assert "缺期" in check("化债",frames,False)[0]["reason"]
    frames['local']=pd.concat([debt,debt.iloc[[5]].assign(实际发行总量=42)])
    assert "冲突" in check("化债",frames,False)[0]["reason"]


def test_balance():
    t=pd.date_range('2018-01-01',periods=96,freq='ME')
    rand=np.random.default_rng(2)
    f=pd.DataFrame(dict(date=t[2::3],debt_asset_ratio=rand.uniform(.1,.8,32)))
    lpr=pd.DataFrame(dict(date=t,value=rand.normal(4,.1,96)))
    info,s=check("300308 资产负债率与LPR",dict(balance_300308=f,lpr_1y=lpr))
    assert len(s)==30
    assert s.x.iloc[0]==pytest.approx(lpr.value.iloc[5]-lpr.value.iloc[2])
    assert s.y.iloc[0]==pytest.approx((f.debt_asset_ratio.iloc[2]-f.debt_asset_ratio.iloc[1])*100)
    check("300308 资产负债率与LPR",dict(balance_300308=f,lpr_1y=lpr.assign(value=3)),False)
    check("新增贷款与LPR",dict(cn_new_loans=lpr.assign(value=rand.uniform(500,600,96)),lpr_1y=lpr))


def price():
    return pd.DataFrame(dict(date=pd.bdate_range("2024-01-01",periods=200),close=np.random.default_rng(4).normal(0,.1,200).cumsum()+10))


def test_market():
    a=price()
    info,s=check("中际旭创20日动量",dict(price_300308=a))
    assert s.x.iloc[0]==pytest.approx(100*(a.close.iloc[20]/a.close.iloc[0]-1))
    assert s.y.iloc[0]==pytest.approx(100*(a.close.iloc[21]/a.close.iloc[20]-1))
    check("中际旭创动量",dict(price_300308=a.iloc[:60]),False)
    check("中际旭创与沪深300联动",dict(price_300308=a,csi300=a),False)
    b=a.assign(value=np.arange(len(a))+300).drop(columns='close').drop(4)
    info,s=check("沪铜和螺纹钢联动",dict(copper=b,rebar=a))
    assert len(s)==198
    check("中际旭创动量",{},False)


def test_deep(tmp_path,monkeypatch):
    monkeypatch.delenv("ECON_AGENT_NO_NETWORK",raising=False)
    from test_proposal11 import PRO,draft
    from econ_agent.agent import proposal
    monkeypatch.setattr(c,"pull",lambda *a:(price(),"行情测试","元"))
    app=client(tmp_path)
    body={"message":"2024年中际旭创动量","mode":"deep","offline":False}
    r=app.post('/api/chat',json=body).json()
    assert '下一步研究方向' in r["reply"] and '置信区间' in r["reply"],r
    with zipfile.ZipFile(io.BytesIO(app.get('/api/research-data/'+r['planning']['archive']).content)) as z:
        assert json.loads(z.read('pilot.json'))['estimated']
        assert 'pilot_sample.csv' in z.namelist()
    async def call(cfg,msgs,**kw):
        assert '本机初步回归' in msgs[-1]['content']
        return draft()
    monkeypatch.setattr(proposal.llm_client,'chat_complete',call)
    r=app.post('/api/chat',json={**PRO,**body}).json()
    assert '样本与变量' in r["reply"] and '初步回归' in r["reply"],r
    r=app.post('/api/chat',json={**body,"message":"中际旭创动量，不做回归"}).json()
    assert '## 初步回归' not in r['reply']
