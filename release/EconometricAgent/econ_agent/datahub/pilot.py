"""One preselected exploratory regression per deep request. No model-authored code."""
from dataclasses import dataclass
import io
import json
import re
import numpy as np
import pandas as pd
import statsmodels.api as sm

from .catalog import BY_KEY
from .collect import label, plan


class Stop(Exception):
    pass


@dataclass
class Spec:
    kind: str
    jobs: list
    title: str
    y: str
    x: str
    minimum: int
    lags: int
    boundary: str
    follow: str


DEBT = r"化债|地方政府债|地方债|置换债|再融资债"
MACRO = "新增人民币贷款|新增贷款|信贷|融资行为|融资约束"
EXCLUDE = r"不(?:要|做|用|跑|需要)?(?:初步)?回归|仅写计划书|只写计划书|跳过回归"


def select(q,jobs):
    equity=[j for j in jobs if j[0]=="price"]
    balance=[j for j in jobs if j[0]=="balance"]
    if re.search(DEBT,q):
        return Spec("debt",[("local",""),("cn_new_loans","")],
            "全国地方政府债发行与信贷的月度关联",
            "当月新增人民币贷款较上年同月的增量（千亿元）",
            "上月全国地方政府债发行额较上年同月的增量（千亿元）",36,12,
            "只检验全国融资背景。发行额覆盖各类地方政府债，不能识别置换规模、地区政策暴露或国企融资效应。按券名与发行日合并同券跨市场记录，仍需核对覆盖与口径。",
            "优先核对省级置换额度与落地日期，匹配政策前平台身份和企业新增借款。按政策前暴露强度设计事件研究，先画处理前趋势，并分开比较平台国企与一般国企。")
    if balance and re.search("杠杆|负债率|借款|融资|贷款利率|LPR",q,re.I):
        if len(balance)!=1:
            raise Stop("多个企业需先确定面板样本和聚类层级。请先指定单一企业做季度探索，或另行构建企业面板。")
        return Spec("balance",[balance[0],("lpr_1y","")],balance[0][1]+" 的季度杠杆与贷款报价",
            "资产负债率环比变化（百分点）","上一季度末一年期 LPR 的环比变化（百分点）",20,4,
            "按报告期衡量单一企业，不能推断融资约束或政策效应。资产规模变化也会改变杠杆率。",
            "拆分短期和长期借款，检查资产分母变化。扩展到同业企业后，以政策前浮息债务占比刻画利率暴露，核对公告日。")
    if equity and re.search("动量|反转|momentum",q,re.I):
        if len(equity)!=1:
            raise Stop("动量探索以单只股票为单位，请指定一个代码。多股票需另建组合并处理共同风险。")
        n=60 if re.search(r"60\s*(?:期|天|日|个交易日)",q) else 20
        return Spec("momentum"+str(n),equity,equity[0][1]+" 的滞后动量与次日收益",
            "当日收益率（%）",f"截至上一交易记录的 {n} 期动量（%）",80,5,
            "按前复权交易记录对齐，未扣成本。此处为样本内预测关联，不代表可交易收益。",
            "冻结窗口和信号方向，在新增时期做滚动样本外检验，与零收益预测比较，并计入换手和交易成本。")
    if re.search(MACRO,q) and re.search(r"LPR|贷款市场报价利率",q,re.I):
        return Spec("loans",[("cn_new_loans",""),("lpr_1y","")],"贷款报价与新增贷款",
            "当月新增人民币贷款较上年同月的增量（千亿元）","上月一年期 LPR 的月度变化（百分点）",36,12,
            "报价和信贷需求可能共同回应经济周期，不能推断降息的因果效果。",
            "分解居民与企业贷款并核对贷款需求指标，检验政策是否提前被预期。")
    daily=[j for j in jobs if j[0] in ("price","future","index","bond") or
           (j[0] in BY_KEY and BY_KEY[j[0]].category in ("equity","futures"))]
    if len(daily)==2:
        from .collect import RULES,INDEX,FUT,STOCKS
        def pos(j):
            k,arg=j
            patterns=[re.escape(arg)] if arg else [RULES[k]]
            patterns += [re.escape(t) for t,s in {**INDEX,**FUT}.items() if s==arg]
            patterns += [re.escape(info["name"]) for sym,info in STOCKS.items() if sym[:6]==arg]
            return min([m.start() for pat in patterns if (m:=re.search(pat,q,re.I))]+[len(q)])
        if re.search("对.+影响|带动|驱动",q):
            daily.sort(key=pos,reverse=True)
        elif len(equity)==1:
            daily.sort(key=lambda j:j[0]!="price")
        else:
            daily.sort(key=pos)
        return Spec("pair",daily,"两项资产的同期联动",label(daily[0]).strip()+" 区间收益率（%）",
            label(daily[1]).strip()+" 区间收益率（%）",60,5,
            "按共同报价日对齐后再算收益。收盘时点、停牌及合约换月可能造成偏差，同期联动不能说明预测能力。",
            "对齐交易时段，控制共同市场因子。若涉及期货，先剔除换月窗口，再检验滞后关系。")
    if len(daily)>2:
        raise Stop("命中多个市场标的。请指定两个标的及方向，避免遍历配对后挑选显著结果。")
    raise Stop("尚未匹配到预设模型。可指定一只股票的动量、两项资产联动、单一企业杠杆与 LPR，或全国地方债与新增贷款。")


def read(files,job):
    name="_".join(filter(None,job))+".csv"
    if name not in files:
        raise Stop("缺少"+label(job).strip()+"。请核对本轮来源和区间，补齐后再估计。")
    f=pd.read_csv(io.BytesIO(files[name]),low_memory=False)
    f["date"]=pd.to_datetime(f["date"],errors="raise")
    return f.sort_values("date").set_index("date")


def series(f,cols,freq=None):
    field=next((n for n in cols if n in f),None)
    if not field:
        raise Stop("没有识别到所需列 "+"/".join(cols)+"，请核对原始分表。")
    v=pd.to_numeric(f[field],errors="coerce").replace([np.inf,-np.inf],np.nan)
    if freq:
        v.index=v.index.to_period(freq)
    if v.index.has_duplicates:
        raise Stop("同一时期存在重复观测，请核对日期和数据版本。")
    return v


def prepare(spec,files,window=None):
    a=read(files,spec.jobs[0])
    b=read(files,spec.jobs[1]) if len(spec.jobs)>1 else None
    if spec.kind in ("debt","loans","balance"):
        if spec.kind=="debt":
            if window:
                start,end=map(pd.Timestamp,window)
                if start.day!=1:
                    a=a.loc[a.index.to_period("M")>start.to_period("M")]
                if not end.is_month_end:
                    a=a.loc[a.index.to_period("M")<end.to_period("M")]
                if a.empty:
                    raise Stop("没有覆盖完整自然月的地方债记录。")
            if not {"债券名称","实际发行总量"}<=set(a):
                raise Stop("缺少债券名称或实际发行总量，不能核对同券记录。")
            tmp=a.reset_index()[["date","债券名称","实际发行总量"]].copy()
            tmp["债券名称"]=tmp["债券名称"].astype("string").str.replace(r"\s+","",regex=True)
            tmp["实际发行总量"]=pd.to_numeric(tmp["实际发行总量"],errors="coerce")
            if tmp.isna().any().any() or tmp["债券名称"].eq("").any() or not np.isfinite(tmp["实际发行总量"]).all() or (tmp["实际发行总量"]<0).any():
                raise Stop("地方债券名或金额缺失、异常，请核对发行明细，不能用零填补。")
            if tmp.groupby(["date","债券名称"])["实际发行总量"].nunique().max()>1:
                raise Stop("同日同名债券金额冲突，请先用发行文件核对跨市场记录。")
            tmp=tmp.drop_duplicates(["date","债券名称"])
            x=tmp.groupby(tmp.date.dt.to_period("M"))["实际发行总量"].sum()/1000
            y=series(b,["value"],"M")/1000
        elif spec.kind=="loans":
            y=series(a,["value"],"M")/1000
            x=series(b,["value"],"M")
        else:
            y=series(a,["debt_asset_ratio"],"Q")*100
            m=series(b,["value"],"M")
            x=m[m.index.month%3==0].copy()
            x.index=x.index.asfreq("Q")
        raw=pd.concat([y.rename("outcome_level"),x.rename("exposure_level")],axis=1).sort_index()
        raw=raw.reindex(pd.period_range(raw.index.min(),raw.index.max(),freq=y.index.freq))
        raw["y"]=raw.outcome_level.diff(1 if spec.kind=="balance" else 12)
        raw["x"]=raw.exposure_level.diff(12 if spec.kind=="debt" else 1).shift(1)
        # A missing calendar period must not become a single-step HAC lag.
        sample=raw.dropna(subset=["x","y"])
        if len(sample)>1 and (np.diff(sample.index.asi8)!=1).any():
            raise Stop("变换后样本中间缺期。请检查漏报月份或季度，不将缺报当成零发行。")
    else:
        y=series(a,["close","value","收盘价"])
        x=series(b,["close","value","收盘价"]) if b is not None else y
        raw=pd.concat([y.rename("outcome_level"),x.rename("exposure_level")],axis=1,join="inner").dropna().sort_index()
        if (raw<=0).any().any():
            raise Stop("发现非正报价，需先核对价格口径。")
        raw["y"]=raw.outcome_level.pct_change(fill_method=None)*100
        raw["x"]=raw.exposure_level.pct_change(fill_method=None)*100 if b is not None else raw.exposure_level.pct_change(int(spec.kind[8:]),fill_method=None).shift(1)*100
        sample=raw.dropna()
    sample=sample.copy()
    sample.index=sample.index.astype(str)
    sample.index.name="period"
    return sample


def estimate(spec,sample):
    n=len(sample)
    if n<spec.minimum:
        raise Stop(f"对齐与滞后后剩 {n} 期，低于本版探索门槛 {spec.minimum} 期。请扩大原始区间或检查两表重叠时段。")
    x,y=(sample[k].to_numpy(dtype=float) for k in ("x","y"))
    if not np.isfinite(np.r_[x,y]).all() or min(x.std(),y.std())<1e-10:
        raise Stop("变量缺少有效变动，无法稳定估计斜率。")
    if spec.kind in ("loans","balance") and np.count_nonzero(abs(x)>1e-10)<5:
        raise Stop("区间内 LPR 有效变动少于 5 次，需更多政策变动或企业间暴露差异。")
    X=sm.add_constant(x)
    if np.linalg.matrix_rank(X)!=2:
        raise Stop("解释变量与常数项共线。")
    model=sm.OLS(y,X).fit()
    if model.rsquared>1-1e-10:
        raise Stop("近乎完美拟合，请排查重复序列或机械恒等关系。")
    fit=model.get_robustcov_results(cov_type="HAC",maxlags=spec.lags,use_correction=True,use_t=True)
    lo,hi=fit.conf_int()[1]
    if not np.isfinite([lo,hi,fit.pvalues[1],fit.bse[1]]).all() or fit.bse[1]<=0:
        raise Stop("稳健标准误不可用，请检查样本变动。")
    beta=fit.params[1]
    halves=[]
    for rows in np.array_split(np.arange(n),2):
        halves.append(float(sm.OLS(y[rows],X[rows]).fit().params[1]) if np.ptp(x[rows])>1e-10 else None)
    # Exact deletion formula for OLS with one regressor and an intercept.
    dx=x-x.mean()
    ss=dx@dx
    h=1/n+dx**2/ss
    if h.max()>1-1e-10:
        raise Stop("斜率由单一极端观测决定，需扩展样本。")
    delta=dx*model.resid/(ss*(1-h))
    i=int(np.argmax(np.abs(delta)))
    if None in halves:
        stability="有半段缺少解释变量变动，无法比较方向。下一步先补足有变化的时期。"
    elif halves[0]*halves[1]<=0:
        stability="前后半段方向不一致。下一步先按事先确定的制度变化日期检验结构变化。"
    elif lo<=0<=hi:
        stability="区间包含零，方向仍不确定。下一步先核对测量误差并增加独立观测。"
    else:
        stability="前后半段同向且全样本区间不含零。下一步固定设定，用未参与本轮估计的新样本复核。"
    influence=abs(delta[i])>=0.5*abs(beta)
    if influence:
        stability="单期影响较大，先核对 "+sample.index[i]+" 的原始值和同期事件，保留全样本作对照。"+stability
    return dict(n=n,first=sample.index[0],last=sample.index[-1],alpha=float(fit.params[0]),beta=float(beta),
                se=float(fit.bse[1]),ci95=[float(lo),float(hi)],p=float(fit.pvalues[1]),r2=float(fit.rsquared),
                halves=halves,most_influential=sample.index[i],leave_one_out=float(beta-delta[i]),advice=stability)


def run(question,files,window=None):
    spec=None
    out={}
    result={"estimated":False}
    try:
        spec=select(question,plan(question)[2])
        result["spec"]=vars(spec)
        sample=prepare(spec,files,window)
        result["aligned_n"]=len(sample)
        out["pilot_sample.csv"]=sample.to_csv().encode("utf-8-sig")
        r=estimate(spec,sample)
        result.update(estimated=True,statistics=r)
        halves="、".join("无法估计" if v is None else f"{v:.4g}" for v in r["halves"])
        text=(f"**{spec.title}**（探索性关联）\n\nY 为{spec.y}，X 为{spec.x}。含截距的一元 OLS，Newey–West 标准误，滞后 {spec.lags} 期。\n\n"
              f"{r['first']} 至 {r['last']}，有效观测 {r['n']} 期。X 每增加 1 个上述单位，拟合的 Y 变化 {r['beta']:.4g} 个上述单位。"
              f"95% 置信区间 [{r['ci95'][0]:.4g}, {r['ci95'][1]:.4g}]，稳健标准误 {r['se']:.4g}，双侧 p 值 {r['p']:.4g}，R² {r['r2']:.4g}。\n\n"
              f"按时间等分的斜率分别为 {halves}。逐期剔除时，影响最大的一期为 {r['most_influential']}，剔除后斜率为 {r['leave_one_out']:.4g}。"
              f"分段只作描述。{spec.boundary}\n\n## 下一步研究方向\n\n{r['advice']}\n\n{spec.follow}")
    except (Stop,KeyError,ValueError,TypeError,IndexError,np.linalg.LinAlgError) as exc:
        reason=str(exc) if isinstance(exc,Stop) else "字段或日期不符合预设，请检查原始分表。"
        result["reason"]=reason
        text="**未估计。** "+reason
        if spec:
            text+="\n\n拟检验"+spec.title+"。"+spec.boundary+"\n\n## 下一步研究方向\n\n"+spec.follow
    out["pilot.json"]=json.dumps(result,ensure_ascii=False,indent=2,allow_nan=False).encode()
    out["pilot.md"]=text.encode()
    return text,out,result["estimated"]
