"""Research instructions, model-authored programs and recorded evidence."""
import json
from pathlib import Path
import shutil
import pandas as pd
import numpy as np
from .replay import evaluate,digest

SKILLS=Path(__file__).resolve().parents[2]/".claude"/"skills"
GUIDES=("research-plan","explain-evidence","check-identification","challenge","devils-advocate",
        "research-code","fetch-openbb","diagnostics","validate-data","audit-reproducibility",
        "financial-econometrics-expert")

LOCAL_CODE_GUIDE = """本地表、题内给定数组、公式验算、概率分布和计量推断优先用 run_local_python。
内置数据直接写入脚本，不探查无关文件。代码诊断以逐行审阅和微型样本验证为主，除非明确要求，不扫描市场大表。
只有处理已有序列句柄、返回 curves 或复跑 Python 子集才用 run_python。以下 metrics 返回协议仅适用于 run_python。"""

CALIBER_GUIDE = """实证计算按题意核对以下四项，题目明确约定优先。
1. 明确样本和数据源。文件名、路径或字段不一致时按含义与频率映射本地表。前序任务按已有定义自包含重算。先输出所用表名、实际区间、筛选前后行数与唯一标的数，再报告估计。未提供原始子样本时明确结果仅对应本地替代样本，不声称完全复现。缺失字段不可编造，独立可算的指标照常完成。
2. 区分数据样本期和评价期。只给定样本期时主结果在样本内形成特征、持有并评价，保留预热期空值。另给评价期时先用可用历史构造滞后和滚动指标，再截取评价期。预测 t 期只用 t 之前已知信息，区分日历月与上个有效观测。财报用实际公告日，缺失且题意允许时才用保守披露截止日近似并说明。累计利润表先按年内差分取单季。
3. 按题干原始键分组，保留代码的前导零，不自行合并类别。年限按周年计算。每期对指定股票池独立分箱，核对组数、排序方向、权重与持有期。市值加权通常用 t-1 月末市值。异象检验优先从个股特征构造分位组合，未指定组数可用十分位并明示。避免把解释因子同时当作被解释组合。区分复利、算术均值和多空差。
4. 统一单位和推断口径。CSMAR 的 TRD_Nrrate 百分数除以 100，ff3 的 rf 和收益率小数直接用，千元市值转元乘 1000。样本标准差默认 ddof=1。核对有效样本量、标准误、自由度及显著性。脚本中校验主键、时间对齐和统计量，并输出必要的核验结果。"""

def save(path,obj):
    path.write_text(json.dumps(obj,ensure_ascii=False,indent=2,allow_nan=False),encoding="utf8")

def read(name):
    if name not in GUIDES:
        raise ValueError("请从工作指引目录选择")
    guide = (SKILLS/name/"SKILL.md").read_text(encoding="utf8")
    if name == "research-code":
        guide = LOCAL_CODE_GUIDE + "\n" + guide.replace(
            "需要计算时可组合已有统计工具或调用 run_python。", "需要计算时按上述数据来源选择工具。")
    return guide


def _ref_dir():
    return SKILLS/"financial-econometrics-expert"/"references"


def mechanism_library() -> dict:
    import yaml

    p = _ref_dir()/"mechanism-library.yaml"
    return yaml.safe_load(p.read_text(encoding="utf8")) if p.is_file() else {}


def bibliography() -> dict:
    import yaml

    p = _ref_dir()/"bibliography.yaml"
    return yaml.safe_load(p.read_text(encoding="utf8")) if p.is_file() else {}


def reference_digest() -> str:
    """Compact rendering of the mechanism library and bibliography for the prompt."""
    mech, bib = mechanism_library(), bibliography()
    if not mech and not bib:
        return ""
    L = ["【机制库与文献锚点（第 2 节至少 4 条渠道，含 ≥1 条反向符号、≥1 条机械效应；文献只能引用下列 key）】"]
    for t in mech.get("topics", []):
        L.append(f"■ {t.get('name')}（{t.get('id')}）｜估计量提示：{t.get('estimand_hint', '')}")
        if t.get("scale_prior"):
            L.append(f"  量级先验：{t['scale_prior'].strip()}")
        for c in t.get("channels", []):
            refs = ("；refs=" + ",".join(c["refs"])) if c.get("refs") else ""
            L.append(f"  - {c.get('name')}：{c.get('mechanism')}｜spread {c.get('sign_spread', '?')}，"
                     f"impact {c.get('sign_impact', '?')}，volume {c.get('sign_volume', '?')}，时点 {c.get('timing', '?')}{refs}")
        for f in t.get("falsification", []) or []:
            L.append(f"  证伪：{f}")
    if bib.get("bibliography"):
        L.append("【文献 key】" + "；".join(
            f"{b['key']} = {b['authors']} ({b['year']}), {b['venue']}" for b in bib["bibliography"]))
    if bib.get("historical_analogues"):
        L.append("【历史镜像（第 0 节只能从这里取，每条附 source）】")
        for a in bib["historical_analogues"]:
            L.append(f"  - {a['key']}：{a['name']}（{a['period']}）相似：{a['similarity']}；差异：{a['difference']}；来源：{a['source']}")
    return "\n".join(L)


def prepare(question,folder,mode="daily"):
    required=["research-plan","research-code","explain-evidence",
              "check-identification","devils-advocate","challenge"]
    if mode in ("expert","deep"):
        required.append("financial-econometrics-expert")
    docs={name:read(name) for name in required if (SKILLS/name/"SKILL.md").is_file()}
    if mode == "expert":
        digest = reference_digest()
        if digest:
            docs["references:mechanism-library"] = digest
    save(folder/"skills.json",docs)
    return docs

def execute(tb,series,code,objective,check):
    from .tools import Series
    if not isinstance(series,list) or len(series)>10 or len(set(series))!=len(series):
        raise ValueError("每次最多10个不同序列")
    if not all(isinstance(v,str) and 0<len(v.strip())<=800 for v in (objective,check)):
        raise ValueError("需要简明记录研究目标和核查方案")
    source=[tb._get(h) for h in series]
    payload={s.handle:{"date":s.frame.date.astype(str).tolist(),"value":s.frame.value.astype(float).tolist(),
                       "unit":s.unit,"name":s.name,"source":s.source} for s in source}
    folder=tb.run_dir/f"analysis_{tb._n+1}"
    folder.mkdir(exist_ok=True)
    save(folder/"plan.json",dict(objective=objective,check=check,series=series))
    save(folder/"data.json",payload)
    (folder/"analysis.py.txt").write_text(code,encoding="utf8")
    try:
        result=evaluate(code,payload)
        if evaluate(code,payload)!=result:
            raise ValueError("复跑不一致，涉及随机过程时固定随机种子")
        curves=result.get("curves",{})
        if not isinstance(curves,dict) or len(curves)>6:
            raise ValueError("curves 应为至多六条序列的字典")
        prepared=[]
        for key,curve in curves.items():
            if not isinstance(key,str) or not 0<len(key)<=60 or not isinstance(curve,dict):
                raise ValueError("每条派生曲线须有短名称和 date、value、unit")
            dates,values=curve["date"],curve["value"]
            if not isinstance(dates,list) or not isinstance(values,list) or not 1<=len(dates)==len(values)<=20000:
                raise ValueError("日期和数值需要等长非空列表，最多20000行")
            days=pd.to_datetime(dates,format="%Y-%m-%d",errors="raise")
            vals=np.array(values,dtype=float)
            unit=curve["unit"]
            if (vals.ndim!=1 or not np.isfinite(vals).all() or days.hasnans or not days.is_unique or
                not days.is_monotonic_increasing or not isinstance(unit,str) or len(unit)>40):
                raise ValueError("检查曲线日期顺序、重复、单位和非有限数值")
            freq=curve.get("frequency","daily")
            if freq not in ("daily","monthly","quarterly","annual","event"):
                raise ValueError("不支持该频率")
            df=pd.DataFrame({"date":days.strftime("%Y-%m-%d"),"value":vals})
            prepared.append(Series("",key,unit,freq,folder.name,df))
        save(folder/"result.json",result)
        shutil.copyfile(Path(__file__).with_name("replay.py"),folder/"replay.py")
        save(folder/"manifest.json",{n:digest(folder/n) for n in ["analysis.py.txt","data.json","result.json"]})
        outputs={s.name:tb._new_handle(s) for s in prepared}
        return dict(metrics=result["metrics"],outputs=outputs,analysis=folder.name,
                    replay="两次结果一致，仍需检查方法和数据口径")
    except Exception as exc:
        reason=f"{type(exc).__name__}: {str(exc)[:700]}"
        save(folder/"failure.json",dict(reason=reason))
        from .tools import ToolError
        raise ToolError(reason) from exc
