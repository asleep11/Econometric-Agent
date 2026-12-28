"""Bounded question -> fixed public adapters -> local CSV archive. No LLM execution."""
import asyncio
import datetime as dt
import hashlib
import inspect
from ..symbols import STOCKS, INDICES, find_ashare_mentions
import json
import os
import re
import uuid
import zipfile
from pathlib import Path

import numpy as np
import pandas as pd

from .catalog import BY_KEY, PROVINCES, short_name
from .hub import fetch_variable
from .fetchers import _ak

LABELS = {"balance":"资产负债表", "income":"利润表", "cash":"现金流量表",
          "price":"前复权行情与因子", "local":"地方政府债发行", "lgfv":"城投候选企业债",
          "bond":"交易所债券日线"}
RULES = {
    "cn_new_loans":"化债|信贷|新增贷款|融资约束|融资行为",
    "lpr_1y":"LPR|贷款利率|化债|融资成本|融资约束|融资行为",
    "cgb_10y":"十年期国债|10年期国债收益|国债收益率|城投债",
    "cn_m2_yoy":"M2|货币供应", "cn_cpi_yoy":"CPI|物价|通胀", "cn_ppi_yoy":"PPI",
    "cn_pmi":"PMI|采购经理", "shibor_3m":"shibor|同业拆借",
    "csi300":"沪深300|沪深三百", "crude_sc":"原油|油价|SC0", "rebar":"螺纹钢|RB0",
    "copper":"沪铜|CU0", "gold_au":"沪金|黄金期货|AU0", "iron_ore":"铁矿石|I0(?![0-9])",
    "pta":"PTA|TA0", "tl_futures":"30年期国债期货|TL0", "t_futures":"10年期国债期货|(?<![A-Z])T0",
    "ust_10y":"美债|美国国债", "fed_funds_upper":"联邦基金|美联储", "usdcnh":"离岸人民币|USDCNH"
}
INDEX = {"中证500":"sh000905","中证1000":"sh000852","上证指数":"sh000001"}
FUT = {"沪深300股指期货":"IF0","中证500股指期货":"IC0","中证1000股指期货":"IM0","上证50股指期货":"IH0"}


def plan(q, today=None):
    today=today or dt.date.today()
    years=re.findall(r"(?<![0-9])((?:19|20)[0-9]{2})(?![0-9])",q)
    dates=re.findall(r"(?<![0-9])(?:19|20)\d\d[-/]\d{1,2}[-/]\d{1,2}(?![0-9])",q)
    if dates:
        parsed=[dt.date.fromisoformat("-".join(x.zfill(2) for x in d.replace("/","-").split("-"))) for d in dates]
        if len(parsed)==1 and not re.search("以来|至今|之后|以后",q) and 0<=(today-parsed[0]).days<120:
            start,end=parsed[0]-dt.timedelta(days=540),today
        else:
            start,end=parsed[0],parsed[-1] if len(parsed)>1 else today
    elif years:
        start,end=dt.date(int(years[0]),1,1),dt.date(int(years[-1]),12,31)
        if len(years)==1 and re.search("以来|至今|至今为止",q):
            end=today
    else:
        n=re.search(r"近(\d{1,2})年",q)
        start,end=dt.date(today.year-(int(n[1]) if n else 3),1,1),today
    end=min(end,today)
    if start>end or end.year-start.year>20:
        raise ValueError("日期倒置、超出今天或跨度超过 20 年")
    jobs,notes=[],[]
    def add(k,arg=""):
        if (k,arg) not in jobs:
            jobs.append((k,arg))
    regions=[x for x in PROVINCES if short_name(x) in q]
    bonds=re.findall(r"(?:债券|城投债|债码)\s*[:：]?\s*((?:sh|sz)\d{6})(?!\d)",q,re.I)
    for code in bonds:
        add("bond",code.lower())
    codes=list(dict.fromkeys(re.findall(r"(?<!\d)(?:[036]\d{5})(?!\d)",q)))
    codes=[c for c in codes if c not in [b[2:] for b in bonds]]
    for ticker in INDICES:
        if ticker.lower() in q.lower() and ticker[:6] in codes:
            codes.remove(ticker[:6])
            add("index",ticker[-2:].lower()+ticker[:6])
    for ticker,meta in STOCKS.items():
        if meta["name"] in q and ticker[:6] not in codes:
            codes.append(ticker[:6])
    for inst,_nm in find_ashare_mentions(q,max_hits=5):
        if inst[:6] not in codes and inst[:1] in ("0","3","6"):
            codes.append(inst[:6])
    financial=re.search("财报|报表|资产|负债|现金流|利润|净利|营业收入|融资|杠杆|借款|偿债",q)
    for code in codes[:5]:
        if financial:
            for k in ("balance","income","cash"):
                add(k,code)
        if not financial or re.search("动量|股价|行情|波动|因子|收益率|回测|换手",q):
            add("price",code)
    if len(codes)>5:
        notes.append("本次仅处理前 5 个股票代码。")
    if not codes and (financial or re.search("股票|股价|因子|动量|国企|国有企业",q)):
        notes.append("企业层数据需要沪深 A 股六位代码。未自动构建国企样本或判定平台身份。")
    if re.search("化债|地方债|地方政府债|专项债|再融资债|置换债",q):
        add("local")
        notes.append("地方债按发行起始日保留分市场记录，同券可能跨市场重复。发行额不能直接加总或当作化债规模。")
    if re.search("城投|融资平台|地方平台|LGFV|化债",q,re.I):
        add("lgfv")
        notes.append("城投候选按企业债名称筛选，采用公告日期、万元口径，需核对发行人及平台身份。未覆盖全部城投债。")
    if "GDP" in q.upper() and not regions and not re.search("美国|日本|欧元区|英国",q):
        add("cn_gdp_yoy")
    for r in regions[:4]:
        if re.search("GDP|生产总值|经济增长|化债|地方债|城投|区域",q,re.I):
            add("region_gdp",r)
        if re.search("财政|预算|化债|地方债|城投|区域",q):
            add("region_fiscal_rev",r)
        if "人口" in q:
            add("region_population",r)
    if len(regions)>4:
        notes.append("分省宏观序列只取前 4 个匹配省份。")
    for name,symbol in INDEX.items():
        if name in q:
            add("index",symbol)
    for name,symbol in FUT.items():
        if name in q or name.replace("股指","") in q or re.search(r"(?<![A-Z])"+symbol+r"(?!\d)",q,re.I):
            add("future",symbol)
    for key,pattern in RULES.items():
        if re.search(pattern,q,re.I):
            add(key)
    if len(jobs)>24:
        notes.append("超过 24 项，已截取前 24 项，可分批运行。")
    if any(k in ("local","lgfv") for k,_ in jobs) and regions:
        notes.append("债券文件保留全国记录。地方债中的地区名只按券名识别，企业债未做属地推断。")
    if any(k=="balance" for k,_ in jobs):
        notes.append("报表按报告期筛选。实证使用前核对公告日和修订记录。资产负债率为负债合计除以正的资产总计。")
    if any(k=="price" for k,_ in jobs):
        notes.append("动量为过去 20、60 个交易记录的价格变化率，波动率按 20 期日收益样本标准差乘 √252。窗口不足留空，前复权价格不保证历史时点可得。")
    if any(k=="future" or k in BY_KEY and BY_KEY[k].category=="futures" for k,_ in jobs):
        notes.append("期货为连续合约报价，未扣换月跳点和交易成本。")
    return str(start),str(end),jobs[:24],notes


class Gap(Exception):
    pass


def dated(frame,col,start,end):
    f=frame.copy()
    f["date"]=pd.to_datetime(f[col].astype(str).str.replace(r"\.0$","",regex=True),errors="coerce").dt.strftime("%Y-%m-%d")
    return f[f.date.between(start,end)].sort_values("date").reset_index(drop=True)


def factors(frame):
    f=frame.copy().sort_values("date")
    if f.date.duplicated().any():
        raise Gap("行情日期重复")
    price=pd.to_numeric(f.close,errors="coerce")
    if not (np.isfinite(price)&(price>0)).all():
        raise Gap("收盘价缺失或非正")
    f["return_1d"]=price.pct_change(fill_method=None)
    f["momentum_20"]=price/price.shift(20)-1
    f["momentum_60"]=price/price.shift(60)-1
    f["volatility_20_ann"]=f.return_1d.rolling(20).std()*np.sqrt(252)
    return f


def pull(job,start,end):
    k,arg=job
    if k in BY_KEY:
        result=fetch_variable(k,start,end,region=arg or None)
        if not result.ok:
            raise Gap("来源不可用或区间覆盖不足")
        f=dated(result.frame,"date",start,end)
        f["value"]=pd.to_numeric(f.value,errors="coerce")
        f=f[np.isfinite(f.value)]
        return f,result.source,result.unit+" / "+("annual" if "世界银行年度" in result.source else result.frequency)
    ak=_ak()
    a,b=start.replace("-",""),end.replace("-","")
    if k in ("balance","cash","income"):
        ticker=("sh" if arg.startswith("6") else "sz")+arg
        fn=ak.stock_financial_report_sina
        f=fn(symbol=ticker,indicator=LABELS[k]) if "indicator" in inspect.signature(fn).parameters else fn(stock=ticker,symbol=LABELS[k])
        d=next((c for c in ("报告日","报表日期","报告日期","报告期") if c in f),None)
        if not d:
            raise Gap("未识别报告期")
        f=dated(f,d,start,end)
        f["ticker"]=ticker
        if k=="balance" and {"负债合计","资产总计"}<=set(f):
            assets=pd.to_numeric(f["资产总计"],errors="coerce")
            f["debt_asset_ratio"]=pd.to_numeric(f["负债合计"],errors="coerce")/assets.where(assets>0)
        if not any(pd.to_numeric(f[col],errors="coerce").notna().any() for col in f if col not in (d,"date","ticker","公告日期","是否审计","类型","数据源","更新日期")):
            raise Gap("未取得可用报表数值")
        return f,"新浪财经三大报表","报告期末，原表单位，流量可能为年内累计"
    if k=="price":
        for fn,source,ticker in [
            ("stock_zh_a_hist_em","东方财富",arg),("stock_zh_a_hist","东方财富",arg),
            ("stock_zh_a_hist_sina","新浪",("sh" if arg.startswith("6") else "sz")+arg),
            ("stock_zh_a_daily","新浪",("sh" if arg.startswith("6") else "sz")+arg),
        ]:
            if not hasattr(ak,fn):
                continue
            try:
                f=getattr(ak,fn)(symbol=ticker,start_date=a,end_date=b,adjust="qfq")
                f=f.rename(columns={"日期":"date","收盘":"close"})
                f=dated(f,"date",start,end)
                if f.empty:
                    continue
                f["ticker"]=arg
                return factors(f),source+" "+fn,"前复权元，收益与因子为小数"
            except Exception:
                continue
        raise Gap("东方财富和新浪日线均未取得可用行情")
    if k in ("local","lgfv"):
        local=k=="local"
        fn=ak.bond_local_government_issue_cninfo if local else ak.bond_corporate_issue_cninfo
        chunks=[]
        for year in range(int(a[:4]),int(b[:4])+1):
            raw=fn(start_date=max(a,str(year)+"0101"),end_date=min(b,str(year)+"1231"))
            if raw is None:
                raise Gap("部分年份无响应")
            if not raw.empty:
                chunks.append(raw)
        if not chunks:
            raise Gap("区间无记录")
        f=pd.concat(chunks,ignore_index=True).drop_duplicates()
        f=dated(f,"发行起始日" if local else "公告日期",start,end)
        if local:
            f["券名含地区"]=f["债券名称"].astype(str).str.extract("("+"|".join(map(short_name,PROVINCES))+")",expand=False)
        else:
            f=f[f["债券名称"].astype(str).str.contains("城投|城市建设投资|城市投资|城乡建设投资|城市发展投资|交通投资|城市建设开发")]
        return f,"巨潮资讯 "+fn.__name__,"实际发行总量按亿元" if local else "实际发行总量按万元，仅候选"
    if k=="bond":
        return dated(ak.bond_zh_hs_daily_sina(symbol=arg),"date",start,end),"新浪沪深债券","交易报价，未验证城投分类"
    if k=="future":
        return dated(ak.futures_main_sina(symbol=arg,start_date=a,end_date=b),"日期",start,end),"新浪股指期货连续","点"
    if k=="index":
        from .fetchers import index_daily
        return dated(index_daily(start,end,arg),"date",start,end),"新浪指数日线","点"
    raise Gap("无此接口")


def safe_csv(f):
    out=f.copy()
    for c in out.select_dtypes(include=["object","string"]):
        out[c]=out[c].map(lambda x: "'"+x if isinstance(x,str) and re.match(r"\s*[=+@-]",x) and not re.fullmatch(r"[+-]?[0-9.]+",x) else x)
    return out.to_csv(index=False).encode("utf-8-sig")


def label(job):
    k,arg=job
    return (BY_KEY[k].name if k in BY_KEY else LABELS.get(k,{"future":"股指期货","index":"指数"}.get(k,k)))+" "+arg


async def collect(q,root,stage,*,pilot_result=None):
    if os.environ.get("ECON_AGENT_NO_NETWORK") or re.search("不(?:要)?联网|别联网|勿联网|离线|禁止联网|offline|不取数|不要取数",q,re.I):
        return "已按离线要求跳过数据接口。",""
    try:
        start,end,jobs,notes=plan(q)
    except ValueError:
        return "请核对日期，建议使用 2020-2025 或完整起止日期，最多跨 20 年。",""
    if pilot_result is not None:
        from . import pilot
        try:
            spec=pilot.select(q,jobs)
        except pilot.Stop:
            spec=None
        if spec:
            for job in spec.jobs:
                if job not in jobs:
                    jobs.insert(0,job)
            jobs=jobs[:24]
            if spec.kind in ("debt","loans","balance") and not re.search(r"(?<!\d)(?:19|20)\d{2}(?!\d)|近.{1,3}年|去年|今年|上年|过去|最近",q):
                start=str(dt.date.today().year-8)+"-01-01"
                notes.append("未指定年份，低频回归默认从八年前的元旦取数。")
    if not jobs:
        return "没有匹配到数据接口。可补充六位股票代码、省份和指标名，或具体期货品种。"+"".join(notes),""
    stage("data","running",f"核查 {len(jobs)} 项数据，{start} 至 {end}")
    sem=asyncio.Semaphore(3)
    files={}
    async def one(job):
        name=label(job).strip()
        try:
            async with sem:
                frame,source,unit=await asyncio.wait_for(asyncio.to_thread(pull,job,start,end),40)
            if frame.empty:
                raise Gap("所选区间无有效记录")
            key="_".join(filter(None,job))+".csv"
            buf=safe_csv(frame)
            files[key]=buf
            return dict(name=name,source=source,unit=unit,rows=len(frame),first=str(frame.date.min()),last=str(frame.date.max()),
                        file=key,sha256=hashlib.sha256(buf).hexdigest(),duplicate_dates=int(frame.date.duplicated().sum()))
        except Gap as exc:
            reason=str(exc)
        except (asyncio.TimeoutError,TimeoutError):
            reason="接口超时"
        except Exception as exc:
            reason="请安装或更新 AKShare" if "akshare unavailable" in str(exc) else "数据源请求或字段校验失败 "+type(exc).__name__
        return dict(name=name,error=reason)
    tasks=[asyncio.create_task(one(j)) for j in jobs]
    done,pending=await asyncio.wait(tasks,timeout=85)
    for t in pending:
        t.cancel()
    rows=[t.result() if t in done else dict(name=label(j),error="超过本轮取数时限") for t,j in zip(tasks,jobs)]
    stage("data","done" if len(files)==len(jobs) else "warning",f"取得 {len(files)}/{len(jobs)} 项")
    lines=[f"请求区间 {start} 至 {end}，成功 {len(files)}/{len(jobs)} 项。行数按原表统计，首末日期不保证中间连续。"]
    for r in rows:
        lines.append("- "+r["name"]+" · "+(r.get("error") or f"{r['source']}，{r['rows']} 行，{r['first']} 至 {r['last']}，{r['unit']}"))
    lines.extend(notes)
    rid=""
    has_raw=bool(files)
    if pilot_result is not None:
        stage("pilot","running","对齐样本，检查变动并估计预设模型")
        try:
            report,extra,estimated=await asyncio.to_thread(pilot.run,q,files,(start,end))
            files.update(extra)
        except Exception:
            report,estimated="未估计。初步回归模块异常，请检查分表字段及本地统计组件。",False
        pilot_result.update(report=report,estimated=estimated)
        stage("pilot","done" if estimated else "warning","初步回归及敏感性检查完成" if estimated else report.split("\n")[0][:160])
    if has_raw:
        folder=Path(root)/"hub_runs"/"public_data"
        try:
            folder.mkdir(parents=True,exist_ok=True)
            token=uuid.uuid4().hex
            with zipfile.ZipFile(folder/(token+".zip"),"x",compression=zipfile.ZIP_DEFLATED) as z:
                for name,data in files.items():
                    z.writestr(name,data)
                z.writestr("manifest.json",json.dumps(dict(start=start,end=end,utc=dt.datetime.now(dt.timezone.utc).isoformat(),results=rows,notes=notes),ensure_ascii=False,indent=2))
            rid=token
        except OSError:
            lines.append("本地写入失败，未生成数据包。")
    return "\n".join(lines),rid
