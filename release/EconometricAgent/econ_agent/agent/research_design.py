"""Bounded bilingual literature search and auditable method routing."""

import asyncio
import re
from . import literature
from .ima import credentials

# query pair, candidate model, evidence cues, check before interpreting the output
METHODS = {
    "attribution": (
        "市场模型",
        "market model",
        "带截距的市场模型",
        r"市场模型|市场因子|异常收益|market model|abnormal returns?|factor model|CAPM",
        "检查估计窗和行业基准，残差不能直接归给新闻。",
    ),
    "did": (
        "事件研究",
        "event study",
        "事件研究与对照组 DID 诊断",
        r"双重差分|事件研究|平行趋势|\bDID\b|event stud|difference.in.differences|parallel trends",
        "核实首次公开时间、处理前趋势、共同冲击和对照组是否受影响。",
    ),
    "forecast": (
        "波动率预测",
        "volatility forecasting",
        "历史波动率、EWMA、GARCH 与 HAR 的样本外比较",
        r"波动率预测|GARCH|EWMA|HAR.RV|volatility forecast|QLIKE",
        "仅使用预测时已有的数据，主排序采用样本外 QLIKE。",
    ),
    "var": (
        "向量自回归",
        "vector autoregression",
        "VAR 与递归识别的脉冲响应",
        r"向量自回归|脉冲响应|格兰杰|vector autoregress|impulse response|\bS?VAR\b",
        "检查系统稳定性与变量排序。预测先后不能单独识别结构因果。",
    ),
    "describe": (
        "滚动波动率",
        "realized volatility",
        "滚动波动率与回撤统计",
        r"波动率|回撤|volatility|drawdown",
        "比较相同频率、年化和复权口径的窗口。",
    ),
}
CUES = [
    ("平行趋势", r"平行趋势|parallel trends"),
    ("无预期", r"无预期|no anticipation"),
    ("同期干扰", r"同期事件|混杂事件|confounding event"),
    ("行业基准", r"行业指数|行业因子|行业基准|industry (index|factor|benchmark)"),
    ("样本外", r"样本外|out.of.sample|QLIKE"),
    ("平稳性", r"平稳性|stationarity|unit root"),
    ("变量排序", r"变量排序|Cholesky|ordering"),
    ("分期处理", r"分期实施|交错实施|多期双重差分|staggered adoption"),
]


def strategy(tasks, message):
    queries = {}
    for task in tasks:
        if task not in METHODS:
            continue
        pair = METHODS[task][:2]
        if task == "did" and re.search("双重差分|平行趋势|DID", message, re.I):
            pair = ("双重差分", "difference-in-differences")
        if task == "did" and re.search("分期|交错|staggered", message, re.I):
            pair = ("多期双重差分", "staggered adoption")
        queries[task] = pair
    return queries


def extract(task, hits):
    """Surface verbatim context. A mention is never a verification of assumptions."""
    matches = []
    seen = set()
    for item in hits:
        title = item["title"].strip()
        snippet = re.sub(r"</?(?:em|mark|b)>", "", item["snippet"], flags=re.I).strip()
        if not title or title.casefold() in seen:
            continue
        if not re.search(METHODS[task][3], title + " " + snippet, re.I):
            continue
        seen.add(title.casefold())
        cues = [name for name, pattern in CUES if re.search(pattern, snippet, re.I)]
        matches.append(
            {
                "_media": item.get("_media"),
                "title": title,
                "snippet": snippet,
                "cues": cues,
            }
        )
    return matches[:3]


async def retrieve(tasks, message, options):
    pairs = strategy(tasks, message)
    jobs = []
    for task, (zh, en) in pairs.items():
        for src in options["sources"]:
            if src in ("cn", "en"):
                jobs.append((task, src, zh if src == "cn" else en))
    # Sector searches use a fixed vocabulary, never the raw prompt or chat history.
    for src in options["sources"]:
        if src not in ("semi", "bank"):
            continue
        topic = next(
            (
                pair
                for token, pair in [
                    ("中际旭创", ("中际旭创", "InnoLight")),
                    ("光模块", ("光模块", "optical transceiver")),
                    ("半导体", ("半导体", "semiconductor")),
                    ("算力", ("算力", "AI infrastructure")),
                ]
                if token in message
            ),
            None,
        )
        if not topic and pairs:
            topic = next(iter(pairs.values()))
        if topic:
            jobs.append(("background", src, topic[src == "semi"]))

    async def one(task, src, term):
        try:
            row = await asyncio.wait_for(literature.lookup(src, term), timeout=38)
            matches = (
                extract(task, row.get("hits", []))
                if task != "background"
                else row.get("hits", [])[:2]
            )
            status = row["status"]
            if row.get("hits") and not matches:
                status = "有命中，未发现匹配方法的片段或标题"
            return dict(
                task=task,
                source=row["source"],
                query=term,
                status=status,
                items=matches,
                failed="hits" not in row,
            )
        except Exception:
            return dict(
                task=task,
                source=literature.SOURCES[src],
                query=term,
                status="检索中断或超时",
                items=[],
                failed=True,
            )

    token = credentials.set((options["client"], options["key"]))
    try:
        return await asyncio.gather(*(one(*job) for job in jobs))
    finally:
        credentials.reset(token)


def choose(tasks, rows):
    decisions = []
    for task in tasks:
        if task not in METHODS:
            continue
        refs = [
            f"{i + 1}.{j + 1}"
            for i, row in enumerate(rows)
            if row["task"] == task
            for j, _ in enumerate(row["items"])
        ]
        cues = sorted(
            {
                c
                for row in rows
                if row["task"] == task
                for hit in row["items"]
                for c in hit["cues"]
            }
        )
        decisions.append(
            {
                "task": task,
                "method": METHODS[task][2],
                "check": METHODS[task][4],
                "refs": refs,
                "cues": cues,
            }
        )
    return decisions


def diagnose(decisions, ext, rob, paused):
    output = []
    for d in decisions:
        task = d["task"]
        res = ext.get(task)
        if paused:
            note = "本次分析暂停，不引用历史模型结果。"
        elif task == "attribution":
            specs = rob.get("specs", [])
            key = "market+industry" if "行业基准" in d["cues"] else "market"
            ok = [s for s in specs if s["status"] == "ok" and s["benchmark"] == key]
            if key == "market+industry":
                note = (
                    "已对照市场与行业双因子设定，请检查行业指数成分重叠。"
                    if ok
                    else "行业检验不可用，未验证行业冲击。"
                )
            else:
                note = (
                    "已检查市场模型的替代设定。" if ok else "本轮无可核对的替代设定。"
                )
            if rob.get("comparison"):
                note += rob["comparison"]
            if rob.get("reversals"):
                note += " 部分设定下方向或显著性有变化。"
        elif not res:
            note = "本轮未取得该模型的有效输出。"
        elif task == "forecast":
            note = "按样本外 QLIKE 选择 " + str(res["best_model_by_qlike"]) + "。"
            if "样本外" in d["cues"]:
                alt = min(
                    res["metrics"], key=lambda m: res["metrics"][m]["oos_rmse_var"]
                )
                note += " 改用方差 RMSE 时最优为 " + alt + "。"
        elif task == "did":
            note = res["identification_verdict_cn"]
            if "平行趋势" in d["cues"]:
                passed = (res.get("did") or {}).get("parallel_trends_pass")
                note += (
                    " 事前检验未拒绝平行趋势，仍需经济机制支持。"
                    if passed
                    else " 事前趋势未通过或无法检验。"
                )
            if "分期处理" in d["cues"]:
                note += " 当前单事件模型不能估计分期政策效应。"
        elif task == "var":
            note = (
                "VAR 稳定性检查通过。"
                if res["stable"]
                else "系统不稳定，不宜解释长期响应。"
            )
            if "变量排序" in d["cues"]:
                note += " 未验证替代排序下的响应。"
        else:
            note = (
                "已对照相邻窗口。"
                if res.get("vol_20d_vs_prior_20d_ratio") is not None
                else "历史样本不足以比较相邻窗口。"
            )
        output.append({**d, "assessment": note})
    return output


def compare_industry(sample, event_date, window=120):
    """Expanding 20-day backtest, same pre-event observations for both models."""
    import numpy as np
    import pandas as pd

    cols = ["stock_return", "market_return", "industry_return"]
    if not set(cols).issubset(sample):
        return "缺少行业收益，未比较两种模型。"
    f = sample.loc[
        (sample["sample_role"] == "fit")
        & (pd.to_datetime(sample["end_date"]) < pd.Timestamp(event_date))
    ].sort_values("end_date")
    f = f[cols].tail(int(window)).replace([np.inf, -np.inf], np.nan).dropna()
    if len(f) < 80:
        return "事件日前不足 80 个共同有效观测，未比较两种模型。"
    y = f.stock_return.to_numpy(float)
    X = np.column_stack([np.ones(len(y)), f.market_return, f.industry_return])
    scores = []
    for width in (2, 3):
        errors = []
        for i in range(len(y) - 20, len(y)):
            coef, _, rank, _ = np.linalg.lstsq(X[:i, :width], y[:i], rcond=None)
            if rank != width:
                return "解释变量共线，无法比较行业模型。"
            errors.append(y[i] - X[i, :width] @ coef)
        scores.append(np.sqrt(np.mean(np.square(errors))) * 10000)
    a, b = scores
    if not np.isfinite(scores).all():
        return "比较出现非有限值，不作排序。"
    choice = (
        "两者接近，保留市场模型"
        if abs(a - b) < 0.01
        else ("优先参考市场加行业模型" if b < a else "优先参考市场模型")
    )
    return f"使用事件日前 {len(y)} 个共同观测，最后 20 期逐期扩窗拟合，当期因子解释误差 RMSE 为市场 {a:.2f}、市场加行业 {b:.2f} 个基点。{choice}。这是探索性拟合比较，未替换主模型，也不识别因果。"
