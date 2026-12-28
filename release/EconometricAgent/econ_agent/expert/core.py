"""Deterministic expert pipeline. Data never leaves this machine.

hub_runs/expert_<id>/  data.parquet  design.json  audit.json  results.json  report.md
"""
from __future__ import annotations

import datetime as dt
import hashlib
import io
import json
import re
import uuid
from pathlib import Path

import numpy as np
import pandas as pd
from scipy import stats

from .. import panel

MIN_CLUSTERS = 30      # fewer: cluster-robust inference is unreliable, so no causal grade
MAX_DROP = 0.2         # share of units that may be dropped to balance a DID panel
PRE_PERIODS = 4
WEAK_IV_F = 10.0       # first-stage cluster-robust F below this: the instrument is weak
GRADE_WORDS = {
    "A": "因果：在所述识别假设下，处理使结果变化",
    "B": "关联：识别不充分，只能说两者相关",
    "C": "描述：样本中观察到",
    "D": "暂停：数据不足，不出估计",
}


class GateError(Exception):
    pass


def _save(path: Path, obj) -> None:
    path.write_text(json.dumps(obj, ensure_ascii=False, indent=2, default=str), encoding="utf-8")


def _jsonable(obj):
    """numpy scalars -> Python builtins, so the result serialises as JSON for the API response."""
    if isinstance(obj, dict):
        return {k: _jsonable(v) for k, v in obj.items()}
    if isinstance(obj, (list, tuple)):
        return [_jsonable(v) for v in obj]
    if isinstance(obj, np.bool_):
        return bool(obj)
    if isinstance(obj, np.integer):
        return int(obj)
    if isinstance(obj, np.floating):
        return float(obj)
    return obj


def _load(path: Path):
    return json.loads(path.read_text(encoding="utf-8"))


def folder(root: Path, project_id: str) -> Path:
    if not re.fullmatch(r"expert_[0-9]{8}_[0-9a-f]{12}", str(project_id)):
        raise GateError("项目编号无效")
    path = Path(root) / "hub_runs" / project_id
    if not (path / "design.json").is_file():
        raise GateError("找不到该项目")
    return path


def read_table(raw: bytes, filename: str) -> pd.DataFrame:
    suffix = Path(filename).suffix.lower()
    readers = {".csv": lambda b: pd.read_csv(b, encoding="utf-8-sig"), ".dta": pd.read_stata,
               ".parquet": pd.read_parquet}
    if suffix not in readers:
        raise GateError("只支持 CSV（UTF-8）、Stata .dta 和 Parquet")
    try:
        return readers[suffix](io.BytesIO(raw))
    except Exception as exc:  # noqa: BLE001
        raise GateError(f"读取数据失败（{type(exc).__name__}）") from None


# ---- gate 1: the design ------------------------------------------------------

METHODS = ("did", "fe", "iv", "rdd", "scm")
METHOD_NAMES = {"did": "交错双重差分", "fe": "双向固定效应", "iv": "工具变量两阶段最小二乘",
                "rdd": "断点回归", "scm": "合成控制"}


def _cols(design: dict, key: str) -> list[str]:
    return [str(x).strip() for x in design.get(key) or [] if str(x).strip()]


def normalise(design: dict, columns) -> dict:
    method = design.get("method")
    if method not in METHODS:
        raise GateError("当前支持 " + "、".join(f"{m}（{METHOD_NAMES[m]}）" for m in METHODS))
    out = {"method": method, "question": str(design.get("question") or "").strip()[:2000]}
    if not out["question"]:
        raise GateError("请写明研究问题")
    names = ["unit", "time", "outcome"] + (["first_treat"] if method == "did" else [])
    for key in names:
        out[key] = str(design.get(key) or "").strip()
    out["cluster"] = str(design.get("cluster") or out["unit"]).strip()
    if not out["cluster"]:
        raise GateError("请指明聚类列。IV 和断点回归可以用横截面数据，但标准误仍需按某个层级聚类。")
    used = [out[k] for k in names]
    if method == "did":
        out["horizon"] = int(design.get("horizon", 2))
        if not 0 <= out["horizon"] <= 10:
            raise GateError("处理后观察期应为 0 至 10")
        out["control_group"] = design.get("control_group") or "did_never"
        if out["control_group"] not in panel.METHODS:
            raise GateError("对照组设置无效")
    elif method == "fe":
        out["regressors"] = _cols(design, "regressors")
        out["controls"] = _cols(design, "controls")
        if not out["regressors"]:
            raise GateError("固定效应设计至少需要一个核心解释变量")
        used += out["regressors"] + out["controls"]
    elif method == "iv":
        # The unit/time columns are optional here: 2SLS does not absorb fixed effects.
        used = [out["outcome"]]
        out["endogenous"] = str(design.get("endogenous") or "").strip()
        out["instruments"] = _cols(design, "instruments")
        out["controls"] = _cols(design, "controls")
        out["exclusion"] = str(design.get("exclusion") or "").strip()[:1000]
        if not out["endogenous"]:
            raise GateError("工具变量设计需要指明哪个解释变量是内生的")
        if not out["instruments"]:
            raise GateError("工具变量设计至少需要一个工具变量")
        if not out["exclusion"]:
            raise GateError("工具变量设计必须写明排他性论证：工具变量为什么只通过内生解释变量影响结果。"
                             "这一条数据无法检验，不写就不能确认设计。")
        if len(set(out["instruments"])) != len(out["instruments"]):
            raise GateError("工具变量不能重复")
        if out["endogenous"] in out["instruments"]:
            raise GateError("内生解释变量不能同时充当自己的工具变量")
        used += [out["endogenous"]] + out["instruments"] + out["controls"]
    elif method == "rdd":
        used = [out["outcome"]]
        out["running"] = str(design.get("running") or "").strip()
        if not out["running"]:
            raise GateError("断点回归需要指明运行变量")
        try:
            out["cutoff"] = float(design.get("cutoff"))
        except (TypeError, ValueError):
            raise GateError("断点回归需要一个数值型的断点") from None
        out["treat_side"] = design.get("treat_side") or "above"
        if out["treat_side"] not in ("above", "below"):
            raise GateError("处理方向只能是 above（断点以上受处理）或 below（断点以下受处理）")
        out["controls"] = _cols(design, "controls")
        bw = design.get("bandwidth")
        try:
            out["bandwidth"] = float(bw) if bw not in (None, "", 0, "0") else None
        except (TypeError, ValueError):
            raise GateError("带宽必须是正数，留空则自动选择") from None
        if out["bandwidth"] is not None and out["bandwidth"] <= 0:
            raise GateError("带宽必须是正数，留空则自动选择")
        used += [out["running"]] + out["controls"]
    else:  # scm
        out["treated_unit"] = str(design.get("treated_unit") or "").strip()
        if not out["treated_unit"]:
            raise GateError("合成控制需要指明哪个单位接受了干预")
        try:
            out["intervention"] = float(design.get("intervention"))
        except (TypeError, ValueError):
            raise GateError("合成控制需要一个数值型的干预时点") from None
        used = [out["unit"], out["time"], out["outcome"]]
    missing = [c for c in used + [out["cluster"]] if c not in columns]
    if missing:
        raise GateError("数据里没有这些列：" + "、".join(dict.fromkeys(missing)))
    if len(set(used)) != len(used):
        raise GateError("同一列不能担任两个角色")
    return out


def assumptions(design: dict) -> list[str]:
    if design["method"] == "did":
        return ["平行趋势：没有处理时，处理组与对照组的结果会同步变化", "无预期：生效前主体不因预期而改变行为",
                "无溢出：处理不影响对照组", "处理一旦开始不撤销"]
    if design["method"] == "fe":
        return ["固定效应之外没有同时影响解释变量与结果的时变因素", "不存在反向因果"]
    from .methods import ASSUMPTIONS
    return list(ASSUMPTIONS[design["method"]])


# ---- gate 2: the data --------------------------------------------------------

def audit(frame: pd.DataFrame, design: dict) -> tuple[pd.DataFrame, dict]:
    unit, time = design["unit"], design["time"]
    method = design["method"]
    # IV and RDD have no unit/time key: a cross-section is a valid design for them, and the
    # columns may be absent from the file altogether.
    panel_keys = method in ("did", "fe", "scm")
    id_cols = [unit, time] if panel_keys else [c for c in (unit, time) if c in frame.columns]
    values = [design["outcome"], *design.get("regressors", []), *design.get("controls", [])]
    if method == "iv":
        values += [design["endogenous"], *design["instruments"]]
    if method == "rdd":
        values += [design["running"]]
    cols = list(dict.fromkeys([*id_cols, design["cluster"], *values] +
                              ([design["first_treat"]] if method == "did" else [])))
    df = frame[cols].copy()
    problems: list[str] = []
    notes: list[str] = []
    n_units = lambda: int(df[unit].nunique()) if unit in df.columns else 1
    attrition = [{"step": "原始行数", "rows": int(len(df)), "units": n_units()}]

    def record(step):
        attrition.append({"step": step, "rows": int(len(df)), "units": n_units()})

    keys = [unit, time, design["cluster"]] if panel_keys else [design["cluster"]]
    if df[keys].isna().any().any():
        problems.append("个体、时间或聚类列有缺失值" if panel_keys else "聚类列有缺失值")
        df = df.dropna(subset=keys)
    for c in ([time] if panel_keys else []) + values + ([design["first_treat"]] if method == "did" else []):
        converted = pd.to_numeric(df[c], errors="coerce")
        if (converted.isna() & df[c].notna()).any():
            problems.append(f"列 {c} 含非数值内容")
        df[c] = converted
    for c in (unit, design["cluster"]):
        if c in df.columns:
            df[c] = df[c].astype(str)
    if panel_keys:
        dup = int(df.duplicated([unit, time]).sum())
        if dup:
            problems.append(f"个体×时间主键重复 {dup} 行，请先核对合并过程")
    before = len(df)
    df = df.replace([np.inf, -np.inf], np.nan).dropna(subset=([time] if panel_keys else []) + values)
    if len(df) < before:
        notes.append(f"删除结果或解释变量缺失的 {before - len(df)} 行")
    record("删除缺失值")

    if method == "did" and not problems:
        ft = design["first_treat"]
        df[ft] = df[ft].fillna(0)
        if (df.groupby(unit)[ft].nunique() > 1).any():
            problems.append("同一个体的首次处理期前后不一致")
        elif (df[time] % 1 != 0).any() or (df[ft] % 1 != 0).any():
            problems.append("时间和首次处理期需为整数期次（未处理填 0）")
        else:
            periods = sorted(df[time].unique())
            always = df[(df[ft] > 0) & (df[ft] <= periods[0])][unit].unique()
            if len(always):
                df = df[~df[unit].isin(always)]
                notes.append(f"删除样本期开始前已处理的 {len(always)} 个个体")
                record("删除始终处理个体")
            total = df[unit].nunique()
            counts = df.groupby(unit)[time].nunique()
            short = counts[counts < len(periods)].index
            if len(short):
                df = df[~df[unit].isin(short)]
                share = len(short) / total
                notes.append(f"为平衡面板删除 {len(short)} 个个体（{share:.1%}），需考虑样本选择")
                record("平衡面板")
                if share > MAX_DROP:
                    problems.append(f"平衡面板需删除超过 {MAX_DROP:.0%} 的个体")
            if not ((df[ft] == 0).any() or design["control_group"] == "did_notyet"):
                problems.append("没有从未处理组，请改用尚未处理组作对照")
            if not (df[ft] > 0).any():
                problems.append("没有处理组个体")
    elif method == "rdd" and not problems:
        running, cutoff = design["running"], design["cutoff"]
        at_cutoff = int((df[running] == cutoff).sum())
        if at_cutoff:
            notes.append(f"删除运行变量恰好等于断点的 {at_cutoff} 行：其处理状态无法定义")
            df = df[df[running] != cutoff]
            record("删除断点上的观测")
        side = 1 if design["treat_side"] == "above" else -1
        x = side * (df[running] - cutoff)
        if int((x > 0).sum()) < 10 or int((x < 0).sum()) < 10:
            problems.append("断点两侧的观测都少于 10 个，无法做断点回归")
    elif method == "scm" and not problems:
        if design["treated_unit"] not in set(df[unit]):
            problems.append(f"处理单位 {design['treated_unit']} 不在个体列中")
        else:
            pre = df[df[time] < design["intervention"]]
            post = df[df[time] >= design["intervention"]]
            if pre[time].nunique() < 5:
                problems.append(f"干预前至少需要 5 期，当前 {pre[time].nunique()} 期")
            if post[time].nunique() < 1:
                problems.append("干预后没有观测期")
            others = df[df[unit] != design["treated_unit"]][unit].nunique()
            if others < 10:
                problems.append(f"对照单位少于 10 个（当前 {others} 个），无法构造可信的合成对照")
    if panel_keys and df[unit].nunique() < 10:
        problems.append("个体少于 10 个")
    if df[design["cluster"]].nunique() < 2:
        problems.append("聚类列少于 2 个取值，无法估计标准误")
    status = "pause" if problems else ("partial" if notes else "pass")
    return df, {"status": status, "problems": problems, "notes": notes, "attrition": attrition,
                "rows": int(len(df)), "units": int(df[unit].nunique()), "clusters": int(df[design["cluster"]].nunique())}


def prepare(root: Path, frame: pd.DataFrame, design: dict) -> dict:
    """Gates 1 and 2: freeze the design and audit the data. Nothing is estimated."""
    if not 0 < len(frame) <= 200_000:
        raise GateError("数据行数应在 1 到 200000 之间")
    frame.columns = [str(c) for c in frame.columns]
    spec = normalise(design, list(frame.columns))
    data_hash = hashlib.sha256(frame.to_csv(index=False).encode()).hexdigest()
    design_hash = hashlib.sha256((data_hash + json.dumps(spec, sort_keys=True, ensure_ascii=False)).encode()).hexdigest()
    clean, report = audit(frame, spec)
    project_id = f"expert_{dt.date.today():%Y%m%d}_{uuid.uuid4().hex[:12]}"
    out = Path(root) / "hub_runs" / project_id
    out.mkdir(parents=True)
    clean.to_parquet(out / "data.parquet", index=False)
    _save(out / "design.json", {"design": spec, "design_hash": design_hash, "data_hash": data_hash,
                                "assumptions": assumptions(spec),
                                "locked_at": dt.datetime.now().isoformat(timespec="seconds")})
    _save(out / "audit.json", report)
    return {"project_id": project_id, "design_hash": design_hash, "design": spec,
            "assumptions": assumptions(spec), "audit": report}


# ---- estimation --------------------------------------------------------------

def _did(df: pd.DataFrame, d: dict) -> dict:
    cols = [d["unit"], d["time"], d["first_treat"], d["outcome"]]
    ids = {u: f"i{n}" for n, u in enumerate(df[d["unit"]].unique())}
    base = min(int(df[d["time"]].min()), 1) - 1  # panel.py expects periods >= 1
    tidy = df[cols].copy()
    tidy.columns = panel.FIELDS
    tidy["unit"] = tidy["unit"].map(ids)
    tidy["period"] = (tidy["period"] - base).astype(int)
    tidy["first_treat"] = tidy["first_treat"].astype(int).map(lambda g: g - base if g else 0)
    last = int(tidy["period"].max())
    tidy.loc[tidy["first_treat"] > last, "first_treat"] = 0  # treated after the sample ends
    clusters = dict(zip(df[d["unit"]].map(ids), df[d["cluster"]]))
    cohorts = sorted(set(tidy.first_treat) - {0})
    if not cohorts:
        raise GateError("样本期内没有生效的处理")
    pre = max(2, min(PRE_PERIODS, cohorts[0] - int(tidy.period.min())))

    def fit(data, method):
        return panel.estimate(data.to_csv(index=False).encode(), method, d["horizon"],
                              clusters=clusters, pre=pre, covariance=True)

    try:
        res = fit(tidy, d["control_group"])
    except ValueError as exc:
        raise GateError(str(exc)) from None
    path = res["path"]
    post = [i for i, r in enumerate(path) if r["event_time"] >= 0]
    leads = [i for i, r in enumerate(path) if r["event_time"] < 0]
    cov = np.array(res.pop("covariance"))
    weight = np.zeros(len(path))
    weight[post] = 1 / len(post)
    est = float(weight @ [r["estimate"] for r in path])
    se = float(np.sqrt(weight @ cov @ weight))
    pretrend = {"leads": len(leads), "p_value": None}
    if leads:
        b = np.array([path[i]["estimate"] for i in leads])
        v = cov[np.ix_(leads, leads)]
        wald = float(b @ np.linalg.pinv(v) @ b)
        pretrend.update(wald=wald, p_value=float(stats.chi2.sf(wald, np.linalg.matrix_rank(v))),
                        max_abs_lead=float(np.abs(b).max()), max_lead_halfwidth=float(1.96 * np.sqrt(np.diag(v)).max()))
    robustness = []
    other = "did_notyet" if d["control_group"] == "did_never" else "did_never"
    variants = [(f"对照组换为{panel.METHODS[other]}", tidy, other)]
    if len(cohorts) > 1:
        variants += [(f"剔除 {g + base} 批次", tidy[tidy.first_treat != g], d["control_group"]) for g in cohorts]
    for label, data, method in variants:
        try:
            alt = fit(data, method)["path"]
            robustness.append({"spec": label, "estimate": float(np.mean([r["estimate"] for r in alt if r["event_time"] >= 0]))})
        except ValueError as exc:
            robustness.append({"spec": label, "error": str(exc)})
    return {"main": {"term": "处理后各期平均效应", "estimate": est, "se": se, "low": est - 1.96 * se,
                     "high": est + 1.96 * se},
            "path": [dict(r) for r in path], "pretrend": pretrend, "robustness": robustness,
            "engine_warnings": res["warnings"], "cohorts": [g + base for g in cohorts]}


def _twfe(df: pd.DataFrame, d: dict, y: str, x: list[str]):
    from linearmodels.panel import PanelOLS

    data = df.set_index([d["unit"], d["time"]])
    model = PanelOLS(data[y], data[x], entity_effects=True, time_effects=True, drop_absorbed=False, check_rank=True)
    codes = pd.DataFrame({"cluster": pd.factorize(df[d["cluster"]])[0]}, index=data.index)
    return model.fit(cov_type="clustered", clusters=codes)


def _fe(df: pd.DataFrame, d: dict) -> dict:
    x = d["regressors"] + d["controls"]
    try:
        fit = _twfe(df, d, d["outcome"], x)
    except Exception as exc:  # noqa: BLE001 - absorbed or collinear regressors
        raise GateError(f"固定效应无法估计，解释变量可能不随时间变化或完全共线（{type(exc).__name__}）") from None
    ci = fit.conf_int()
    coefs = [{"term": n, "estimate": float(fit.params[n]), "se": float(fit.std_errors[n]),
              "low": float(ci.loc[n, "lower"]), "high": float(ci.loc[n, "upper"]),
              "p_value": float(fit.pvalues[n])} for n in x]
    within = {}
    for name in d["regressors"]:
        s = df[name] - df.groupby(d["unit"])[name].transform("mean")
        s = s - s.groupby(df[d["time"]]).transform("mean")
        within[name] = float(s.var() / df[name].var()) if df[name].var() else 0.0
    bad = []
    for control in d["controls"]:
        try:
            aux = _twfe(df, d, control, d["regressors"])
            if float(aux.pvalues.min()) < 0.01:
                bad.append(control)
        except Exception:  # noqa: BLE001
            continue
    robustness = []
    if d["controls"]:
        alt = _twfe(df, d, d["outcome"], d["regressors"])
        robustness.append({"spec": "不加控制变量", "estimate": float(alt.params[d["regressors"][0]])})
    return {"main": coefs[0], "coefficients": coefs, "within_variance_share": within,
            "suspect_controls": bad, "robustness": robustness, "n": int(fit.nobs), "engine_warnings": []}


# ---- gate 3, grading, report -------------------------------------------------

def grade(design: dict, report: dict, est: dict, post_hoc: bool) -> tuple[str, list[str]]:
    reasons = []
    main = est["main"]
    method = design["method"]
    # Synthetic control has no standard error, so there is no cluster-robust inference to be unreliable.
    if method != "scm" and report["clusters"] < MIN_CLUSTERS:
        reasons.append(f"聚类只有 {report['clusters']} 个（少于 {MIN_CLUSTERS}），聚类稳健推断不可靠")
    flips = [r["spec"] for r in est["robustness"] if "estimate" in r and r["estimate"] * main["estimate"] < 0]
    if flips:
        reasons.append("稳健性设定下系数方向反转：" + "、".join(flips))
    if method == "did":
        p = est["pretrend"]
        if p["p_value"] is None:
            reasons.append("处理前期数不足，无法做前趋势检验")
        elif p["p_value"] < 0.05:
            reasons.append(f"前趋势联合检验拒绝（p={p['p_value']:.3f}），平行趋势存疑")
        elif p["max_lead_halfwidth"] > max(abs(main["estimate"]), 2 * main["se"]) * 1.5:
            reasons.append("前趋势检验区间过宽，功效不足，不能支持平行趋势")
        if any("error" in r for r in est["robustness"]):
            reasons.append("部分稳健性设定无法估计")
    elif method == "fe":
        reasons.append("固定效应回归本身不提供外生变异，结论限于关联")
        if est["suspect_controls"]:
            reasons.append("疑似坏控制变量（随核心解释变量显著变化）：" + "、".join(est["suspect_controls"]))
        weak = [k for k, v in est["within_variance_share"].items() if v < 0.05]
        if weak:
            reasons.append("组内变异很小：" + "、".join(weak))
    elif method == "iv":
        fs = est["first_stage"]
        if fs["weak"]:
            reasons.append(f"第一阶段偏弱（聚类稳健 F={fs['f']:.1f}，低于 {WEAK_IV_F:g}），"
                           "点估计不可靠；请看弱工具稳健区间")
        ar = est["weak_iv_ci"]
        if not ar["bounded"]:
            reasons.append("弱工具稳健区间无界，无法排除任意大的效应")
        if est["wu_hausman"]["p"] < 0.05:
            reasons.append(f"内生性检验拒绝外生性（p={est['wu_hausman']['p']:.3f}），"
                           "OLS 与 2SLS 有系统差异，说明确实需要工具变量")
        if est["sargan"] and est["sargan"]["p"] < 0.05:
            reasons.append(f"过度识别检验拒绝（p={est['sargan']['p']:.3f}），至少有一个工具变量不满足排他性")
        reasons.append("排他性无法用数据检验：结论以你写下的排他性论证为前提")
    elif method == "rdd":
        dens = est["density"]
        if dens["p"] is None:
            reasons.append("断点附近观测不足，无法检验运行变量的密度连续性")
        elif dens["p"] < 0.05:
            reasons.append(f"断点处密度不连续（p={dens['p']:.3f}，{dens['n_left']} 对 {dens['n_right']}），"
                           "疑似存在精确操纵")
        broken = [b["term"] for b in est["balance"] if b.get("available") and b["p"] < 0.05]
        if broken:
            reasons.append("协变量在断点处不连续：" + "、".join(broken))
        missing = [b["term"] for b in est["balance"] if not b.get("available")]
        if missing:
            reasons.append("协变量无法检验连续性（带宽内观测不足）：" + "、".join(missing))
        if any("error" in r for r in est["robustness"]):
            reasons.append("部分带宽设定无法估计")
    else:  # scm
        pf = est["pre_fit"]
        if pf["rmspe"] > pf["placebo_median"]:
            reasons.append(f"干预前拟合差于安慰剂中位数（RMSPE {pf['rmspe']:.3f} 对 {pf['placebo_median']:.3f}），"
                           "合成对照没有复制出处理单位的干预前路径")
        pl = est["placebo"]
        if pl["p"] > 0.1:
            reasons.append(f"安慰剂检验中处理单位排第 {pl['rank']}/{pl['of']}（p={pl['p']:.2f}），"
                           "无法与随机波动区分")
    if post_hoc:
        reasons.append("看过同一数据的结果后改了设计，本次属于事后探索")
    return ("B" if reasons else "A"), reasons


def _post_hoc(root: Path, data_hash: str, design: dict) -> bool:
    """Same data already estimated under a different specification (wording of the question aside)."""
    def spec(d):
        return {k: v for k, v in d.items() if k != "question"}

    for p in (Path(root) / "hub_runs").glob("expert_*/results.json"):
        if _load(p).get("data_hash") == data_hash and spec(_load(p.parent / "design.json")["design"]) != spec(design):
            return True
    return False


ESTIMATORS = {"did": "_did", "fe": "_fe", "iv": "iv", "rdd": "rdd", "scm": "scm"}


def _estimate(df: pd.DataFrame, design: dict) -> dict:
    method = design["method"]
    if method in ("did", "fe"):
        return (_did if method == "did" else _fe)(df, design)
    from . import methods
    try:
        return getattr(methods, method)(df, design)
    except ValueError as exc:
        raise GateError(str(exc)) from None


def execute(root: Path, project_id: str, design_hash: str) -> dict:
    out = folder(root, project_id)
    locked, report = _load(out / "design.json"), _load(out / "audit.json")
    if design_hash != locked["design_hash"]:
        raise GateError("设计编号与确认的版本不一致，请重新确认设计")
    if report["status"] == "pause":
        raise GateError("数据检查未通过：" + "；".join(report["problems"]))
    if (out / "results.json").is_file():
        return _load(out / "results.json")
    design = locked["design"]
    df = pd.read_parquet(out / "data.parquet")
    est = _estimate(df, design)
    again = _estimate(df, design)
    if not np.isclose(est["main"]["estimate"], again["main"]["estimate"], rtol=1e-9, atol=1e-12):
        raise GateError("复算不一致，未出报告")
    post_hoc = _post_hoc(root, locked["data_hash"], design)
    level, reasons = grade(design, report, est, post_hoc)
    result = _jsonable({"project_id": project_id, "design_hash": design_hash, "data_hash": locked["data_hash"],
                        "grade": level, "grade_meaning": GRADE_WORDS[level], "reasons": reasons,
                        "post_hoc": post_hoc, "rerun_consistent": True, **est})
    _save(out / "results.json", result)
    write_report(out, locked, report, result)
    return result


UNDONE = {
    "did": "- 未做 HonestDiD 敏感性分析、多重检验校正和功效分析。",
    "fe": "- 未做工具变量、多重检验校正和功效分析。",
    "iv": "- 未做控制函数法的置信区间、有限样本修正和功效分析。过度识别检验用的是同方差假定下的 Sargan，"
          "没有做聚类稳健的 Hansen J。",
    "rdd": "- 未做断点两侧的模糊断点（fuzzy RDD）设定、协变量调整的稳健区间、多重检验校正和功效分析。"
           "密度检验用的是窗口内两侧计数的二项检验，不是 McCrary 核密度估计。"
           "协变量连续性逐个按 5% 检验，未做多重检验校正：协变量越多，越可能有一个偶然不显著而被降级。",
    "scm": "- 未做预测区间、时变权重、合成双重差分（SDID）和功效分析。安慰剂检验按干预后与干预前 RMSPE 之比排序。",
}


def write_report(out: Path, locked: dict, report: dict, res: dict) -> str:
    d, m = locked["design"], res["main"]
    method = d["method"]
    if m.get("se") is None:
        head = f"{m['term']}：{m['estimate']:.4f}（合成控制没有单一标准误，见下方安慰剂检验）。"
    else:
        head = (f"{m['term']}：{m['estimate']:.4f}（标准误 {m['se']:.4f}，"
                f"95% 区间 {m['low']:.4f} 至 {m['high']:.4f}）。")
    lines = [f"# 专家模式报告", "", f"**问题** {d['question']}", "",
             f"**结论等级 {res['grade']}** {res['grade_meaning']}", "", head]
    if res["reasons"]:
        lines += ["", "## 降级原因", *[f"- {r}" for r in res["reasons"]]]
    spec = [f"- 方法：{method}（{METHOD_NAMES[method]}）；结果：{d['outcome']}；聚类：{d['cluster']}"]
    if method in ("did", "fe", "scm"):
        spec.insert(1, f"个体：{d['unit']}；时间：{d['time']}")
    if method == "did":
        spec.append(f"首次处理期：{d['first_treat']}；对照组：{panel.METHODS[d['control_group']]}；观察期：+{d['horizon']}")
    if method == "fe":
        spec.append("核心解释变量：" + "、".join(d["regressors"]) + ("；控制变量：" + "、".join(d["controls"]) if d["controls"] else ""))
    if method == "iv":
        spec.append(f"内生解释变量：{d['endogenous']}；工具变量：{'、'.join(d['instruments'])}"
                    + ("；控制变量：" + "、".join(d["controls"]) if d["controls"] else ""))
        spec.append(f"排他性论证（用户填写）：{d['exclusion']}")
    if method == "rdd":
        side = "以上" if d["treat_side"] == "above" else "以下"
        spec.append(f"运行变量：{d['running']}；断点：{d['cutoff']:g}；断点{side}受处理"
                    + ("；控制变量：" + "、".join(d["controls"]) if d["controls"] else ""))
    if method == "scm":
        spec.append(f"处理单位：{d['treated_unit']}；干预时点：{d['intervention']:g}")
    lines += ["", "## 设计（估计前锁定）", *spec, f"- 设计编号：`{locked['design_hash'][:16]}`",
              *[f"- 假设：{a}" for a in locked["assumptions"]], "", "## 数据检查",
              f"状态 {report['status']}，{report['rows']} 行，{report['units']} 个个体，{report['clusters']} 个聚类。",
              *[f"- {n}" for n in report["notes"]], "", "| 步骤 | 行数 | 个体数 |", "|---|---:|---:|",
              *[f"| {a['step']} | {a['rows']} | {a['units']} |" for a in report["attrition"]]]
    if method == "did":
        p = res["pretrend"]
        lines += ["", "## 事件研究", "| 相对期 | 估计 | 95% 区间 |", "|---:|---:|---|",
                  *[f"| {r['event_time']} | {r['estimate']:.4f} | {r['low']:.4f} 至 {r['high']:.4f} |" for r in res["path"]],
                  "", "基期为处理前一期。" + ("" if p["p_value"] is None else f"前趋势联合检验 p={p['p_value']:.3f}。")
                  + "检验不拒绝不等于平行趋势成立。"]
    elif method == "fe":
        lines += ["", "## 回归系数", "| 变量 | 系数 | 标准误 | p |", "|---|---:|---:|---:|",
                  *[f"| {c['term']} | {c['estimate']:.4f} | {c['se']:.4f} | {c['p_value']:.4f} |" for c in res["coefficients"]]]
    elif method == "iv":
        fs, ar, wh = res["first_stage"], res["weak_iv_ci"], res["wu_hausman"]
        lines += ["", "## 第一阶段与工具变量诊断",
                  f"- 聚类稳健第一阶段 F={fs['f']:.2f}（p={fs['p']:.4f}，{fs['clusters']} 个聚类），"
                  f"{'低于' if fs['weak'] else '高于'}弱工具门槛 {WEAK_IV_F:g}。",
                  "- 弱工具稳健区间（Anderson-Rubin）："
                  + (f"{ar['low']:.4f} 至 {ar['high']:.4f}。" if ar["bounded"] else "无界，识别不足。"),
                  f"- 内生性检验（Wu-Hausman）p={wh['p']:.4f}。"
                  + ("拒绝外生性，OLS 不一致。" if wh["p"] < 0.05 else "不拒绝外生性，OLS 与 2SLS 无系统差异。"),
                  *( [f"- 过度识别检验（Sargan）p={res['sargan']['p']:.4f}。"] if res["sargan"] else [] ),
                  *[f"- {t}" for t in res["untestable"]],
                  "", "## 回归系数", "| 变量 | 系数 | 标准误 |", "|---|---:|---:|",
                  *[f"| {c['term']} | {c['estimate']:.4f} | {c['se']:.4f} |" for c in res["coefficients"]]]
    elif method == "rdd":
        dens, bw = res["density"], res["bandwidth"]
        lines += ["", "## 断点诊断",
                  f"- 带宽 {bw['value']:.4g}（{'自动选择' if bw['auto'] else '用户指定'}）。",
                  f"- 断点附近密度：窄窗口内断点以下 {dens['narrow']['n_left']} 个、以上 {dens['narrow']['n_right']} 个"
                  + (f"，二项检验 p={dens['narrow']['p']:.4f}。" if dens["narrow"]["p"] is not None else "，观测不足无法检验。"),
                  f"- 全带宽密度：以下 {dens['wide']['n_left']} 个、以上 {dens['wide']['n_right']} 个"
                  + (f"，p={dens['wide']['p']:.4f}。" if dens["wide"]["p"] is not None else "，观测不足无法检验。"),
                  *[f"- 协变量 {b['term']}：" + (f"断点处跳跃 {b['estimate']:.4f}（p={b['p']:.4f}）。"
                                               if b.get("available") else "带宽内观测不足，无法检验。")
                    for b in res["balance"]]]
    else:  # scm
        pf, pl = res["pre_fit"], res["placebo"]
        lines += ["", "## 合成对照与安慰剂检验",
                  f"- 干预前 {pf['periods']} 期拟合 RMSPE={pf['rmspe']:.4f}，安慰剂单位的中位数为 {pf['placebo_median']:.4f}。",
                  f"- 安慰剂检验：按干预后与干预前 RMSPE 之比，处理单位在 {pl['of']} 个单位中排第 {pl['rank']}，p={pl['p']:.3f}。",
                  "", "### 干预后缺口", "| 期 | 实际 − 合成 |", "|---:|---:|",
                  *[f"| {p['period']} | {p['gap']:.4f} |" for p in res["path"]],
                  "", "### 权重", *([f"- {w['unit']}：{w['weight']:.4f}" for w in res["weights"]] or ["- 权重全部为零"])]
    lines += ["", "## 稳健性", *([f"- {r['spec']}：" + (f"{r['estimate']:.4f}" if "estimate" in r else r["error"])
                                for r in res["robustness"]] or ["- 无备选设定"]),
              "", "## 未做的检查", UNDONE[method]]
    if res["engine_warnings"]:
        lines += ["", "## 估计器提示", *[f"- {w}" for w in res["engine_warnings"]]]
    text = "\n".join(lines) + "\n"
    (out / "report.md").write_text(text, encoding="utf-8")
    return text
