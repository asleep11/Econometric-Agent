"""Standalone unadjusted group-time DID on balanced panels. Python 3.11+, stdlib only."""

import csv
import hashlib
import io
import json
import math
from pathlib import Path
from statistics import fmean
import re

FIELDS = ["unit", "period", "first_treat", "outcome"]
METHODS = {
    "did_never": "从未处理组",
    "did_notyet": "截至比较期仍未处理的单位（含从未处理组）",
}
LIMIT = 3 * 1024 * 1024


def parse(raw):
    if not raw or len(raw) > LIMIT:
        raise ValueError("请上传不超过 3 MiB 的非空 CSV。")
    try:
        text = raw.decode("utf-8-sig")
    except UnicodeError:
        raise ValueError("请将 CSV 另存为 UTF-8。") from None
    reader = csv.reader(io.StringIO(text), strict=True)
    head = next(reader, [])
    if len(head) != 4 or set(head) != set(FIELDS):
        raise ValueError(
            "需要且只接收四列 unit,period,first_treat,outcome。请将额外变量移除。"
        )
    y = {}
    groups = {}
    periods = set()
    for i, row in enumerate(reader, 2):
        if i > 50001:
            raise ValueError("面板上限为 50000 行。")
        if len(row) != 4:
            raise ValueError(f"第 {i} 行列数不符。")
        unit, t, g, v = [row[head.index(k)].strip() for k in FIELDS]
        if not re.fullmatch(r"[\w][\w.-]{0,79}", unit):
            raise ValueError(
                f"第 {i} 行单位编号格式无效，请使用字母、汉字或数字开头的短编号。"
            )
        if (
            not re.fullmatch("[0-9]{1,8}", t)
            or not re.fullmatch("[0-9]{1,8}", g)
            or int(t) < 1
        ):
            raise ValueError(
                f"第 {i} 行 period 必须为正整数，first_treat 为首次生效期或 0。"
            )
        t, g = int(t), int(g)
        try:
            v = float(v)
        except ValueError:
            raise ValueError(f"第 {i} 行结果变量缺失或非数值。") from None
        if not math.isfinite(v) or abs(v) > 1e30:
            raise ValueError(f"第 {i} 行结果变量非有限或数值过大。")
        if groups.setdefault(unit, g) != g:
            raise ValueError(f"第 {i} 行同一单位的首次处理期发生变化。")
        if t in y.setdefault(unit, {}):
            raise ValueError(f"第 {i} 行单位与期次重复。")
        y[unit][t] = v
        periods.add(t)
    times = sorted(periods)
    if len(times) < 3 or times[-1] - times[0] + 1 != len(times):
        raise ValueError("至少需要三个连续期。月度或季度请先转换为连续整数。")
    if any(len(row) != len(times) for row in y.values()):
        raise ValueError("面板不平衡，请核对缺期。系统不会自动补零或删掉单位。")
    cohorts = sorted(set(groups.values()) - {0})
    if not cohorts or any(g not in periods or g <= times[0] for g in cohorts):
        raise ValueError("需要有效处理批次，首次处理须在样本内且至少有一期处理前观察。")
    if len(cohorts) > 60:
        raise ValueError("当前支持最多 60 个处理批次。")
    return y, groups, times, cohorts


def estimate(raw, method, horizon, *, clusters=None, pre=2, covariance=False):
    if method not in METHODS or type(horizon) != int or not 0 <= horizon <= 10:
        raise ValueError("对照组或观察期设置无效。")
    y, groups, times, cohorts = parse(raw)
    if cohorts[-1] + horizon > times[-1]:
        raise ValueError(
            f"最晚批次没有完整观察期。请把末期调至 +{times[-1] - cohorts[-1]} 以内或补充数据。"
        )
    members = {g: [u for u in y if groups[u] == g] for g in [0] + cohorts}
    total = sum(len(members[g]) for g in cohorts)
    if min(len(members[g]) for g in cohorts) < 2:
        raise ValueError("每个处理批次至少需要两个独立单位。")
    warnings = []
    if min(len(members[g]) for g in cohorts) < 20:
        warnings.append("部分处理批次不足 20 个单位，大样本区间可能不稳定。")
    if cohorts[0] - 2 < times[0]:
        warnings.append("缺少第二个处理前时期，不汇总事前安慰剂。")
    relative = [h for h in range(-pre, -1) if cohorts[0] + h >= times[0]] + list(range(horizon + 1))
    influences = []
    cells = []
    path = []
    min_controls = len(y)
    groups_sizes = {g: len(m) for g, m in members.items()}
    for h in relative:
        weighted = 0.0
        influence = {u: 0.0 for u in y}
        for g in cohorts:
            t = g + h
            b = g - 1
            treated = members[g]
            controls = (
                members[0]
                if method == "did_never"
                else [
                    u for u, k in groups.items() if k != g and (k == 0 or k > max(t, b))
                ]
            )
            nc = len(controls)
            min_controls = min(min_controls, nc)
            if nc < 2:
                raise ValueError(
                    f"批次 {g} 在 {t} 期只有 {nc} 个有效对照单位。未自动切换对照组。"
                )
            nt = len(treated)
            w = nt / total

            def delta(u):
                return y[u][t] - y[u][b]

            a = fmean(delta(u) for u in treated)
            c = fmean(delta(u) for u in controls)
            effect = a - c

            # Independent verification via the four cell means.
            def gap(period):
                return fmean(y[u][period] for u in treated) - fmean(
                    y[u][period] for u in controls
                )

            if not math.isclose(effect, gap(t) - gap(b), abs_tol=1e-8, rel_tol=1e-8):
                raise ArithmeticError("两种计算方式结果不一致，请先检查变量量级。")
            weighted += w * effect
            # Conditional on cohort membership. Center controls within original cohorts.
            # Sum contributions per unit BEFORE squaring to preserve repeated use.
            for units, sign, n in ((treated, 1, nt), (controls, -1, nc)):
                by_group = {}
                for u in units:
                    by_group.setdefault(groups[u], []).append(u)
                for k, subset in by_group.items():
                    count = groups_sizes[k]
                    if count < 2:
                        raise ValueError(
                            "参与估计的每个原始批次（含从未处理组）需要至少两个单位才能估计组内方差。"
                        )
                    avg = fmean(delta(u) for u in subset)
                    for u in subset:
                        influence[u] += (
                            sign
                            * w
                            * (delta(u) - avg)
                            / n
                            * math.sqrt(count / (count - 1))
                        )
            cells.append(
                dict(
                    cohort=g,
                    period=t,
                    base=b,
                    event_time=h,
                    treated=nt,
                    controls=nc,
                    weight=w,
                    contrast=effect,
                )
            )
        if clusters:  # sum unit contributions within each cluster before squaring
            summed = {}
            for u, v in influence.items():
                summed[clusters[u]] = summed.get(clusters[u], 0.0) + v
            influence = summed
        influences.append(influence)
        se = math.sqrt(math.fsum(v * v for v in influence.values()))
        path.append(
            dict(
                event_time=h,
                estimate=weighted,
                se=se,
                low=weighted - 1.95996398454 * se,
                high=weighted + 1.95996398454 * se,
            )
        )
    if min_controls < 20:
        warnings.append("部分对照组不足 20 个单位，区间仅供探索。")
    if any(r["se"] < 1e-12 for r in path):
        warnings.append("部分期组内变化几乎相同，区间退化，请勿据此判断显著性。")
    if len(cohorts) == 1 and method == "did_notyet":
        warnings.append("只有一个批次，本次对照组等同于从未处理组。")
    if path[0]["event_time"] == -2 and (path[0]["low"] > 0 or path[0]["high"] < 0):
        warnings.append("处理前安慰剂区间不含零，平行趋势存疑，请暂停因果解释。")
    extra = {}
    if covariance:
        extra["covariance"] = [[math.fsum(a[k] * b[k] for k in a) for b in influences] for a in influences]
    return dict(
        **extra,
        sha256=hashlib.sha256(raw).hexdigest(),
        method=method,
        control=METHODS[method],
        horizon=horizon,
        units=len(y),
        treated=total,
        periods=times,
        cohorts=cohorts,
        cells=cells,
        path=path,
        warnings=warnings,
    )


def verify(root):
    cfg = json.loads((root / "plan.json").read_text(encoding="utf-8"))
    raw = (root / "panel.csv").read_bytes()
    if hashlib.sha256(raw).hexdigest() != cfg["sha256"]:
        raise ValueError("数据校验失败")
    got = estimate(raw, cfg["method"], cfg["horizon"])
    expected = json.loads((root / "results.json").read_text(encoding="utf-8"))

    def same(a, b):
        if isinstance(a, dict):
            return a.keys() == b.keys() and all(same(a[k], b[k]) for k in a)
        if isinstance(a, list):
            return len(a) == len(b) and all(same(x, z) for x, z in zip(a, b))
        return (
            math.isclose(a, b, rel_tol=1e-9, abs_tol=1e-9)
            if isinstance(a, float)
            else a == b
        )

    if not same(got, expected):
        raise ValueError("复算不一致")
    print("REPRODUCED", len(got["cells"]), "contrasts", got["sha256"])
    print(json.dumps(got["path"], indent=2))


if __name__ == "__main__":
    verify(Path(__file__).resolve().parent)
