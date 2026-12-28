"""Compile a reviewed or explicitly selected group-time design. No generated code runs."""

import base64
import csv
import hashlib
import io
import json
import platform
import zipfile
from pathlib import Path
from .. import panel

LABELS = {
    "did_never": "无协变量组别时间 DID（从未处理组）",
    "did_notyet": "无协变量组别时间 DID（尚未处理组）",
}
BOUNDARY = "以首次处理前一期为基期，按各批次处理单位数加权。结果依赖平行趋势、无预期、无溢出和处理不可逆。事前对比不能证明这些假设。"
INFERENCE = "95% 逐点正态近似区间，固定批次及权重，按单位合并影响量，假定单位间独立。未处理跨单位共同冲击或多重比较。"


def options(data):
    if not isinstance(data, dict) or data.get("method") not in (*LABELS, "reviewed"):
        raise ValueError("请选择可执行方法。")
    h = data.get("horizon")
    if type(h) != int or h not in range(11):
        raise ValueError("观察窗口应为 0 至 10 的整数。")
    encoded = data.get("data")
    if not isinstance(encoded, str) or len(encoded) > 4194304:
        raise ValueError("请提供 3 MiB 以内的 CSV 文件。")
    try:
        raw = base64.b64decode(encoded, validate=True)
    except ValueError:
        raise ValueError("无法读取 CSV 文件。") from None
    return {"method": data["method"], "horizon": h, "raw": raw}


def compile_plan(opt, record):
    mode = opt["method"]
    choice = None
    if mode == "reviewed":
        if record.get("status") != "accept" or not record.get("rounds"):
            raise ValueError(
                "缺少通过复核的可执行方案。请核对论文原文、模型授权与审稿结论。"
            )
        last = record["rounds"][-1]
        plan = last["plan"]
        choice = plan["preferred"]
        candidate = plan["candidates"][choice - 1]
        method = candidate.get("executor", "none")
        if (
            method not in LABELS
            or candidate["method"] != LABELS[method]
            or last["review"].get("approved_executor") != method
            or last["review"]["verdict"] != "accept"
        ):
            raise ValueError(
                "首选方案与审稿确认的估计器不一致或超出支持范围，未执行近似替代。"
            )
    else:
        method = mode
    return dict(
        method=method,
        title=LABELS[method],
        horizon=opt["horizon"],
        choice=choice,
        origin="模型提案经复核" if choice else "用户指定模板，未用模型审稿",
        columns={
            "unit": "单位编号",
            "period": "连续整数期次",
            "first_treat": "首次处理期，0 表示从未处理",
            "outcome": "结果变量，原始单位",
        },
        sha256=hashlib.sha256(opt["raw"]).hexdigest(),
        python=platform.python_version(),
    )


def execute(opt, record):
    plan = compile_plan(opt, record)
    result = panel.estimate(opt["raw"], plan["method"], plan["horizon"])
    # Distinct implementation of weighted event aggregation.
    for point in result["path"]:
        rows = [c for c in result["cells"] if c["event_time"] == point["event_time"]]
        check = sum(r["contrast"] * r["treated"] for r in rows) / result["treated"]
        if abs(check - point["estimate"]) > 1e-8 * max(1, abs(check)):
            raise ArithmeticError()
    return plan, result


def package(raw, plan, result):
    files = {"panel.csv": raw, "reproduce.py": Path(panel.__file__).read_bytes()}
    for key, value in [("plan", plan), ("results", result)]:
        files[key + ".json"] = json.dumps(
            value, ensure_ascii=False, indent=2, allow_nan=False
        ).encode()
    for key in ("cells", "path"):
        f = io.StringIO()
        writer = csv.DictWriter(f, fieldnames=result[key][0].keys())
        writer.writeheader()
        writer.writerows(result[key])
        files[key + ".csv"] = f.getvalue().encode("utf-8-sig")
    lines = [
        "# 分期政策评估",
        plan["title"],
        plan["origin"],
        BOUNDARY,
        INFERENCE,
        "负二期是相对负一期的事前安慰剂。零期为当期 ATT，正数期为后续效应，单位同 outcome。",
        "| 相对期 | 估计值 | 标准误 | 下限 | 上限 |",
        "|---|---|---|---|---|",
    ]
    for r in result["path"]:
        lines.append(
            "| {event_time} | {estimate:.6g} | {se:.6g} | {low:.6g} | {high:.6g} |".format(
                **r
            )
        )
    lines += (
        [""]
        + result["warnings"]
        + [
            "",
            "解压后在该目录使用 Python 3.11 或更高版本运行 python reproduce.py 。无需额外安装库。复算会核对输入文件哈希以及 results.json 中的所有结果。",
            "cells.csv 为分批次结果，path.csv 为动态汇总。复现包包含原始数据，请按权限保管。",
        ]
    )
    files["README.md"] = ("\n".join(lines) + "\n").encode()
    files["SHA256SUMS.txt"] = "".join(
        f"{hashlib.sha256(v).hexdigest()}  {k}\n" for k, v in files.items()
    ).encode()
    buf = io.BytesIO()
    with zipfile.ZipFile(buf, "w", zipfile.ZIP_DEFLATED) as z:
        for name, data in files.items():
            z.writestr(name, data)
    return base64.b64encode(buf.getvalue()).decode()


def deliver(opt, record):
    plan, result = execute(opt, record)
    archive = package(opt["raw"], plan, result)
    view = {k: result[k] for k in ["units", "treated", "cohorts", "warnings", "path"]}
    return {
        **view,
        "origin": plan["origin"],
        "title": plan["title"],
        "archive": archive,
        "boundary": BOUNDARY,
        "inference": INFERENCE,
    }
