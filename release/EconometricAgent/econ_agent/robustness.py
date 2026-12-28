"""Robustness stage: alternative windows, SE conventions, zero intercept and the industry benchmark."""
from __future__ import annotations

import numpy as np
import pandas as pd

from . import schemas
from .case import Case
from .estimate import (InsufficientWindow, ensure_estimable, record_skipped, run_estimate, run_two_factor_spec)


def run_robustness(case: Case) -> dict:
    ensure_estimable(case)
    cfg = case.load_config()
    main_window = int(cfg["main_window"])
    se = str(cfg["se_type"])
    alpha_level = float(cfg.get("alpha_level", 0.05))
    sample = pd.read_parquet(case.sample_path)
    current_batch_id: str | None = None
    if case.ledger_path.exists():
        _ldg = schemas.read_ledger(case.ledger_path)
        _snap = ""
        if case.integration_summary_path.exists():
            _snap = str(case.read_json(case.integration_summary_path).get("composite_snapshot_id", ""))
        _mask = (
            _ldg["adopted"] & (_ldg["status"] == "ok")
            & (_ldg["case_id"] == str(cfg.get("case_id", "")))
            & (_ldg["event_date"] == str(cfg.get("event_date", "")))
            & (_ldg["snapshot_id"] == _snap)
        )
        _m = _ldg[_mask]
        if not _m.empty:
            _bid = str(_m.iloc[-1].get("batch_id", "")).strip()
            current_batch_id = _bid if _bid else str(_m.iloc[-1]["run_id"])

    specs: list[dict] = []
    for w in cfg.get("sensitivity_windows", []):
        if int(w) != main_window:
            specs.append({"window": int(w), "benchmark": "market", "se_type": se,
                          "include_intercept": True, "rationale": f"敏感性：窗口={int(w)}"})
    for alt_se in ("classical", "hc3"):
        if alt_se != se:
            specs.append({"window": main_window, "benchmark": "market", "se_type": alt_se,
                          "include_intercept": True, "rationale": f"敏感性：标准误口径={alt_se}"})
    specs.append({"window": main_window, "benchmark": "market", "se_type": se,
                  "include_intercept": False, "rationale": "敏感性：零截距"})
    industry_ok = "industry_return" in sample.columns and bool(sample["industry_return"].notna().any())
    if industry_ok:
        specs.append({"window": main_window, "benchmark": "industry", "se_type": se,
                      "include_intercept": True, "rationale": "敏感性：改用行业基准"})
    else:
        specs.append({"window": main_window, "benchmark": "industry", "se_type": se,
                      "include_intercept": True, "rationale": "敏感性：改用行业基准",
                      "_skipped": "industry_benchmark_missing: 缺少行业序列，未完成行业基准检验"})

    peer_ok = "peer_return" in sample.columns and bool(sample["peer_return"].notna().any())
    if peer_ok:
        specs.append({"window": main_window, "benchmark": "peer", "se_type": se,
                      "include_intercept": True, "rationale": "敏感性：同行等权基准（剔除自身）"})

    two_factor_targets: list[str] = []
    if industry_ok:
        two_factor_targets.append("industry")
    if peer_ok:
        two_factor_targets.append("peer")

    specs_out: list[dict] = []
    for spec in specs:
        base = {k: spec[k] for k in ("window", "benchmark", "se_type", "include_intercept", "rationale")}
        if "_skipped" in spec:
            row = record_skipped(case, window=spec["window"], benchmark=spec["benchmark"],
                                 se_type=spec["se_type"], rationale=spec["rationale"],
                                 reason=spec["_skipped"], include_intercept=spec["include_intercept"],
                                 batch_id=current_batch_id)
            specs_out.append({**base, "status": "skipped", "reason": spec["_skipped"], "run_id": row["run_id"]})
            continue
        try:
            row = run_estimate(case, window=spec["window"], benchmark=spec["benchmark"],
                               se_type=spec["se_type"], adopted=False, rationale=spec["rationale"],
                               include_intercept=spec["include_intercept"],
                               batch_id=current_batch_id, _status_checked=True)
            specs_out.append({
                **base, "status": "ok", "n": int(row["n"]), "beta": row["beta"],
                "beta_ci_low": row["beta_ci_low"], "beta_ci_high": row["beta_ci_high"],
                "intercept": row["intercept"], "benchmark_contribution": row["benchmark_contribution"],
                "unexplained_return": row["unexplained_return"], "p_value": row["p_value"],
                "sample_start": row["sample_start"], "sample_end": row["sample_end"],
                "notes": row.get("notes", ""), "run_id": row["run_id"],
            })
        except InsufficientWindow as exc:
            row = record_skipped(case, window=spec["window"], benchmark=spec["benchmark"],
                                 se_type=spec["se_type"], rationale=spec["rationale"], reason=str(exc),
                                 include_intercept=spec["include_intercept"],
                                 batch_id=current_batch_id)
            specs_out.append({**base, "status": "skipped", "reason": str(exc), "run_id": row["run_id"]})

    # Optional dual-factor OLS specs (market + industry / market + peer)
    for f2 in two_factor_targets:
        label = "敏感性：市场+行业双因子" if f2 == "industry" else "敏感性：市场+同行双因子"
        base = {"window": main_window, "benchmark": f"market+{f2}", "se_type": se,
                "include_intercept": True, "rationale": label}
        try:
            row = run_two_factor_spec(case, window=main_window, factor2=f2, se_type=se,
                                      batch_id=current_batch_id, rationale=label, _status_checked=True)
            specs_out.append({
                **base, "status": "ok", "n": int(row["n"]), "beta": row["beta"],
                "beta_ci_low": row["beta_ci_low"], "beta_ci_high": row["beta_ci_high"],
                "intercept": row["intercept"], "benchmark_contribution": row["benchmark_contribution"],
                "unexplained_return": row["unexplained_return"], "p_value": row["p_value"],
                "sample_start": row["sample_start"], "sample_end": row["sample_end"],
                "notes": row.get("notes", ""), "run_id": row["run_id"],
            })
        except InsufficientWindow as exc:
            row = record_skipped(case, window=main_window, benchmark=f"market+{f2}",
                                 se_type=se, rationale=label, reason=str(exc),
                                 include_intercept=True, batch_id=current_batch_id)
            specs_out.append({**base, "status": "skipped", "reason": str(exc), "run_id": row["run_id"]})

    # compare every estimated spec with the main adopted spec
    ledger = schemas.read_ledger(case.ledger_path)
    main = ledger[ledger["adopted"] & (ledger["status"] == "ok")]
    reversals: list[dict] = []
    if not main.empty:
        m = main.iloc[-1]
        m_sign = float(np.sign(m["unexplained_return"]))
        m_sig = bool(m["p_value"] < alpha_level)
        for s in specs_out:
            if s["status"] != "ok":
                continue
            sign_flip = float(np.sign(s["unexplained_return"])) != m_sign
            sig_flip = bool(s["p_value"] < alpha_level) != m_sig
            s["sign_flip"] = sign_flip
            s["significance_flip"] = sig_flip
            if sign_flip or sig_flip:
                reversals.append({"window": s["window"], "benchmark": s["benchmark"],
                                  "se_type": s["se_type"], "include_intercept": s["include_intercept"],
                                  "sign_flip": sign_flip, "significance_flip": sig_flip})

    narrative = _narrative(specs_out, reversals, cfg)
    _write_markdown(case, specs_out, reversals, alpha_level, narrative)
    case.mark_stage("robustness", next_command=f'econ-agent plot --case "{case.root}"')
    return {"specs": specs_out, "reversals": reversals, "narrative": narrative}


def _pct(x) -> str:
    return "—" if x is None or not np.isfinite(x) else f"{x * 100:+.2f}%"


def _narrative(specs: list[dict], reversals: list[dict], cfg: dict) -> list[str]:
    """Plain-language stability summary computed from the estimated specs."""
    lines: list[str] = []
    ok = [s for s in specs if s["status"] == "ok"]
    if reversals:
        lines.append(f"以下设定下结论与主设定不一致（显著性水平 {cfg.get('alpha_level', 0.05)}），需查明原因并如实披露：")
        lines += [f"窗口={r['window']} 基准={r['benchmark']} 标准误={r['se_type']} 零截距={not r['include_intercept']}：方向变化={r['sign_flip']}，显著性变化={r['significance_flip']}"
                  for r in reversals]
    elif ok:
        lines.append("所有可估计的合理设定下，未解释部分的符号与显著性均与主设定一致。")

    main_se = str(cfg.get("se_type", "hac"))
    win = sorted([s for s in ok if s["benchmark"] == "market" and s.get("include_intercept", True)
                  and s["se_type"] == main_se],
                 key=lambda s: s["window"])
    if len(win) >= 2:
        txt = "、".join(f"{s['window']} 日 β={s['beta']:.3f}（95% 区间 {s['beta_ci_low']:.3f} 至 {s['beta_ci_high']:.3f}）" for s in win)
        lines.append(f"β 随估计窗口变化：{txt}。")
        lo, hi = win[0], win[-1]
        if lo["beta_ci_high"] < hi["beta_ci_low"] or hi["beta_ci_high"] < lo["beta_ci_low"]:
            lines.append(f"{lo['window']} 日与 {hi['window']} 日窗口的 β 置信区间不重叠：市场联动参数对窗口敏感，解读 β 应给出区间而非单点。")
    if ok:
        bc = [s["benchmark_contribution"] for s in ok]
        un = [s["unexplained_return"] for s in ok]
        ps = [s["p_value"] for s in ok]
        tail = "；未解释部分的符号与显著性不变。" if not reversals else "。"
        lines.append(f"各可估计设定下，基准贡献介于 {_pct(min(bc))}至{_pct(max(bc))}，"
                     f"未解释部分介于 {_pct(min(un))}至{_pct(max(un))}，p 值介于 {min(ps):.3f} 至 {max(ps):.3f}{tail}")
        for s in ok:
            if not s.get("include_intercept", True):
                lines.append(f"零截距设定：β={s['beta']:.3f}，基准贡献 {_pct(s['benchmark_contribution'])}，"
                             f"未解释部分 {_pct(s['unexplained_return'])}，p={s['p_value']:.3f}。")
        for s in ok:
            if s["benchmark"] == "industry":
                lines.append(f"改用行业基准（{cfg.get('industry_name', '行业指数')}）：基准贡献 {_pct(s['benchmark_contribution'])}，"
                             f"未解释部分 {_pct(s['unexplained_return'])}，p={s['p_value']:.3f}。")
    return lines


def _write_markdown(case: Case, specs: list[dict], reversals: list[dict], alpha_level: float,
                    narrative: list[str]) -> None:
    lines = [
        "# 敏感性与稳健性",
        "",
        "每个设定都写入 `specification_ledger.csv`（`adopted=false`）。主设定标记为 `adopted=true`。",
        "",
        "| 设定 | 窗口 | 基准 | 标准误 | 样本量 | 样本区间 | β（区间） | 基准贡献 | 未解释部分 | p 值 | 状态 | 与主设定比较 |",
        "| --- | ---: | --- | --- | ---: | --- | --- | ---: | ---: | ---: | --- | --- |",
    ]
    for s in specs:
        name = s.get("rationale", "")
        if s["status"] != "ok":
            lines.append(f"| {name} | {s['window']} | {s['benchmark']} | {s['se_type']} | — | — | — | — | — | — | 跳过：{s.get('reason', '')} | — |")
            continue
        beta = f"{s['beta']:.3f}（{s['beta_ci_low']:.3f}, {s['beta_ci_high']:.3f}）"
        cmp_txt = "与主设定一致"
        if s.get("sign_flip") and s.get("significance_flip"):
            cmp_txt = "方向与显著性均变化"
        elif s.get("sign_flip"):
            cmp_txt = "方向相反"
        elif s.get("significance_flip"):
            cmp_txt = "显著性变化"
        sample_txt = f"{s.get('sample_start', '—')} 至 {s.get('sample_end', '—')}"
        lines.append(
            f"| {name} | {s['window']} | {s['benchmark']} | {s['se_type']} | {s['n']} | {sample_txt} | {beta} | "
            f"{_pct(s['benchmark_contribution'])} | {_pct(s['unexplained_return'])} | {s['p_value']:.4f} | 完成 | {cmp_txt} |")
    notes = [f"- {s['rationale']}：{s['notes']}" for s in specs if s["status"] == "ok" and s.get("notes")]
    if notes:
        lines += ["", "样本选择说明："] + notes
    lines += ["", "## 结论", ""]
    lines += [f"- {t}" for t in narrative] if narrative else ["- （无可比较的设定）"]
    lines.append("")
    lines.append("按设计稿要求：结论随合理设定反转时，应查明原因并如实披露，不得为得到显著结果反复调整设定。"
                 if reversals else "按设计稿要求：所有尝试过的设定都保留在记录表中，未采用或跳过的设定不被删除。")
    lines.append("")
    case.sensitivity_path.write_text("\n".join(lines), encoding="utf-8")
