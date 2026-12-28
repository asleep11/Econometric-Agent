"""Automated 3-Agent Independent Review engine.

Mirrors the three roles in `.claude/agents/`:
- `data-auditor` (`audit_data`)
- `compute-verifier` (`verify_compute`)
- `method-reviewer` (`review_methods`)

Every finding points to a concrete artifact field with severity (blocking | warning | note).
"""
from __future__ import annotations

import json
import re
from datetime import datetime, timezone

import numpy as np
import pandas as pd

from . import estimate, integrate, schemas, snapshots
from .case import Case

_AUTO_START = "<!-- auto-review-start -->"
_AUTO_END = "<!-- auto-review-end -->"


def _utc_now() -> str:
    return datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")


def audit_data(case: Case) -> dict:
    """Deterministic `data-auditor` checks."""
    findings: list[dict] = []
    checked: list[str] = []
    cfg = case.load_config()
    T = str(cfg.get("event_date", ""))
    req = schemas.read_request(case.request_path) if case.request_path.exists() else pd.DataFrame()
    manifest = schemas.read_manifest(case.manifest_path)
    status = case.read_json(case.data_status_path) if case.data_status_path.exists() else {}

    # 1. Provenance & checksums
    checked.append("provenance_sha256")
    for _, r in manifest[manifest["status"] == "ok"].iterrows():
        sid = str(r["snapshot_id"])
        snap_file = case.snapshots_dir / sid / "data.parquet"
        if not snap_file.exists():
            findings.append({
                "severity": "blocking", "claim": f"{r['variable']} snapshot {sid}",
                "evidence": f"file missing: {snap_file}", "stage": "fetch",
            })
            continue
        actual = schemas.sha256_file(snap_file)
        if r.get("file_checksum") and actual != r["file_checksum"]:
            findings.append({
                "severity": "blocking", "claim": f"{r['variable']} checksum {sid}",
                "evidence": f"expected {r['file_checksum'][:12]} != actual {actual[:12]}",
                "stage": "fetch",
            })

    # 2. Symbol identity against request & meta.json
    checked.append("symbol_identity")
    if not req.empty:
        for _, rr in req.iterrows():
            var = str(rr["variable"])
            req_inst = str(rr["instrument"]).strip().upper()
            mrow = schemas.latest_ok_manifest_row(manifest, var, instrument=req_inst)
            if mrow is None:
                other = schemas.latest_ok_manifest_row(manifest, var)
                if other is not None:
                    findings.append({
                        "severity": "blocking" if bool(rr["required"]) else "warning",
                        "claim": f"{var} requested {req_inst}",
                        "evidence": f"manifest has only {other['instrument']}", "stage": "fetch",
                    })
                continue
            frame, meta = snapshots.load_snapshot(case.snapshots_dir, mrow["snapshot_id"])
            meta_inst = str(meta.get("instrument") or "").strip().upper()
            if meta_inst and meta_inst != req_inst:
                findings.append({
                    "severity": "blocking", "claim": f"{var} snapshot meta.instrument",
                    "evidence": f"requested {req_inst} != meta {meta_inst}", "stage": "fetch",
                })
            nonpos = int((frame["close"].dropna() <= 0).sum()) if len(frame) else 0
            if nonpos:
                findings.append({
                    "severity": "blocking", "claim": f"{var} positive closes",
                    "evidence": f"found {nonpos} non-positive close values", "stage": "fetch",
                })

    # 3. Look-ahead leakage & return spot-check
    checked.append("lookahead_and_returns")
    if case.sample_path.exists():
        sample = pd.read_parquet(case.sample_path)
        if not sample.empty and (sample["end_date"] > T).any():
            findings.append({
                "severity": "blocking", "claim": "sample end_date <= T",
                "evidence": f"found row with end_date={sample['end_date'].max()} > {T}",
                "stage": "integrate",
            })
        srow = schemas.latest_ok_manifest_row(manifest, "stock_return")
        if srow is not None and not sample.empty:
            sframe, _ = snapshots.load_snapshot(case.snapshots_dir, srow["snapshot_id"])
            cmap = dict(zip(sframe["date"], sframe["close"]))
            dmap = dict(zip(sframe["date"], sframe["dividend"]))
            basis = str(cfg.get("price_basis", "price_return"))
            spot_rows = sample.tail(min(5, len(sample)))
            for _, sr in spot_rows.iterrows():
                p0, p1 = cmap.get(sr["start_date"]), cmap.get(sr["end_date"])
                if p0 is None or p1 is None or p0 <= 0:
                    continue
                exp = (p1 + float(dmap.get(sr["end_date"], 0.0))) / p0 - 1.0 if basis == "total_return" else p1 / p0 - 1.0
                if abs(float(sr["stock_return"]) - exp) > 1e-10:
                    findings.append({
                        "severity": "blocking",
                        "claim": f"stock_return on {sr['start_date']}..{sr['end_date']}",
                        "evidence": f"sample={sr['stock_return']:.12f} != recomputed={exp:.12f}",
                        "stage": "integrate",
                    })
        exclusions = schemas.read_exclusions(case.exclusions_path)
        if not exclusions.empty and not sample.empty:
            susp_dates = set()
            if case.integration_summary_path.exists():
                susp_dates = set(case.read_json(case.integration_summary_path).get("stock_non_trading_days", []))
            for sd in susp_dates:
                touched = ((sample["start_date"] == sd) | (sample["end_date"] == sd) |
                           ((sample["start_date"] < sd) & (sample["end_date"] > sd)))
                if touched.any():
                    findings.append({
                        "severity": "blocking", "claim": f"suspension exclusion {sd}",
                        "evidence": f"sample retains interval touching {sd}", "stage": "integrate",
                    })

    # 4. Event timing recomputation
    checked.append("event_timing")
    if case.events_input_path.exists():
        ev_in = pd.read_csv(case.events_input_path, dtype=str, keep_default_na=False)
        if not ev_in.empty and case.events_aligned_path.exists():
            aligned = schemas.read_events_aligned(case.events_aligned_path)
            srow = schemas.latest_ok_manifest_row(manifest, "stock_return")
            cal = []
            if srow is not None:
                sf, _ = snapshots.load_snapshot(case.snapshots_dir, srow["snapshot_id"])
                cal = sorted(sf["date"].tolist())
            recomp = integrate.align_events(ev_in, cal, T, tz_name=cfg.get("timezone", "Asia/Shanghai"),
                                            close_time=cfg.get("close_time", "15:00"))
            if len(recomp) != len(aligned):
                findings.append({
                    "severity": "warning", "claim": "events_aligned row count",
                    "evidence": f"aligned={len(aligned)} != recomputed={len(recomp)}", "stage": "integrate",
                })
            unk = int((aligned["relation"] == "time_unknown").sum()) if len(aligned) else 0
            if unk:
                findings.append({
                    "severity": "note", "claim": "events lacking exact clock time",
                    "evidence": f"{unk} announcement(s) marked time_unknown (excluded from day-T attribution)",
                    "stage": "fetch-news",
                })
        elif ev_in.empty:
            findings.append({
                "severity": "note", "claim": "inputs/events.csv empty",
                "evidence": "0 announcements supplied; news timing check is vacuous", "stage": "fetch-news",
            })

    # Verify extended artifacts stay synchronized with current event_date and events_aligned.csv
    checked.append("extended_artifact_sync")
    if case.extended_dir.exists():
        events_al = schemas.read_events_aligned(case.events_aligned_path)
        cur_same = int((events_al["relation"] == "same_session").sum()) if len(events_al) else 0
        cur_after = int((events_al["relation"] == "after_event").sum()) if len(events_al) else 0
        cur_unk = int((events_al["relation"] == "time_unknown").sum()) if len(events_al) else 0
        for ej in sorted(case.extended_dir.glob("*.json")):
            try:
                ep = json.loads(ej.read_text(encoding="utf-8"))
            except Exception:  # noqa: BLE001
                continue
            if str(ep.get("event_date") or "") and str(ep.get("event_date")) != T:
                findings.append({
                    "severity": "blocking", "claim": f"extended/{ej.name} event_date sync",
                    "evidence": f"{ej.name} event_date={ep.get('event_date')} != config={T}",
                    "stage": "analyze",
                })
            if ej.name == "did.json":
                if (int(ep.get("same_session_events", -1)) != cur_same
                        or int(ep.get("after_event_events", -1)) != cur_after
                        or int(ep.get("time_unknown_events", -1)) != cur_unk):
                    findings.append({
                        "severity": "blocking", "claim": "extended/did.json synchronized with events_aligned.csv",
                        "evidence": (
                            f"did.json=({ep.get('same_session_events')},{ep.get('after_event_events')},{ep.get('time_unknown_events')}) "
                            f"!= events_aligned=({cur_same},{cur_after},{cur_unk})"
                        ),
                        "stage": "did",
                    })

    # 5. Status honesty
    checked.append("status_honesty")
    if not status:
        findings.append({
            "severity": "blocking", "claim": "data_status.json present",
            "evidence": "data_status.json missing", "stage": "validate",
        })
    elif status.get("event_date") != T:
        findings.append({
            "severity": "blocking", "claim": "data_status event_date matches config",
            "evidence": f"status={status.get('event_date')} != config={T}", "stage": "validate",
        })

    blocking = sum(1 for f in findings if f["severity"] == "blocking")
    verdict = "AUDIT CLEAN" if blocking == 0 else f"AUDIT BLOCKED ({blocking} blocking)"
    return {"agent": "data-auditor", "verdict": verdict, "blocking": blocking, "checked": checked, "findings": findings}


def verify_compute(case: Case) -> dict:
    """Deterministic `compute-verifier` checks."""
    findings: list[dict] = []
    checked_numbers = 0
    cfg = case.load_config()
    if not case.ledger_path.exists() or not case.sample_path.exists():
        return {
            "agent": "compute-verifier",
            "verdict": "UNVERIFIED (missing ledger or sample)",
            "blocking": 1, "checked_numbers": 0,
            "findings": [{"severity": "blocking", "claim": "artifacts exist",
                          "evidence": "missing specification_ledger.csv or analysis_sample.parquet",
                          "stage": "estimate"}],
        }

    ledger = schemas.read_ledger(case.ledger_path)
    sample = pd.read_parquet(case.sample_path)
    status = case.read_json(case.data_status_path) if case.data_status_path.exists() else {}
    composite = str(status.get("composite_snapshot_id", ""))
    if status.get("status") == "pause":
        findings.append({
            "severity": "blocking", "claim": "data_status != pause",
            "evidence": "status is pause; estimates must not be delivered", "stage": "validate",
        })

    # Verify active batch rows (latest adopted row + matching batch_id)
    adopted = ledger[ledger["adopted"] & (ledger["status"] == "ok")]
    if adopted.empty:
        findings.append({
            "severity": "blocking", "claim": "adopted row exists",
            "evidence": "no adopted=True ok row in specification_ledger.csv", "stage": "estimate",
        })
        return {"agent": "compute-verifier", "verdict": "UNVERIFIED (no adopted row)", "blocking": 1,
                "checked_numbers": 0, "findings": findings}

    main_row = adopted.iloc[-1]
    bid = str(main_row.get("batch_id", "")).strip()
    batch = ledger[(ledger["batch_id"].astype(str) == bid) & (ledger["status"] == "ok")] if bid else ledger[ledger["status"] == "ok"]

    for _, row in batch.iterrows():
        model = str(row.get("model", "ols"))
        win = int(row["window"])
        se_t = str(row["se_type"])
        lag_val = row.get("se_lag")
        maxlags = int(float(lag_val)) if (lag_val is not None and pd.notna(lag_val) and np.isfinite(float(lag_val))) else None
        incl = bool(row.get("include_intercept", True))
        if model == "ols_two_factor":
            f2 = str(row["benchmark"]).split("+", 1)[-1]
            rf = estimate.fit_two_factor_ols(sample, window=win, factor2=f2, se_type=se_t, hac_maxlags=maxlags)
            pairs = [
                ("beta", rf["beta_market"]), ("beta_se", rf["beta_market_se"]),
                ("alpha", rf["alpha"]), ("r2", rf["r2"]),
                ("benchmark_contribution", rf["benchmark_contribution"]),
                ("unexplained_return", rf["unexplained_return"]), ("p_value", rf["p_value"]),
                ("residual_percentile", rf["residual_percentile"]),
            ]
            ident = rf["market_contribution"] + rf["factor2_contribution"] + rf["intercept_contribution"] + rf["unexplained_return"]
        else:
            fit = estimate.fit_ols(sample, window=win, benchmark=str(row["benchmark"]),
                                   se_type=se_t, hac_maxlags=maxlags, include_intercept=incl)
            dec = estimate.decompose(fit, sample, str(row["benchmark"]), float(cfg.get("alpha_level", 0.05)))
            pairs = [
                ("beta", fit["beta"]), ("beta_se", fit["beta_se"]),
                ("r2", fit["r2"]),
                ("benchmark_contribution", dec["benchmark_contribution"]),
                ("intercept_contribution", dec["intercept_contribution"]),
                ("unexplained_return", dec["unexplained_return"]),
                ("p_value", dec["p_value"]),
                ("residual_percentile", dec["residual_percentile"]),
            ]
            if incl:
                pairs.append(("alpha", fit["alpha"]))
            ident = float(row["benchmark_contribution"]) + float(row["intercept_contribution"]) + float(row["unexplained_return"])

        for col, expected in pairs:
            actual = float(row[col])
            checked_numbers += 1
            if not (np.isfinite(actual) and np.isfinite(expected) and abs(actual - expected) < 1e-9):
                findings.append({
                    "severity": "blocking",
                    "claim": f"{row['run_id']}.{col}",
                    "evidence": f"ledger={actual} != recomputed={expected}",
                    "stage": "estimate",
                })
        # Additive identity
        checked_numbers += 1
        if abs(ident - float(row["actual_return"])) > 1e-9:
            findings.append({
                "severity": "blocking",
                "claim": f"{row['run_id']} decomposition identity",
                "evidence": f"sum={ident} != actual={row['actual_return']}",
                "stage": "estimate",
            })
        if composite and str(row["snapshot_id"]) != composite:
            findings.append({
                "severity": "warning", "claim": f"{row['run_id']} snapshot_id",
                "evidence": f"ledger={row['snapshot_id']} != current={composite}",
                "stage": "estimate",
            })

    # Verify report.md contains exact rounded headline figures
    if case.report_path.exists():
        md = case.report_path.read_text(encoding="utf-8")
        tokens = [
            ("beta", f"{float(main_row['beta']):.3f}"),
            ("actual_return", f"{float(main_row['actual_return']) * 100:+.2f}%"),
            ("benchmark_contribution", f"{float(main_row['benchmark_contribution']) * 100:+.2f} 个百分点"),
            ("unexplained_return", f"{float(main_row['unexplained_return']) * 100:+.2f} 个百分点"),
            ("p_value", f"{float(main_row['p_value']):.3f}"),
        ]
        for label, tok in tokens:
            checked_numbers += 1
            if tok not in md:
                findings.append({
                    "severity": "warning", "claim": f"report.md matches {label}={tok}",
                    "evidence": f"exact string {tok!r} not found in report.md", "stage": "report",
                })

    blocking = sum(1 for f in findings if f["severity"] == "blocking")
    verdict = f"VERIFIED: all {checked_numbers} numbers reproduced" if blocking == 0 else f"VERIFY FAILED ({blocking} blocking)"
    return {
        "agent": "compute-verifier", "verdict": verdict,
        "blocking": blocking, "checked_numbers": checked_numbers, "findings": findings,
    }


def review_methods(case: Case) -> dict:
    """Deterministic `method-reviewer` checks."""
    findings: list[dict] = []
    cfg = case.load_config()
    md = case.report_path.read_text(encoding="utf-8") if case.report_path.exists() else ""

    if not case.research_spec_path.exists():
        findings.append({
            "severity": "note", "claim": "research_spec.md present",
            "evidence": "file not yet authored", "stage": "understand-question",
        })
    if not case.identification_path.exists():
        findings.append({
            "severity": "note", "claim": "identification.md present",
            "evidence": "file not yet authored", "stage": "select-model",
        })

    if case.ledger_path.exists():
        ledger = schemas.read_ledger(case.ledger_path)
        adopted = ledger[ledger["adopted"] & (ledger["status"] == "ok")]
        if not adopted.empty:
            main = adopted.iloc[-1]
            bid = str(main.get("batch_id", "")).strip()
            batch = ledger[(ledger["batch_id"].astype(str) == bid) & (ledger["status"] == "ok")] if bid else ledger[ledger["status"] == "ok"]
            ind = batch[batch["benchmark"] == "industry"]
            if not ind.empty:
                if np.sign(float(ind.iloc[-1]["unexplained_return"])) != np.sign(float(main["unexplained_return"])):
                    if "方向相反" not in md:
                        findings.append({
                            "severity": "blocking", "claim": "benchmark sign reversal disclosed",
                            "evidence": "industry residual flips sign vs main but report.md omits '方向相反'",
                            "stage": "report",
                        })
                if "重叠" not in md and "overlap" not in md.lower():
                    findings.append({
                        "severity": "warning", "claim": "industry mechanical overlap disclosed",
                        "evidence": "industry benchmark used without overlap caveat in report.md",
                        "stage": "report",
                    })
            win_rows = batch[(batch["benchmark"] == "market") & (batch["include_intercept"]) & (batch["se_type"] == main["se_type"])]
            if len(win_rows) >= 2:
                ws = win_rows.sort_values("window")
                lo_r, hi_r = ws.iloc[0], ws.iloc[-1]
                non_ov = (lo_r["beta_ci_high"] < hi_r["beta_ci_low"]) or (hi_r["beta_ci_high"] < lo_r["beta_ci_low"])
                if non_ov and "不重叠" not in md:
                    findings.append({
                        "severity": "warning", "claim": "beta window instability disclosed",
                        "evidence": "60d/250d beta CIs do not overlap, but report.md omits '不重叠'",
                        "stage": "report",
                    })

    # Causal over-claiming scan (ignore negated clauses)
    overclaim_patterns = [
        r"(新闻|公告|消息).{0,6}(导致了|造成了|引发了)",
        r"(证明|证实)了?因果",
        r"100%\s*(确定|归因)",
    ]
    for line in md.splitlines():
        if any(neg in line for neg in ("不能", "不是", "无法", "并不", "不等于", "不回答", "不认定", "未")):
            continue
        for pat in overclaim_patterns:
            if re.search(pat, line):
                findings.append({
                    "severity": "warning", "claim": f"potential causal overclaim: {line.strip()[:80]}",
                    "evidence": f"matched pattern {pat}", "stage": "explain-results",
                })

    blocking = sum(1 for f in findings if f["severity"] == "blocking")
    verdict = (
        "METHOD OK: identification boundaries, sensitivity disclosures, and non-causal wording checked"
        if blocking == 0
        else f"METHOD BLOCKED ({blocking} blocking)"
    )
    return {"agent": "method-reviewer", "verdict": verdict, "blocking": blocking, "findings": findings}


def run_full_review(case: Case, *, preserve_existing: bool = True, llm_commentary: str = "") -> dict:
    """Execute 3 deterministic Python rule suites (`data`, `compute`, `method`), persist `auto_review.json`, and update `review_report.md`."""
    return save_review(case,(audit_data(case),verify_compute(case),review_methods(case)),
                       preserve_existing=preserve_existing,llm_commentary=llm_commentary)


def save_review(case: Case, results: tuple[dict,dict,dict], *, preserve_existing=True, llm_commentary="") -> dict:
    """Single writer for both CLI review and parallel graph review."""
    cfg = case.load_config()
    d_res,c_res,m_res=results
    total_blocking = d_res["blocking"] + c_res["blocking"] + m_res["blocking"]

    batch_id = ""
    if case.ledger_path.exists():
        ldg = schemas.read_ledger(case.ledger_path)
        ad = ldg[ldg["adopted"] & (ldg["status"] == "ok")]
        if not ad.empty:
            bid = str(ad.iloc[-1].get("batch_id", "")).strip()
            batch_id = bid if bid else str(ad.iloc[-1]["run_id"])

    covered_scope = [
        "快照 SHA-256 与证券代码一致性",
        "收益公式抽检、停牌排除与无前视检查",
        "公告时分对齐（15:00 Asia/Shanghai 与 time_unknown）",
        "当前批次 OLS / 双因子回归重拟合与加总恒等式（1e-9）",
        "基准反转/重叠披露与因果措辞规则扫描",
        "extended/*.json 与当前事件日及 events_aligned.csv 同步校验",
    ]
    uncovered_scope = [
        "本复核为三组确定性 Python 规则检查，并非三个独立外部大模型审稿",
        "不核验第三方行情数据源本身的历史修正或再分发授权",
        "不自动核验公告正文中的预期差/经济实质或未纳入的宏观混淆因子",
    ]

    payload = {
        "case_id": cfg.get("case_id"),
        "event_date": str(cfg.get("event_date") or ""),
        "batch_id": batch_id,
        "reviewed_at": _utc_now(),
        "review_mode": "deterministic_rule_engine",
        "overall_pass": total_blocking == 0,
        "total_blocking": total_blocking,
        "covered_scope": covered_scope,
        "uncovered_scope": uncovered_scope,
        "data_auditor": d_res,
        "compute_verifier": c_res,
        "method_reviewer": m_res,
        "llm_commentary": llm_commentary,
    }
    case.write_json(case.auto_review_path, payload)

    block_lines = [
        _AUTO_START,
        f"## 自动三类规则复核记录（{payload['reviewed_at']}）",
        "",
        "> 复核模式：`deterministic_rule_engine`（三组确定性 Python 规则检查，非三个独立外部模型审稿）。",
        "",
        "| 规则组 | 结论 | 阻塞项 | 意见总数 |",
        "| --- | --- | ---: | ---: |",
        f"| `data-auditor` | {d_res['verdict']} | {d_res['blocking']} | {len(d_res['findings'])} |",
        f"| `compute-verifier` | {c_res['verdict']} | {c_res['blocking']} | {len(c_res['findings'])} |",
        f"| `method-reviewer` | {m_res['verdict']} | {m_res['blocking']} | {len(m_res['findings'])} |",
        "",
        "**已覆盖范围**：" + "；".join(covered_scope) + "。",
        "",
        "**未覆盖范围**：" + "；".join(uncovered_scope) + "。",
        "",
    ]
    all_findings = []
    for role_res in (d_res, c_res, m_res):
        for f in role_res["findings"]:
            all_findings.append((role_res["agent"], f))
    if all_findings:
        block_lines += ["| Agent | 级别 | 检查项 | 证据 | 建议阶段 |", "| --- | --- | --- | --- | --- |"]
        for ag, f in all_findings:
            ev = str(f["evidence"]).replace("|", "\\|").replace("\n", " ")
            cl = str(f["claim"]).replace("|", "\\|").replace("\n", " ")
            block_lines.append(f"| `{ag}` | {f['severity']} | {cl} | {ev} | `{f['stage']}` |")
    else:
        block_lines.append("- 无阻塞、警告或异常提示。")
    if llm_commentary.strip():
        block_lines += ["", "### 模型补充审稿意见", "", llm_commentary.strip()]
    block_lines += ["", _AUTO_END, ""]
    block_md = "\n".join(block_lines)

    if preserve_existing and case.review_report_path.exists():
        orig = case.review_report_path.read_text(encoding="utf-8")
        if _AUTO_START in orig and _AUTO_END in orig:
            pre = orig.split(_AUTO_START)[0].rstrip()
            post = orig.split(_AUTO_END, 1)[1].lstrip()
            updated = pre + "\n\n" + block_md + ("\n" + post if post else "")
        else:
            updated = orig.rstrip() + "\n\n---\n\n" + block_md
        case.review_report_path.write_text(updated, encoding="utf-8")
    else:
        header = f"# 复核报告 — {payload['case_id']}\n\n"
        case.review_report_path.write_text(header + block_md, encoding="utf-8")

    return payload
