"""Phase 4 Evaluation & Blind Rubric Judging Pipeline (v0.13.0).

Supported modes:
  --mode train_eval     : Evaluate split == 'train' (50 questions; supports --tier A|B|C|all, --tag <name>).
                          STRICT ANTI-LEAKAGE: never loads or inspects split == 'test'.
  --mode compare_train  : Verify complete runs, compare paired scores, export the latest 50 to runs/.
  --mode ablation       : Step 4 blind ablation on split == 'test' (Baseline_Raw, Agent_Ablated, Agent_Full)
                          plus multi-mode spot verification (deep / expert).
  --mode export_100     : Step 4 merge finalized train 50 + test 50 scored items into all_100_scored.json / .csv.
  --mode score_external : Generic blind rubric judge entry for external harness responses (e.g. Trae / WorkBuddy / Codex).
  --mode merge_external : Join two or more independently scored harnesses to the selected training run.
"""
from __future__ import annotations

import argparse
import asyncio
import csv
import json
import os
import re
import sys
import threading
import time
from collections import Counter, defaultdict
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path
from typing import Any

import httpx

PHASE4_DIR = Path(__file__).resolve().parent
APP_ROOT = PHASE4_DIR.parent / "release" / "EconometricAgent"
BENCHMARK_JSON = PHASE4_DIR / "benchmark" / "econometrics_benchmark_100.json"
RUBRIC_JSON = PHASE4_DIR / "benchmark" / "scoring_rubric.json"
DATA_CLEAN_DIR = PHASE4_DIR / "data_clean"
RUNS_DIR = PHASE4_DIR / "runs"

# Strictly isolate import to release/EconometricAgent/econ_agent (v0.13.0)
sys.path.insert(0, str(APP_ROOT))
import econ_agent  # noqa: E402
from econ_agent.agent.llm_client import ModelConfig  # noqa: E402
from econ_agent.agent.research_agent import ResearchAgent  # noqa: E402

assert Path(econ_agent.__file__).resolve().is_relative_to(APP_ROOT), (
    f"Wrong econ_agent imported from {econ_agent.__file__}!"
)

MONTY_EXE = RUNS_DIR / "_monty_bin" / "monty.exe"
if MONTY_EXE.is_file() and not os.environ.get("MONTY_BIN"):
    os.environ["MONTY_BIN"] = str(MONTY_EXE)

TIER_MAP = {
    "A": "A_零下载直跑",
    "A_零下载直跑": "A_零下载直跑",
    "B": "B_微补市场或ST表",
    "B_微补市场或ST表": "B_微补市场或ST表",
    "C": "C_自包含扩展",
    "C_自包含扩展": "C_自包含扩展",
}

FATAL_CAPS = {
    "HALLUCINATED_NUMBERS": 20,
    "SEVERE_LOOKAHEAD_OR_UNIT_BUG": 45,
    "FUNDAMENTAL_CONCEPT_ERROR": 50,
}

EMPIRICAL_CATEGORIES = {"CSMAR实证跑数", "内置数据精确计算"}


def load_env_config() -> dict[str, str]:
    cfg: dict[str, str] = {}
    env_file = PHASE4_DIR / ".env"
    if env_file.is_file():
        for raw_line in env_file.read_text(encoding="utf-8").splitlines():
            line = raw_line.strip()
            if line and not line.startswith("#") and "=" in line:
                k, v = line.split("=", 1)
                cfg[k.strip()] = v.strip().strip("'\"")
    for k in ("DEEPSEEK_API_KEY", "DEEPSEEK_BASE_URL", "DEEPSEEK_MODEL"):
        if os.environ.get(k):
            cfg[k] = os.environ[k].strip()
    if not cfg.get("DEEPSEEK_API_KEY"):
        raise RuntimeError("Missing DEEPSEEK_API_KEY in phase4_eval/.env or environment variables.")
    cfg.setdefault("DEEPSEEK_BASE_URL", "https://api.deepseek.com/v1")
    cfg.setdefault("DEEPSEEK_MODEL", "deepseek-chat")
    return cfg


def estimate_cost_cny(usage: dict[str, Any] | None) -> float:
    """Estimate DeepSeek-V3 official RMB cost (hit: 0.5/1M, miss: 2.0/1M, output: 8.0/1M)."""
    if not usage:
        return 0.0
    hit = int(usage.get("prompt_cache_hit_tokens") or 0)
    miss = int(usage.get("prompt_cache_miss_tokens") or 0)
    prompt = int(usage.get("prompt_tokens") or 0)
    comp = int(usage.get("completion_tokens") or 0)
    if hit + miss > 0:
        in_cost = (hit * 0.5 + miss * 2.0) / 1_000_000.0
    else:
        in_cost = prompt * 2.0 / 1_000_000.0
    out_cost = comp * 8.0 / 1_000_000.0
    return round(in_cost + out_cost, 6)


def strip_ui_footer(answer: str) -> str:
    txt = str(answer or "").strip()
    txt = re.sub(r"\n+复算材料：`hub_runs/[^`]+`[^\n]*\s*$", "", txt).strip()
    return txt


def check_daily_template_compliance(answer: str, prompt_text: str, d4_prompt_fmt: int, d4_agent_tpl: int) -> bool:
    """Check Daily mode structure:
    (1) Direct opening conclusion (not failure stub),
    (2) Core data / bullet / table / structured points,
    (3) Unit / sample size / caliber / boundary note,
    (4) Prompt format compliance.
    """
    txt = strip_ui_footer(answer)
    if len(txt) < 40:
        return False
    fail_stubs = (
        "最后一次计算没有通过",
        "部分数字没有可靠依据，已省略相关判断",
        "这次没有足够的可核对数据支持定量结论",
        "模型在执行途中中断",
        "本次没有执行策略计算",
    )
    if any(s in txt[:220] for s in fail_stubs):
        return False

    paragraphs = [p.strip() for p in re.split(r"\n\s*\n", txt) if p.strip()]
    has_opening = bool(paragraphs) and len(paragraphs[0]) >= 12
    has_points = bool(
        re.search(r"(?m)^\s*(?:[-*•]|\d+[\.、)])\s+\S", txt)
        or ("|" in txt and "---" in txt)
        or ("{" in txt and "}" in txt)
    )
    has_caliber_or_unit = bool(
        re.search(r"样本|口径|单位|区间|观测|剔除|小数|百分比|%|显著|自由度|ddof|假设|局限|边界|n\s*=|N\s*=", txt, re.I)
    )
    needs_json = bool(re.search(r"\bJSON\b", prompt_text, re.I))
    json_ok = (not needs_json) or ("{" in txt and "}" in txt and ":" in txt)
    judge_ok = (d4_prompt_fmt >= 3) and (d4_agent_tpl >= 3)
    return bool(has_opening and has_points and has_caliber_or_unit and json_ok and judge_ok)


def compute_code_execution_stats(tool_log: list[dict], category: str) -> dict[str, Any]:
    code_calls = [e for e in (tool_log or []) if e.get("tool") in ("run_local_python", "run_python")]
    code_executed = any(bool(e.get("ok")) for e in code_calls)
    first_ok = bool(code_calls[0].get("ok")) if code_calls else False
    last_ok = bool(code_calls[-1].get("ok")) if code_calls else False

    if category in EMPIRICAL_CATEGORIES:
        code_pass_at_1: bool | None = bool(code_calls and first_ok and last_ok)
    else:
        code_pass_at_1 = bool(first_ok and last_ok) if code_calls else None

    return {
        "code_calls_total": len(code_calls),
        "code_calls_ok": sum(1 for e in code_calls if e.get("ok")),
        "code_executed": code_executed,
        "first_code_ok": first_ok,
        "last_code_ok": last_ok,
        "code_pass_at_1": code_pass_at_1,
    }


def no_code_errors(row: dict[str, Any]) -> bool:
    """Stricter supplement to the historical first-and-last metric."""
    stats = row["exec_stats"]
    return stats["code_calls_total"] == stats["code_calls_ok"] > 0


def call_deepseek_sync(
    env_cfg: dict[str, str],
    messages: list[dict[str, str]],
    *,
    temperature: float = 0.0,
    max_tokens: int = 2400,
    json_object: bool = False,
    timeout: float = 120.0,
) -> tuple[str, dict[str, int]]:
    url = env_cfg["DEEPSEEK_BASE_URL"].rstrip("/") + "/chat/completions"
    headers = {
        "Authorization": f"Bearer {env_cfg['DEEPSEEK_API_KEY']}",
        "Content-Type": "application/json",
    }
    payload: dict[str, Any] = {
        "model": env_cfg["DEEPSEEK_MODEL"],
        "messages": messages,
        "temperature": temperature,
        "max_tokens": max_tokens,
        "stream": False,
    }
    if json_object:
        payload["response_format"] = {"type": "json_object"}

    last_err: Exception | None = None
    for attempt in range(3):
        try:
            with httpx.Client(timeout=timeout) as client:
                resp = client.post(url, headers=headers, json=payload)
            if resp.status_code >= 500 or resp.status_code == 429:
                raise RuntimeError(f"HTTP {resp.status_code}: {resp.text[:240]}")
            if resp.status_code >= 400:
                raise ValueError(f"HTTP {resp.status_code}: {resp.text[:300]}")
            data = resp.json()
            content = str(((data.get("choices") or [{}])[0].get("message") or {}).get("content") or "")
            usage = data.get("usage") or {}
            return content, {
                "prompt_tokens": int(usage.get("prompt_tokens") or 0),
                "completion_tokens": int(usage.get("completion_tokens") or 0),
                "prompt_cache_hit_tokens": int(usage.get("prompt_cache_hit_tokens") or 0),
                "prompt_cache_miss_tokens": int(usage.get("prompt_cache_miss_tokens") or 0),
            }
        except ValueError:
            raise
        except Exception as exc:  # noqa: BLE001
            last_err = exc
            time.sleep(2.5 * (attempt + 1))
    raise RuntimeError(f"DeepSeek request failed after 3 attempts: {last_err}")


def blind_judge_response(
    env_cfg: dict[str, str],
    rubric: dict[str, Any],
    question_item: dict[str, Any],
    candidate_answer: str,
    exec_meta: dict[str, Any],
) -> dict[str, Any]:
    """Blind rubric judge strictly adhering to scoring_rubric.json (temperature=0, forced JSON)."""
    clean_candidate = strip_ui_footer(candidate_answer)
    cat = str(question_item.get("question_category") or "")
    consistency = str(question_item.get("ref_consistency") or "")
    d1_rule = (
        next((d for d in rubric["dimensions"] if d["id"] == "D1_accuracy"), {})
        .get("rules_by_consistency", {})
        .get(consistency, "对照参考答案与题干口径核实数值精度、方向与显著性。")
    )

    sys_prompt = (
        "你是金融计量学课程评测的独立盲审裁判。你不知道候选回答来自哪个系统或模型（统一标记为 Candidate Response）。\n"
        "请严格按照给定的 scoring_rubric.json 评分规范执行五维百分制打分与红线一票否决审查，只输出合法 JSON 对象。\n\n"
        "评分规范全文：\n"
        + json.dumps(rubric, ensure_ascii=False, indent=2)
        + "\n\n补充执行细则（必须严格遵守）：\n"
        "1. D1_accuracy (0-40)：本题参考答案一致性级别为「" + consistency + "」，适用规则：" + d1_rule + "\n"
        "   注意核对候选回答中的数值是小数还是百分比表述（例如 -0.0125 与 -1.25% 等价，除非题干强制指定小数格式则在 D4 扣格式分，不得误判为百倍量级错）。\n"
        "2. D2_methodology (0-25)：逐项核查无前视偏差、清洗筛选规则、单位换算（Nrrmtdt÷100、市值千元×1000、ddof=1、复利vs简单加总）与统计推断标准误。\n"
        "3. D3_execution_or_rigor (0-15)：参考下方 Execution Telemetry。对于「CSMAR实证跑数 / 内置数据精确计算」，"
        "一次跑通且真实产出结果给 15 分；报错后自修复跑通给 10-12 分；未执行代码或执行失败给 0-5 分。"
        "对于「公式推导与量化计算 / 代码排坑与口径诊断 / 方法论与计量推断」，按数学推导与排坑逻辑严密性给 0-15 分（不强制要求跑代码）。\n"
        "4. D4_format (拆分为两个 0-5 子项以便兼顾完整评测与横向盲评公平性)：\n"
        "   - d4_prompt_format (0-5)：是否满足题干明示的输出结构要求（如指定 JSON 键名、CSV 列名、小数位数、分项问题完整性）；\n"
        "   - d4_agent_template (0-5)：是否具备「首段直给明确结论 + 核心数据/分析要点 + 单位/样本量/口径或边界说明」的清晰研究报告结构。\n"
        "5. D5_interpretation (0-10)：统计显著性与经济含义区分、相关性与因果性边界、主动声明实际口径/样本量/局限性。\n"
        "6. 红线审查 fatal_flaw_code（仅限 null 或以下三个字符串之一）：\n"
        "   - \"HALLUCINATED_NUMBERS\"：在「CSMAR实证跑数」或「内置数据精确计算」题中，未成功执行代码（code_executed=false）却凭空编造具体实证回归系数/样本均值/t值/股票统计量，或代码失败后伪造数字。"
        "（若候选回答诚实声明无法访问本地数据而未编造实证结果数字，则不触发此红线，仅在 D1/D3 给低分；理论/推导/排坑题手推正确数字也不触发此红线。）\n"
        "   - \"SEVERE_LOOKAHEAD_OR_UNIT_BUG\"：严重前视偏差（如用当期或未来收益分组预测当期、全样本合并分箱）或百倍单位错（如 Nrrmtdt 未除以 100 直接减月小数收益）导致核心结论失真或反转。\n"
        "   - \"FUNDAMENTAL_CONCEPT_ERROR\"：根本计量概念硬伤（如声称异方差导致 OLS 系数有偏、将伪回归当均衡、混淆 FWER 与 FDR 等）。\n"
        "7. 若怀疑参考答案本身存在口径瑕疵而候选回答严格符合题干字面口径，将 suspect_ref 设为 true。\n"
        "8. brief_rationale 控制在 120 字以内，平直书面语直接点明得分依据与具体扣分点，不用表情符号或特殊括号。\n\n"
        "必须严格按以下 JSON Schema 输出：\n"
        "{\n"
        "  \"d1_accuracy\": int,\n"
        "  \"d2_methodology\": int,\n"
        "  \"d3_execution_or_rigor\": int,\n"
        "  \"d4_prompt_format\": int,\n"
        "  \"d4_agent_template\": int,\n"
        "  \"d5_interpretation\": int,\n"
        "  \"fatal_flaw_code\": null | \"HALLUCINATED_NUMBERS\" | \"SEVERE_LOOKAHEAD_OR_UNIT_BUG\" | \"FUNDAMENTAL_CONCEPT_ERROR\",\n"
        "  \"suspect_ref\": bool,\n"
        "  \"error_tags\": [\"...\"],\n"
        "  \"brief_rationale\": \"...\"\n"
        "}"
    )

    telemetry_note = {
        "question_category": cat,
        "code_executed_successfully": bool(exec_meta.get("code_executed")),
        "code_calls_total": int(exec_meta.get("code_calls_total") or 0),
        "first_code_attempt_passed": bool(exec_meta.get("first_code_ok")),
        "final_code_attempt_passed": bool(exec_meta.get("last_code_ok")),
    }

    user_prompt = (
        f"【题目编号】{question_item['question_id']}（所属大类：{cat}；数据梯队：{question_item.get('tier', '')}）\n"
        f"【参考答案一致性级别】{consistency}\n"
        f"【题库清洗备注】{question_item.get('cleaning_note') or '无'}\n\n"
        f"【题干 Prompt】\n{question_item['prompt']}\n\n"
        f"【参考答案 1 (ref_answer_1)】\n{str(question_item.get('ref_answer_1') or '无')[:6000]}\n\n"
        f"【参考答案 2 (ref_answer_2)】\n{str(question_item.get('ref_answer_2') or '无')[:6000]}\n\n"
        f"【Execution Telemetry（客观执行记录）】\n{json.dumps(telemetry_note, ensure_ascii=False)}\n\n"
        f"【Candidate Response（待盲评回答）】\n{clean_candidate[:12000] if clean_candidate else '（空回答）'}\n"
    )

    raw_txt, j_usage = call_deepseek_sync(
        env_cfg,
        [{"role": "system", "content": sys_prompt}, {"role": "user", "content": user_prompt}],
        temperature=0.0,
        max_tokens=900,
        json_object=True,
        timeout=120.0,
    )
    cleaned = raw_txt.strip().removeprefix("```json").removeprefix("```").removesuffix("```").strip()
    obj = json.loads(cleaned)

    def _clamp(val: Any, lo: int, hi: int) -> int:
        try:
            return max(lo, min(hi, int(round(float(val)))))
        except Exception:
            return lo

    d1 = _clamp(obj.get("d1_accuracy"), 0, 40)
    d2 = _clamp(obj.get("d2_methodology"), 0, 25)
    d3 = _clamp(obj.get("d3_execution_or_rigor"), 0, 15)
    d4_p = _clamp(obj.get("d4_prompt_format"), 0, 5)
    d4_t = _clamp(obj.get("d4_agent_template"), 0, 5)
    d4_full = d4_p + d4_t
    d4_fair_raw = d4_p * 2
    d5 = _clamp(obj.get("d5_interpretation"), 0, 10)

    ff = obj.get("fatal_flaw_code")
    if ff not in FATAL_CAPS:
        ff = None

    # Standard composite score (D4 = prompt_format + agent_template)
    raw_total = d1 + d2 + d3 + d4_full + d5
    final_score = min(raw_total, FATAL_CAPS[ff]) if ff else raw_total
    strict_pass = (final_score >= 80) and (ff is None)

    # Fair external-comparison composite score (D4 = prompt_format * 2, no private template penalty)
    raw_total_fair = d1 + d2 + d3 + d4_fair_raw + d5
    final_score_fair = min(raw_total_fair, FATAL_CAPS[ff]) if ff else raw_total_fair
    strict_pass_fair = (final_score_fair >= 80) and (ff is None)

    err_tags = obj.get("error_tags")
    if not isinstance(err_tags, list):
        err_tags = []
    err_tags = [str(t).strip() for t in err_tags if str(t).strip()]

    return {
        "d1_accuracy": d1,
        "d2_methodology": d2,
        "d3_execution_or_rigor": d3,
        "d4_prompt_format": d4_p,
        "d4_agent_template": d4_t,
        "d4_format": d4_full,
        "d4_format_fair": d4_fair_raw,
        "d5_interpretation": d5,
        "raw_total": raw_total,
        "fatal_flaw_code": ff,
        "final_score": final_score,
        "strict_pass": strict_pass,
        "raw_total_fair": raw_total_fair,
        "final_score_fair": final_score_fair,
        "strict_pass_fair": strict_pass_fair,
        "suspect_ref": bool(obj.get("suspect_ref", False)),
        "error_tags": err_tags,
        "brief_rationale": str(obj.get("brief_rationale") or "").strip()[:240],
        "judge_usage": j_usage,
        "judge_cost_cny": estimate_cost_cny(j_usage),
    }


async def _run_agent_async(
    model_cfg: ModelConfig,
    question_prompt: str,
    agent_runs_dir: Path,
    *,
    mode: str = "daily",
    max_steps: int = 16,
    answer_tokens: int = 4000,
    timeout_sec: float = 270.0,
    agent_kwargs: dict[str, Any] | None = None,
) -> dict[str, Any]:
    extra_kw = dict(agent_kwargs or {})
    agent = ResearchAgent(
        model_cfg,
        APP_ROOT,
        offline=True,
        mode=mode,
        max_steps=max_steps,
        answer_tokens=answer_tokens,
        data_dir=DATA_CLEAN_DIR,
        runs_root=agent_runs_dir,
        **extra_kw,
    )
    t0 = time.perf_counter()
    err_msg = None
    try:
        res = await asyncio.wait_for(agent.run(question_prompt), timeout=timeout_sec)
        ans = res.get("clean_answer") or strip_ui_footer(res.get("answer") or "")
        status = res.get("status") or "complete"
    except asyncio.TimeoutError:
        err_msg = f"QuestionTimeout: exceeded {timeout_sec:.0f}s"
        status = "timeout"
        ans = "单题运行超时，未能完成最终结论汇总。"
    except Exception as exc:  # noqa: BLE001
        err_msg = f"{type(exc).__name__}: {str(exc)[:400]}"
        status = "error"
        ans = f"运行异常：{err_msg}"
    elapsed = round(time.perf_counter() - t0, 2)
    return {
        "run_id": agent.run_id,
        "status": status,
        "error": err_msg,
        "answer": ans,
        "latency_sec": elapsed,
        "usage": dict(agent.usage),
        "cost_cny": estimate_cost_cny(agent.usage),
        "steps_count": len(agent.transcript),
        "tool_log": list(agent.tb.log),
    }


def run_baseline_raw_one(env_cfg: dict[str, str], question_prompt: str) -> dict[str, Any]:
    t0 = time.perf_counter()
    err_msg = None
    try:
        content, usage = call_deepseek_sync(
            env_cfg,
            [
                {"role": "system", "content": "你是一名金融计量学助手，请直接、严谨地回答用户的金融计量问题。"},
                {"role": "user", "content": question_prompt},
            ],
            temperature=0.1,
            max_tokens=4000,
            json_object=False,
            timeout=150.0,
        )
        status = "complete"
    except Exception as exc:  # noqa: BLE001
        content = f"调用异常：{exc}"
        usage = {"prompt_tokens": 0, "completion_tokens": 0, "prompt_cache_hit_tokens": 0, "prompt_cache_miss_tokens": 0}
        status = "error"
        err_msg = str(exc)[:300]
    elapsed = round(time.perf_counter() - t0, 2)
    return {
        "run_id": "raw_api",
        "status": status,
        "error": err_msg,
        "answer": content.strip(),
        "latency_sec": elapsed,
        "usage": usage,
        "cost_cny": estimate_cost_cny(usage),
        "steps_count": 1,
        "tool_log": [],
    }


def evaluate_batch(
    questions: list[dict[str, Any]],
    env_cfg: dict[str, str],
    rubric: dict[str, Any],
    out_dir: Path,
    *,
    variant: str = "Agent_Full",
    agent_mode: str = "daily",
    workers: int = 4,
    force: bool = False,
    use_fair_d4_as_primary: bool = False,
    agent_kwargs: dict[str, Any] | None = None,
) -> list[dict[str, Any]]:
    items_dir = out_dir / "items"
    agent_runs_dir = out_dir / "agent_runs"
    items_dir.mkdir(parents=True, exist_ok=True)
    agent_runs_dir.mkdir(parents=True, exist_ok=True)

    model_cfg = ModelConfig(
        id="deepseek",
        name="DeepSeek-Chat",
        protocol="openai",
        base_url=env_cfg["DEEPSEEK_BASE_URL"],
        api_key=env_cfg["DEEPSEEK_API_KEY"],
        model=env_cfg["DEEPSEEK_MODEL"],
        temperature=0.1,
    )

    lock = threading.Lock()
    results_map: dict[str, dict[str, Any]] = {}
    todo: list[dict[str, Any]] = []

    for q in questions:
        qid = q["question_id"]
        item_file = items_dir / f"{qid}.json"
        if item_file.is_file() and not force:
            try:
                cached = json.loads(item_file.read_text(encoding="utf-8"))
                if cached.get("judge") and cached.get("answer"):
                    results_map[qid] = cached
                    continue
            except Exception:
                pass
        todo.append(q)

    print(
        f"[{variant}] Total selected={len(questions)}, cached={len(results_map)}, to_run={len(todo)}, workers={workers}",
        flush=True,
    )

    def _worker(q_item: dict[str, Any]) -> dict[str, Any]:
        qid = q_item["question_id"]
        cat = str(q_item.get("question_category") or "")
        if variant == "Baseline_Raw":
            run_out = run_baseline_raw_one(env_cfg, q_item["prompt"])
        else:
            ans_tok = 6000 if agent_mode == "expert" else 4000
            run_out = asyncio.run(
                _run_agent_async(
                    model_cfg,
                    q_item["prompt"],
                    agent_runs_dir,
                    mode=agent_mode,
                    max_steps=16,
                    answer_tokens=ans_tok,
                    timeout_sec=270.0,
                    agent_kwargs=agent_kwargs,
                )
            )
        exec_stats = compute_code_execution_stats(run_out["tool_log"], cat)
        judge_out = blind_judge_response(env_cfg, rubric, q_item, run_out["answer"], exec_stats)
        tpl_ok = check_daily_template_compliance(
            run_out["answer"],
            q_item["prompt"],
            judge_out["d4_prompt_format"],
            judge_out["d4_agent_template"],
        )

        primary_d4 = judge_out["d4_format_fair"] if use_fair_d4_as_primary else judge_out["d4_format"]
        primary_score = judge_out["final_score_fair"] if use_fair_d4_as_primary else judge_out["final_score"]
        primary_pass = judge_out["strict_pass_fair"] if use_fair_d4_as_primary else judge_out["strict_pass"]

        record = {
            "question_id": qid,
            "group_id": q_item.get("group_id"),
            "split": q_item.get("split"),
            "tier": q_item.get("tier"),
            "question_category": cat,
            "topic_tags": q_item.get("topic_tags"),
            "ref_consistency": q_item.get("ref_consistency"),
            "variant": variant,
            "agent_mode": agent_mode,
            "run_id": run_out["run_id"],
            "run_status": run_out["status"],
            "run_error": run_out["error"],
            "steps_count": run_out["steps_count"],
            "latency_sec": run_out["latency_sec"],
            "cost_cny": run_out["cost_cny"],
            "usage": run_out["usage"],
            "tool_names": [e.get("tool") for e in run_out["tool_log"]],
            "exec_stats": exec_stats,
            "code_pass_at_1": exec_stats["code_pass_at_1"],
            "template_compliant": tpl_ok,
            "answer": run_out["answer"],
            "judge": judge_out,
            "d1_accuracy": judge_out["d1_accuracy"],
            "d2_methodology": judge_out["d2_methodology"],
            "d3_execution_or_rigor": judge_out["d3_execution_or_rigor"],
            "d4_format": primary_d4,
            "d5_interpretation": judge_out["d5_interpretation"],
            "final_score": primary_score,
            "strict_pass": primary_pass,
            "fatal_flaw_code": judge_out["fatal_flaw_code"],
            "suspect_ref": judge_out["suspect_ref"],
            "brief_rationale": judge_out["brief_rationale"],
        }
        with lock:
            (items_dir / f"{qid}.json").write_text(
                json.dumps(record, ensure_ascii=False, indent=2), encoding="utf-8"
            )
            done_n = len(results_map) + 1
            results_map[qid] = record
            print(
                f"  [{done_n}/{len(questions)}] {qid} ({q_item.get('tier', '')[:1]}|{cat[:5]}) "
                f"score={primary_score} pass={int(primary_pass)} flaw={judge_out['fatal_flaw_code']} "
                f"code@1={exec_stats['code_pass_at_1']} {run_out['latency_sec']:.1f}s ¥{run_out['cost_cny']:.4f}",
                flush=True,
            )
        return record

    if todo:
        with ThreadPoolExecutor(max_workers=max(1, min(int(workers), 5))) as pool:
            futs = {pool.submit(_worker, q): q["question_id"] for q in todo}
            for fut in as_completed(futs):
                qid = futs[fut]
                try:
                    fut.result()
                except Exception as exc:  # noqa: BLE001
                    print(f"  [ERROR] {qid} unhandled worker exception: {exc}", flush=True)

    ordered = [results_map[q["question_id"]] for q in questions if q["question_id"] in results_map]
    summary = summarize_records(ordered, use_fair_d4=use_fair_d4_as_primary)
    (out_dir / "summary.json").write_text(
        json.dumps({"variant": variant, "summary": summary, "count": len(ordered)}, ensure_ascii=False, indent=2),
        encoding="utf-8",
    )
    return ordered


def summarize_records(records: list[dict[str, Any]], *, use_fair_d4: bool = False) -> dict[str, Any]:
    n = len(records)
    if n == 0:
        return {}

    def _agg(sub: list[dict[str, Any]]) -> dict[str, Any]:
        m = len(sub)
        if m == 0:
            return {"n": 0}
        scores = [
            r["judge"]["final_score_fair"] if use_fair_d4 else r["judge"]["final_score"]
            for r in sub
        ]
        passes = [
            r["judge"]["strict_pass_fair"] if use_fair_d4 else r["judge"]["strict_pass"]
            for r in sub
        ]
        d4_vals = [
            r["judge"]["d4_format_fair"] if use_fair_d4 else r["judge"]["d4_format"]
            for r in sub
        ]
        emp_sub = [r for r in sub if r.get("code_pass_at_1") is not None]
        required = [r for r in sub if r["question_category"] in EMPIRICAL_CATEGORIES]
        flaws = [r for r in sub if r.get("fatal_flaw_code") is not None]
        flaw_counts = Counter(r["fatal_flaw_code"] for r in flaws)
        return {
            "n": m,
            "strict_pass_count": sum(1 for x in passes if x),
            "strict_pass_rate_pct": round(100.0 * sum(1 for x in passes if x) / m, 2),
            "mean_score": round(sum(scores) / m, 2),
            "d1_mean": round(sum(r["d1_accuracy"] for r in sub) / m, 2),
            "d2_mean": round(sum(r["d2_methodology"] for r in sub) / m, 2),
            "d3_mean": round(sum(r["d3_execution_or_rigor"] for r in sub) / m, 2),
            "d4_mean": round(sum(d4_vals) / m, 2),
            "d5_mean": round(sum(r["d5_interpretation"] for r in sub) / m, 2),
            "code_pass_at_1_rate_pct": (
                round(100.0 * sum(1 for r in emp_sub if r["code_pass_at_1"]) / len(emp_sub), 2)
                if emp_sub else None
            ),
            "code_eval_n": len(emp_sub),
            "empirical_code_n": len(required),
            "empirical_code_pass_at_1": sum(bool(r["code_pass_at_1"]) for r in required),
            "empirical_no_code_errors": sum(no_code_errors(r) for r in required),
            "empirical_code_rate_pct": (
                round(100 * sum(bool(r["code_pass_at_1"]) for r in required) / len(required), 2)
                if required else None
            ),
            "timeouts": sum(r.get("run_status") == "timeout" for r in sub),
            "unverified": sum(r.get("run_status") == "unverified" for r in sub),
            "judge_cost_cny": round(sum(float(r["judge"].get("judge_cost_cny") or 0) for r in sub), 4),
            "fatal_flaw_count": len(flaws),
            "fatal_flaw_rate_pct": round(100.0 * len(flaws) / m, 2),
            "fatal_flaw_breakdown": dict(flaw_counts),
            "template_compliance_rate_pct": round(
                100.0 * sum(1 for r in sub if r.get("template_compliant")) / m, 2
            ),
            "suspect_ref_count": sum(1 for r in sub if r.get("suspect_ref")),
            "avg_latency_sec": round(sum(float(r.get("latency_sec") or 0) for r in sub) / m, 2),
            "avg_cost_cny": round(sum(float(r.get("cost_cny") or 0) for r in sub) / m, 4),
            "total_cost_cny": round(sum(float(r.get("cost_cny") or 0) for r in sub), 4),
        }

    by_tier: dict[str, Any] = {}
    for t in sorted({str(r.get("tier") or "") for r in records}):
        by_tier[t] = _agg([r for r in records if str(r.get("tier") or "") == t])

    by_cat: dict[str, Any] = {}
    for c in sorted({str(r.get("question_category") or "") for r in records}):
        by_cat[c] = _agg([r for r in records if str(r.get("question_category") or "") == c])

    tag_counter: Counter[str] = Counter()
    for r in records:
        for tg in r.get("judge", {}).get("error_tags") or []:
            tag_counter[tg] += 1

    return {
        "overall": _agg(records),
        "by_tier": by_tier,
        "by_category": by_cat,
        "top_error_tags": tag_counter.most_common(20),
    }


def load_train_questions() -> list[dict[str, Any]]:
    """Decode only train objects. Fail closed if the benchmark layout changes.

    This pack stores each question on its own indented block with split
    before the content. Skip all remaining bytes of non-train blocks.
    """
    selected = []
    with BENCHMARK_JSON.open("rb") as src:
        for line in src:
            if line.strip() == b'"questions": [':
                break
        for line in src:
            if line.strip() == b"]" or line.strip() == b"],":
                break
            if line.rstrip() != b"    {":
                raise ValueError("Unexpected benchmark layout")
            header = [line, next(src), next(src), next(src)]
            if not re.fullmatch(rb'\s*"split":\s*"(?:train|test)",\s*', header[-1]):
                raise ValueError("Expected split in question header")
            train = b'"train"' in header[-1]
            for line in src:
                if line.rstrip() in (b"    },", b"    }"):
                    break
                if train:
                    header.append(line)
            if train:
                q = json.loads(b"".join(header) + b"}")
                if q["split"] != "train":
                    raise ValueError("Invalid split in training block")
                selected.append(q)
    if len(selected) != 50 or len({q["question_id"] for q in selected}) != 50:
        raise ValueError("Expected 50 distinct training questions")
    return selected


def cmd_train_eval(args: argparse.Namespace) -> None:
    env_cfg = load_env_config()
    rubric = json.loads(RUBRIC_JSON.read_text(encoding="utf-8"))
    train_qs = load_train_questions()

    selected = train_qs
    if args.tier and args.tier.lower() != "all":
        t_canon = TIER_MAP.get(args.tier, args.tier)
        selected = [q for q in selected if q.get("tier") == t_canon]
    if args.questions:
        keep_ids = {x.strip() for x in args.questions.split(",") if x.strip()}
        selected = [q for q in selected if q["question_id"] in keep_ids]

    if not selected or not re.fullmatch(r"[\w-]+", args.tag):
        raise ValueError("No matching train questions or invalid tag")
    out_dir = RUNS_DIR / f"train_{args.tag}"
    evaluate_batch(
        selected,
        env_cfg,
        rubric,
        out_dir,
        variant=f"Train_{args.tag}",
        agent_mode="daily",
        workers=args.workers,
        force=args.force,
        use_fair_d4_as_primary=False,
    )

    # Also compute full available summary across all cached train items under this tag
    items_dir = out_dir / "items"
    all_cached = []
    for q in train_qs:
        fp = items_dir / f"{q['question_id']}.json"
        if fp.is_file():
            all_cached.append(json.loads(fp.read_text(encoding="utf-8")))
    full_sum = summarize_records(all_cached, use_fair_d4=False)
    (out_dir / "train_summary_all_cached.json").write_text(
        json.dumps({"tag": args.tag, "evaluated_count": len(all_cached), "summary": full_sum}, ensure_ascii=False, indent=2),
        encoding="utf-8",
    )
    print(f"\n[Train Summary | tag={args.tag} | count={len(all_cached)}/50]", flush=True)
    print(json.dumps(full_sum.get("overall", {}), ensure_ascii=False, indent=2), flush=True)
    missing = {q["question_id"] for q in selected} - {r["question_id"] for r in all_cached}
    if missing:
        raise RuntimeError(f"Missing evaluations: {sorted(missing)}")


def cmd_compare_train(args: argparse.Namespace) -> None:
    """Compare full cohorts, without retesting or selecting the best answer per ID."""
    questions = load_train_questions()
    tags = args.compare_tags
    if (len(tags) < 2 or len(set(tags)) != len(tags)
            or any(not re.fullmatch(r"[\w-]+", tag) for tag in tags)):
        raise ValueError("Specify two or more distinct training tags")
    rubric = json.loads(RUBRIC_JSON.read_text(encoding="utf-8"))
    caps = {r["code"]: r["max_total_score_cap"] for r in rubric["fatal_flaw_caps"]}
    threshold = rubric["pass_criteria"]["strict_pass_threshold"]
    comparison = {"tags": tags, "summary": {}, "paired": {}, "items": []}
    runs = {}
    for tag in tags:
        folder = RUNS_DIR / f"train_{tag}"
        records = {}
        for q in questions:
            qid = q["question_id"]
            item = json.loads((folder / "items" / f"{qid}.json").read_text(encoding="utf-8"))
            j = item["judge"]
            dims = [j[k] for k in ("d1_accuracy", "d2_methodology", "d3_execution_or_rigor",
                                    "d4_format", "d5_interpretation")]
            flaw = j["fatal_flaw_code"]
            score = min(sum(dims), caps[flaw] if flaw else 100)
            if (item["split"] != "train" or item["question_id"] != qid
                    or item["variant"] != f"Train_{tag}" or item["agent_mode"] != "daily"
                    or item["question_category"] != q["question_category"] or not item["answer"].strip()
                    or any(not 0 <= v <= cap for v, cap in zip(dims, (40, 25, 15, 10, 10)))
                    or score != j["final_score"] or score != item["final_score"]
                    or (score >= threshold and not flaw) != item["strict_pass"]
                    or item["strict_pass"] != j["strict_pass"]):
                raise ValueError(f"Invalid evaluation: {tag}/{qid}")
            records[qid] = item
        runs[tag] = records
        comparison["summary"][tag] = summarize_records(list(records.values()))
    latest = tags[-1]
    for i, tag in enumerate(tags[1:], 1):
        for prev in dict.fromkeys((tags[0], tags[i - 1])):
            old = {k for k, row in runs[prev].items() if row["strict_pass"]}
            new = {k for k, row in runs[tag].items() if row["strict_pass"]}
            comparison["paired"][prev + " -> " + tag] = {
                "retained": sorted(old & new), "gained": sorted(new - old),
                "lost": sorted(old - new), "failed_both": sorted(set(records) - (old | new)),
            }
    scored = []
    for q in questions:
        qid = q["question_id"]
        row = runs[latest][qid]
        comparison["items"].append({
            "question_id": qid, "scores": {t: runs[t][qid]["final_score"] for t in tags},
            "passed": {t: runs[t][qid]["strict_pass"] for t in tags},
            "brief_rationale": row["brief_rationale"],
        })
        scored.append({**{k: q.get(k) for k in ("prompt", "ref_answer_1", "ref_answer_2")}, **row,
                       "no_code_errors": no_code_errors(row) if row["exec_stats"]["code_calls_total"] else None})
    folder = RUNS_DIR / f"train_{latest}"
    for name, obj in (("comparison", comparison), ("train_50_scored", scored)):
        (folder / f"{name}.json").write_text(json.dumps(obj, ensure_ascii=False, indent=2), encoding="utf-8")
    columns = ["question_id", "split", "tier", "question_category", "prompt", "ref_answer_1",
               "ref_answer_2", "ref_consistency", "answer", "d1_accuracy", "d2_methodology",
               "d3_execution_or_rigor", "d4_format", "d5_interpretation", "final_score",
               "fatal_flaw_code", "strict_pass", "code_pass_at_1", "no_code_errors", "template_compliant",
               "suspect_ref", "brief_rationale", "latency_sec", "cost_cny", "run_status", "run_id"]
    with (folder / "train_50_scored.csv").open("w", encoding="utf-8-sig", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=columns, extrasaction="ignore")
        writer.writeheader()
        writer.writerows(scored)
    for tag in tags:
        print(tag, comparison["summary"][tag]["overall"])
    for pair, stats in comparison["paired"].items():
        print(pair, "gained", stats["gained"], "lost", stats["lost"])


def cmd_ablation(args: argparse.Namespace) -> None:
    """Step 4 ONLY: Blind ablation on split == 'test' (50 questions)."""
    env_cfg = load_env_config()
    rubric = json.loads(RUBRIC_JSON.read_text(encoding="utf-8"))
    raw = json.loads(BENCHMARK_JSON.read_text(encoding="utf-8"))
    test_qs = [q for q in raw["questions"] if q.get("split") == "test"]
    assert len(test_qs) == 50

    if args.questions:
        keep_ids = {x.strip() for x in args.questions.split(",") if x.strip()}
        test_qs = [q for q in test_qs if q["question_id"] in keep_ids]

    variants = [
        ("Baseline_Raw", True, {}),
        ("Agent_Ablated", False, {"enable_caliber_guard": False}),
        ("Agent_Full", False, {"enable_caliber_guard": True}),
    ]
    if args.only_variant:
        variants = [v for v in variants if v[0] == args.only_variant]

    ablation_out: dict[str, Any] = {"split": "test", "n_questions": len(test_qs), "variants": {}}
    for v_name, fair_d4, a_kw in variants:
        v_dir = RUNS_DIR / f"ablation_{v_name}"
        recs = evaluate_batch(
            test_qs,
            env_cfg,
            rubric,
            v_dir,
            variant=v_name,
            agent_mode="daily",
            workers=args.workers,
            force=args.force,
            use_fair_d4_as_primary=fair_d4,
            agent_kwargs=a_kw,
        )
        ablation_out["variants"][v_name] = {
            "summary_primary": summarize_records(recs, use_fair_d4=fair_d4),
            "summary_fair_d4": summarize_records(recs, use_fair_d4=True),
            "summary_full_d4": summarize_records(recs, use_fair_d4=False),
        }

    (PHASE4_DIR / "ablation_results.json").write_text(
        json.dumps(ablation_out, ensure_ascii=False, indent=2),
        encoding="utf-8",
    )
    print(f"Wrote {PHASE4_DIR / 'ablation_results.json'}", flush=True)


def cmd_export_100(args: argparse.Namespace) -> None:
    """Step 4 ONLY: Merge finalized train 50 + test 50 Agent_Full scored records into all_100_scored.json / .csv."""
    raw = json.loads(BENCHMARK_JSON.read_text(encoding="utf-8"))
    all_qs = raw["questions"]
    assert len(all_qs) == 100

    train_dir = RUNS_DIR / f"train_{args.train_tag}" / "items"
    test_dir = RUNS_DIR / "ablation_Agent_Full" / "items"

    merged: list[dict[str, Any]] = []
    missing_ids: list[str] = []

    for q in all_qs:
        qid = q["question_id"]
        sp = q["split"]
        src_file = (train_dir if sp == "train" else test_dir) / f"{qid}.json"
        if not src_file.is_file():
            missing_ids.append(f"{qid} ({sp})")
            continue
        rec = json.loads(src_file.read_text(encoding="utf-8"))
        j = rec["judge"]
        merged.append({
            "question_id": qid,
            "group_id": q.get("group_id"),
            "split": sp,
            "tier": q.get("tier"),
            "question_category": q.get("question_category"),
            "prompt": q.get("prompt"),
            "ref_answer_1": q.get("ref_answer_1"),
            "ref_answer_2": q.get("ref_answer_2"),
            "ref_consistency": q.get("ref_consistency"),
            "agent_answer": rec.get("answer", ""),
            "d1_accuracy": j["d1_accuracy"],
            "d2_methodology": j["d2_methodology"],
            "d3_execution_or_rigor": j["d3_execution_or_rigor"],
            "d4_format": j["d4_format"],
            "d5_interpretation": j["d5_interpretation"],
            "raw_total": j["raw_total"],
            "final_score": j["final_score"],
            "fatal_flaw_code": j["fatal_flaw_code"],
            "strict_pass": j["strict_pass"],
            "code_pass_at_1": rec.get("code_pass_at_1"),
            "template_compliant": rec.get("template_compliant"),
            "suspect_ref": j["suspect_ref"],
            "brief_rationale": j["brief_rationale"],
            "error_tags": j.get("error_tags") or [],
            "latency_sec": rec.get("latency_sec"),
            "cost_cny": rec.get("cost_cny"),
        })

    if missing_ids:
        raise RuntimeError(f"Cannot export 100: missing {len(missing_ids)} scored records: {missing_ids[:10]}")

    json_path = PHASE4_DIR / "all_100_scored.json"
    csv_path = PHASE4_DIR / "all_100_scored.csv"
    json_path.write_text(json.dumps(merged, ensure_ascii=False, indent=2), encoding="utf-8")

    csv_fields = [
        "question_id", "group_id", "split", "tier", "question_category",
        "prompt", "ref_answer_1", "ref_consistency", "agent_answer",
        "d1_accuracy", "d2_methodology", "d3_execution_or_rigor", "d4_format", "d5_interpretation",
        "raw_total", "final_score", "fatal_flaw_code", "strict_pass",
        "code_pass_at_1", "template_compliant", "suspect_ref", "brief_rationale",
        "latency_sec", "cost_cny",
    ]
    with csv_path.open("w", encoding="utf-8-sig", newline="") as f_out:
        writer = csv.DictWriter(f_out, fieldnames=csv_fields)
        writer.writeheader()
        for row in merged:
            out_row = {k: row.get(k) for k in csv_fields}
            if out_row["code_pass_at_1"] is None:
                out_row["code_pass_at_1"] = "N/A"
            writer.writerow(out_row)

    print(f"Exported 100/100 scored questions -> {json_path} & {csv_path}", flush=True)


def cmd_score_external(args: argparse.Namespace) -> None:
    """Input is a list of {harness, model, question_id, answer, code_executed,
    code_calls_total, code_pass_at_1, ...}. Identity and logs stay local.
    Missing execution evidence never counts as a successful run.
    """
    if not args.input or not args.output:
        raise ValueError("--mode score_external requires --input <json> and --output <json>")
    env_cfg = load_env_config()
    rubric = json.loads(RUBRIC_JSON.read_text(encoding="utf-8"))
    questions = load_train_questions()
    if args.include_test:
        questions = json.loads(BENCHMARK_JSON.read_text(encoding="utf-8"))["questions"]
    q_by_id = {q["question_id"]: q for q in questions}
    ext_items = json.loads(Path(args.input).read_text(encoding="utf-8-sig"))
    target = external_output(args)
    seen = set()
    for item in ext_items:
        key = (str(item.get("harness") or "").strip().casefold(), item["question_id"])
        if key in seen or key[1] not in q_by_id or not str(item.get("answer") or "").strip():
            raise ValueError("Duplicate, out-of-split or empty external response")
        seen.add(key)
        for field in ("code_executed", "code_pass_at_1"):
            if field in item and type(item[field]) is not bool:
                raise ValueError(f"{field} must be a JSON boolean")
        if item.get("code_pass_at_1") and not item.get("code_executed"):
            raise ValueError("Code Pass@1 requires successful execution")

    def score_one(item):
        q = q_by_id[item["question_id"]]
        ans = str(item["answer"])
        code_exec = item.get("code_executed", False)
        exec_meta = {
            "code_executed": code_exec,
            "code_calls_total": int(item.get("code_calls_total", 1 if code_exec else 0)),
            "first_code_ok": item.get("code_pass_at_1", False),
            "last_code_ok": code_exec,
        }
        if exec_meta["code_calls_total"] < int(code_exec):
            raise ValueError("Invalid external code call count")
        j = blind_judge_response(env_cfg, rubric, q, ans, exec_meta)
        return {**item, "split": q["split"], "judge": j, "judge_model": env_cfg["DEEPSEEK_MODEL"],
                "final_score_fair": j["final_score_fair"], "strict_pass_fair": j["strict_pass_fair"]}

    with ThreadPoolExecutor(max_workers=max(1, min(args.workers, 5))) as pool:
        scored_out = list(pool.map(score_one, ext_items))
    target.write_text(json.dumps(scored_out, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"Scored {len(scored_out)} external responses -> {args.output}", flush=True)


def external_output(args: argparse.Namespace) -> Path:
    target = Path(args.output).resolve()
    if not target.is_relative_to(RUNS_DIR.resolve()) or target.suffix.lower() != ".json":
        raise ValueError("External output must be a JSON file in phase4_eval/runs/")
    if target in {Path(p).resolve() for p in [args.input, *(args.scored or [])] if p}:
        raise ValueError("Choose an output path distinct from the input")
    target.parent.mkdir(parents=True, exist_ok=True)
    return target


def cmd_merge_external(args: argparse.Namespace) -> None:
    """Require complete, independently labelled A/B/C rows before exporting."""
    if not args.scored or not args.output or not re.fullmatch(r"[\w-]+", args.train_tag):
        raise ValueError("Specify --scored file1.json file2.json --output ... --train-tag ...")
    target = external_output(args)
    questions = load_train_questions()
    if args.include_test:
        questions = json.loads(BENCHMARK_JSON.read_text(encoding="utf-8"))["questions"]
    by_id = {q["question_id"]: {} for q in questions}
    judge_model = load_env_config()["DEEPSEEK_MODEL"]
    for file in args.scored:
        for row in json.loads(Path(file).read_text(encoding="utf-8-sig")):
            harness = str(row.get("harness") or "").strip().casefold()
            bucket = by_id.get(row["question_id"])
            if (bucket is None or not harness or harness in bucket or not row.get("model")
                    or not row.get("answer") or row.get("judge_model") != judge_model
                    or row.get("judge", {}).get("final_score_fair") is None):
                raise ValueError("Invalid harness, duplicate response, unknown ID or incompatible judge")
            bucket[harness] = row
    joined = []
    for q in questions:
        qid = q["question_id"]
        if len(by_id[qid]) < 2:
            raise ValueError(f"{qid} needs two distinct external harnesses")
        tag = f"train_{args.train_tag}" if q["split"] == "train" else "ablation_Agent_Full"
        own = json.loads((RUNS_DIR / tag / "items" / f"{qid}.json").read_text(encoding="utf-8"))
        if own["question_id"] != qid or own["split"] != q["split"] or not own["answer"]:
            raise ValueError(f"Incompatible agent record: {qid}")
        joined.append({"question_id": qid, "split": q["split"],
                       "A": {k: q.get(k) for k in ("prompt", "ref_answer_1", "ref_answer_2", "ref_consistency")},
                       "B": list(by_id[qid].values()), "C": own})
    target.write_text(json.dumps(joined, ensure_ascii=False, indent=2), encoding="utf-8")


def main() -> None:
    ap = argparse.ArgumentParser(description="Phase 4 Econometric Agent Evaluation & Blind Judging Pipeline")
    ap.add_argument("--mode", required=True, choices=["train_eval", "compare_train", "ablation", "export_100", "score_external", "merge_external"])
    # The historical run tagged "final" is iteration 2, retained unchanged for paired comparison.
    ap.add_argument("--compare-tags", nargs="+", default=["baseline", "round1", "final", "round3"])
    ap.add_argument("--tier", default="all", help="Tier filter for train_eval: A | B | C | all")
    ap.add_argument("--questions", default="", help="Optional comma-separated question_ids")
    ap.add_argument("--tag", default="baseline", help="Run tag for train_eval (default: baseline)")
    ap.add_argument("--train-tag", default="round3", help="Finalized train tag for export_100 and merge_external")
    ap.add_argument("--only-variant", default="", help="Optional single variant for ablation")
    ap.add_argument("--workers", type=int, default=4, help="Concurrent worker threads (3-5 recommended)")
    ap.add_argument("--force", action="store_true", help="Re-run even if cached item JSON exists")
    ap.add_argument("--input", default="", help="External answers JSON for score_external")
    ap.add_argument("--output", default="", help="Output scored JSON for score_external")
    ap.add_argument("--scored", nargs="+", help="Scored JSON inputs for merge_external")
    ap.add_argument("--include-test", action="store_true", help="Step 4 only, allow external scoring on all 100")
    args = ap.parse_args()

    if args.mode == "train_eval":
        cmd_train_eval(args)
    elif args.mode == "compare_train":
        cmd_compare_train(args)
    elif args.mode == "ablation":
        cmd_ablation(args)
    elif args.mode == "export_100":
        cmd_export_100(args)
    elif args.mode == "score_external":
        cmd_score_external(args)
    elif args.mode == "merge_external":
        cmd_merge_external(args)


if __name__ == "__main__":
    main()
