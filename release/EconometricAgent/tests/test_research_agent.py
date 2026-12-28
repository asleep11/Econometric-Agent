"""v0.8 research agent: loop, routing, number verification, safety. Model is scripted; tools use fakes."""
import asyncio
import datetime as dt
import json

import numpy as np
import pandas as pd
import pytest

from econ_agent.agent import research_agent, tool_llm
from econ_agent.agent.llm_client import ModelConfig
from econ_agent.agent.research_agent import ResearchAgent, unverified_numbers
from econ_agent.agent.tools import Toolbox
from econ_agent.datahub import events, fetchers

CFG = ModelConfig(protocol="openai", model="mock", base_url="https://mock.local/v1", name="Mock")
T = dt.date(2026, 12, 22)


@pytest.fixture(autouse=True)
def fakes(monkeypatch):
    monkeypatch.setenv("ECON_AGENT_NO_NETWORK", "1")
    d = pd.bdate_range("2015-01-01", "2026-12-22")
    rng = np.random.default_rng(0)
    ust = pd.DataFrame({"date": d.strftime("%Y-%m-%d"), "value": 2 + np.cumsum(rng.normal(0, 0.03, len(d)))})
    cgb = pd.DataFrame({"date": d.strftime("%Y-%m-%d"), "value": 3 + np.cumsum(rng.normal(0, 0.01, len(d)))})
    idx = pd.DataFrame({"date": d.strftime("%Y-%m-%d"), "value": 3000 * np.exp(np.cumsum(rng.normal(0, 0.01, len(d))))})
    meet = pd.bdate_range("2015-01-01", "2026-12-10", freq="45D")
    fed = pd.DataFrame({"date": (meet + pd.Timedelta(days=1)).strftime("%Y-%m-%d"),
                        "value": 1 + 0.25 * (np.arange(len(meet)) % 7 == 0).cumsum()})
    monkeypatch.setitem(fetchers.REGISTRY, "em_cn_us_yield", lambda s, e, column, **k: (ust if "美国" in column else cgb)
                        .loc[lambda x: x["date"].between(s, e)].reset_index(drop=True))
    monkeypatch.setitem(fetchers.REGISTRY, "cgb_curve", lambda s, e, **k: cgb.loc[lambda x: x["date"].between(s, e)].reset_index(drop=True))
    monkeypatch.setitem(fetchers.REGISTRY, "ak_dated", lambda s, e, **k: fed)
    from econ_agent.agent.market_prices import OpenBBProvider, AkshareProvider
    from econ_agent.providers import FetchResult
    monkeypatch.setattr(OpenBBProvider, "available", staticmethod(lambda: False))
    monkeypatch.setattr(AkshareProvider, "available", staticmethod(lambda: True))
    monkeypatch.setattr(AkshareProvider, "fetch", lambda self, req: FetchResult(
        idx.rename(columns={"value":"close"}), "akshare", req.instrument, "mock"))
    monkeypatch.setattr(events, "_statement_check", lambda d: {"ok": False, "reason": "offline"})


def script(monkeypatch, steps):
    """steps: list of either {"tools": [(name, args), ...]} or {"final": str or callable(results)->str}."""
    seen = {"msgs": []}
    it = iter(steps)

    async def fake(cfg, msgs, tools, *, state, **kw):
        seen["msgs"].append(msgs)
        step = next(it)
        if "tools" in step:
            return {"content": "", "tool_calls": [{"id": f"c{i}", "name": n, "arguments": a}
                                                  for i, (n, a) in enumerate(step["tools"])]}
        f = step["final"]
        if callable(f):
            res = [json.loads(m["content"]) for m in msgs if m["role"] == "tool"]
            f = f(res)
        return {"content": f, "tool_calls": []}
    monkeypatch.setattr(research_agent, "call_model", fake)
    return seen


def run(tmp_path, q, **kw):
    a = ResearchAgent(CFG, tmp_path, offline=False, today=T, **kw)
    return asyncio.run(a.run(q)), a


def test_shock_model_question_uses_estimation_tools(tmp_path, monkeypatch):
    def final(res):
        es = next(r for r in res if r.get("horizons"))
        h1 = es["horizons"][0]
        return (f"用 {es['events_used']} 次美联储决议估计：美债2年冲击每 +1bp，中国10年期国债收益率次日变化 "
                f"{h1['beta']} bp（95% 置信区间 {h1['ci95'][0]} 至 {h1['ci95'][1]}，p={h1['p_value']}）。")
    seen = script(monkeypatch, [
        {"tools": [("build_fomc_shock", {"start": "2015-01-01", "end": "2026-12-22"}),
                   ("get_series", {"id": "cgb_10y", "start": "2014-12-01", "end": "2026-12-22"})]},
        {"tools": [("event_study", {"shock": "s1", "outcome": "s2", "horizons": [1, 5]})]},
        {"final": final}])
    out, a = run(tmp_path, "帮我生成模型解释美联储加息的shock")
    assert out["status"] == "complete" and "次美联储决议估计" in out["answer"]
    assert [e["tool"] for e in a.tb.log] == ["build_fomc_shock", "get_series", "event_study"]
    assert (tmp_path / "hub_runs" / out["run_id"] / "tool_log.json").exists()
    sysmsg = seen["msgs"][0][0]["content"]
    assert "请补充" not in sysmsg.replace("不要列出“请补充……”之类的模板清单", "")


def test_index_question_is_not_bond(tmp_path, monkeypatch):
    script(monkeypatch, [
        {"tools": [("search_series", {"query": "上证指数"})]},
        {"tools": [("get_series", {"id": "index:sh000001", "start": "2026-12-01", "end": "2026-12-22"})]},
        {"final": lambda res: f"上证指数最新 {res[-1]['last']} 点（{res[-1]['last_date']}）。"}])
    out, a = run(tmp_path, "上证指数 2026 12 22")
    assert a.tb.log[0]["tool"] == "search_series" and a.tb.series["s1"].name == "上证指数"
    assert "cgb_10y" not in json.dumps(a.tb.log) and out["status"] == "complete"


def test_invented_numbers_are_caught_then_fixed(tmp_path, monkeypatch):
    script(monkeypatch, [
        {"tools": [("get_series", {"id": "cgb_10y", "start": "2026-11-01", "end": "2026-12-22"})]},
        {"final": "收益率下降了 37.25 个基点，通胀为 3.14%。"},
        {"final": lambda res: f"中国10年期国债收益率最新为 {res[-1]['last']}%。"}])
    out, _ = run(tmp_path, "国债最近怎么样")
    assert out["status"] == "complete" and "37.25" not in out["answer"] and "3.14" not in out["answer"]


def test_persistent_invention_falls_back_to_tool_tables(tmp_path, monkeypatch):
    script(monkeypatch, [
        {"tools": [("get_series", {"id": "cgb_10y", "start": "2026-11-01", "end": "2026-12-22"})]},
        {"final": "下降 37.25 个基点。"}, {"final": "还是下降 37.25 个基点。"}])
    out, _ = run(tmp_path, "国债最近怎么样")
    body = out["answer"].split("\n\n", 1)[1]
    assert out["status"] == "unverified" and "37.25" not in body and "工具的计算结果" in out["answer"]


def test_unknown_tool_and_bad_args_are_data_not_crash(tmp_path, monkeypatch):
    script(monkeypatch, [
        {"tools": [("os_system", {"cmd": "rm -rf /"}), ("get_series", {"id": "cgb_10y", "start": "2026-13-01", "end": "x"}),
                   ("read_document", {"url": "http://evil.example.com/x"})]},
        {"final": "无法取得数据。"}])
    out, a = run(tmp_path, "随便")
    errs = [e["error"] for e in a.tb.log]
    assert "未知工具" in errs[0] and "合法日期" in errs[1] and out["status"] == "complete"
    assert a.tb.network_calls == 0 or "白名单" in (errs[2] or "") or "离线" in (errs[2] or "")


def test_concept_question_no_tools(tmp_path, monkeypatch):
    script(monkeypatch, [{"final": "降息后长端收益率可能上行，因为市场提前定价，并且期限溢价会变化。"}])
    out, a = run(tmp_path, "为什么降息了债券价格反而跌了？")
    assert out["status"] == "complete" and not a.tb.log


def test_step_limit_forces_final(tmp_path, monkeypatch):
    steps = [{"tools": [("search_series", {"query": "CPI"})]}] * 3 + [{"final": "结论：目录中有中国CPI同比。"}]
    script(monkeypatch, steps)
    out, a = run(tmp_path, "CPI", max_steps=3)
    assert len(a.tb.log) == 3 and "CPI" in out["answer"]


def test_memory_feeds_next_turn(tmp_path, monkeypatch):
    seen = script(monkeypatch, [{"final": "好的。"}])
    a = ResearchAgent(CFG, tmp_path, offline=False, today=T)
    asyncio.run(a.run("那换成上证指数呢", memory="问题：美联储冲击对国债\n用到的序列：s1=FOMC 冲击"))
    sys_msgs = [m["content"] for m in seen["msgs"][0] if m["role"] == "system"]
    assert any("美联储冲击对国债" in m and "是否沿用由你判断" in m for m in sys_msgs)


@pytest.mark.parametrize("text,ok", [
    ("β 为 0.0891，置信区间 0.014 至 0.1642。", True),
    ("β 约 0.09。", True),
    ("下降 12.5 个基点。", False),
    ("1. 第一点\n2. 第二点\n共 3 个阶段，看 5 天和 10 天。", True),
    ("2026 年 12 月", True),
])
def test_number_check(text, ok):
    known = {"0.0891", "0.014", "0.1642", "2026"}
    assert (unverified_numbers(text, known, "2026年12月") == []) is ok


def test_json_fallback_parser():
    r = tool_llm.parse_json_reply('```json\n{"tool": "get_series", "arguments": {"id": "cgb_10y"}}\n```')
    assert r["tool_calls"][0]["name"] == "get_series" and r["tool_calls"][0]["arguments"]["id"] == "cgb_10y"
    assert tool_llm.parse_json_reply('{"final": "答案"}')["content"] == "答案"
    assert tool_llm.parse_json_reply("普通文本")["content"] == "普通文本"


def test_openai_payload_shape(monkeypatch):
    sent = {}

    async def post(url, headers, payload, timeout):
        sent.update(payload)
        return {"choices": [{"message": {"content": None, "tool_calls": [
            {"id": "x1", "type": "function", "function": {"name": "search_series", "arguments": "{\"query\": \"CPI\"}"}}]}}]}
    monkeypatch.setattr(tool_llm, "_post", post)
    msgs = [{"role": "system", "content": "s"}, {"role": "user", "content": "u"},
            {"role": "assistant", "content": "", "tool_calls": [{"id": "a", "name": "describe", "arguments": {"series": "s1"}}]},
            {"role": "tool", "tool_call_id": "a", "name": "describe", "content": "{}"}]
    out = asyncio.run(tool_llm.call_native(CFG, msgs, [{"name": "search_series", "description": "d", "parameters": {"type": "object"}}]))
    assert sent["tools"][0]["type"] == "function" and sent["messages"][2]["tool_calls"][0]["function"]["name"] == "describe"
    assert sent["messages"][3] == {"role": "tool", "tool_call_id": "a", "content": "{}"}
    assert out["tool_calls"][0]["arguments"] == {"query": "CPI"}


def test_tools_unsupported_switches_to_json(monkeypatch):
    async def post(*a, **k):
        raise tool_llm.ToolsUnsupported("tools not supported")

    async def complete(cfg, msgs, **kw):
        assert "工具调用协议" in msgs[0]["content"]
        return '{"final": "ok"}'
    from econ_agent.agent import llm_client
    monkeypatch.setattr(tool_llm, "_post", post)
    monkeypatch.setattr(llm_client, "chat_complete", complete)
    st = {}
    out = asyncio.run(tool_llm.call_model(CFG, [{"role": "system", "content": "s"}, {"role": "user", "content": "u"}], [], state=st))
    assert out["content"] == "ok" and st["json_mode"]


def test_offline_toolbox_makes_no_network(tmp_path, monkeypatch):
    from econ_agent.datahub import http
    monkeypatch.setattr(http, "get", lambda *a, **k: (_ for _ in ()).throw(AssertionError("net")))
    tb = Toolbox(tmp_path, tmp_path / "r", offline=True, today=T)
    assert not tb.run("get_series", {"id": "index:sh000001", "start": "2026-01-01", "end": "2026-12-01"})["ok"]
    assert not tb.run("search_documents", {"query": "x"})["ok"]
    assert tb.network_calls == 0


def test_chat_routes_to_agent_and_keeps_stock_engine(tmp_path, monkeypatch):
    from test_auto_ima import client
    from test_acceptance_audit import _make_full_project
    script(monkeypatch, [{"final": "代理回答。"}])
    root, _ = _make_full_project(tmp_path)
    c = client(root)
    mc = {"protocol": "openai", "model": "mock", "base_url": "https://mock.local/v1"}
    r = c.post("/api/chat", json={"message": "帮我生成模型解释美联储加息的shock", "model_config": mc,
                                  "conversation_id": "x1", "offline": False}).json()
    assert "代理回答" in r["reply"] and any("研究代理" in s["detail"] for s in r["stages"])
    assert "请补充研究年份" not in r["reply"]
    r = c.post("/api/chat", json={"message": "中际旭创 2026-12-18 跌了多少？", "model_config": {"protocol": "builtin"},
                                  "offline": True}).json()
    assert r["case_id"] and "1.31" in r["reply"]


def test_model_failure_is_reported_not_500(tmp_path, monkeypatch):
    from test_auto_ima import client

    async def boom(*a, **k):
        raise TimeoutError("model timed out")
    monkeypatch.setattr(research_agent, "call_model", boom)
    r = client(tmp_path).post("/api/chat", json={"message": "美联储冲击对中国国债的影响", "offline": False,
                                                 "model_config": {"protocol": "openai", "model": "mock",
                                                                  "base_url": "https://mock.local/v1"}})
    assert r.status_code == 200 and "模型调用失败" in r.json()["reply"] and "TimeoutError" in r.json()["reply"]


def test_short_followup_on_stock_case_stays_on_engine(tmp_path):
    from econ_agent.agent.agent_chat import use_agent
    cfg = CFG
    assert not use_agent(cfg, message="怎么理解？", parsed={"stock": None}, kind="other", ima_options=None,
                         panel_input=None, active_case_id="300308_2026-12-18")
    assert use_agent(cfg, message="那美联储冲击呢？", parsed={"stock": None}, kind="other", ima_options=None,
                     panel_input=None, active_case_id="300308_2026-12-18")
    assert not use_agent(ModelConfig(), message="美联储", parsed={"stock": None}, kind="other", ima_options=None,
                         panel_input=None)


def test_agent_figure_route(tmp_path):
    from test_auto_ima import client
    c = client(tmp_path)
    assert c.get("/api/hub/agent_20261222_000000_abcdef/figure/f1").status_code == 404
    assert c.get("/api/hub/..%2F..%2Fx/figure/f1").status_code == 404


def test_partial_openbb_chat(tmp_path,monkeypatch):
    from test_auto_ima import client
    from test_acceptance_audit import _make_full_project
    script(monkeypatch, [
        {"tools":[("get_series",dict(id="index:sh000905",start="2026-12-01",end="2026-12-22"))]},
        {"final":"无法证实 37.2567891%。"},{"final":"仍然 37.2567891%。"}])
    root,_=_make_full_project(tmp_path)
    r=client(root).post("/api/chat",json={"message":"分析中证500的行情变化",
        "model_config":{"protocol":"openai","model":"mock","base_url":"https://mock.local/v1"},
        "offline":False}).json()
    assert r["result"]=="partial" and "AKShare" in r["reply"] and "KeyError" not in r["reply"]


_EXPERT_DRAFT_NO_FIG = (
    "## 题目\n政策冲击对债券收益率的影响评估\n\n"
    "## 摘要\n本文基于日度国债收益率序列评估政策事件前后的变化特征，并给出识别设计与稳健性说明。\n\n"
    "## 关键词\n政策冲击；国债收益率；事件研究\n\n"
    "## 一、引言\n研究政策在 2025-06-18 前后对国债收益率的影响与传导机制。\n\n"
    "## 二、制度背景、文献综述与研究假说\n提出主渠道与竞争性假说。\n\n"
    "## 三、研究设计\n使用日度国债收益率序列构造事件窗口。\n\n"
    "## 四、实证结果\n本节给出事件窗口初步描述。\n\n"
    "## 五、稳健性检验\n讨论安慰剂与窗口敏感性。\n\n"
    "## 六、进一步分析\n讨论异质性与机制拆解。\n\n"
    "## 七、结论与政策启示\n当前为单序列描述，不构成因果识别。\n\n"
    "结论等级: C（描述）—— 仅基于单序列前后窗口，缺少对照组。"
)


def test_expert_ensure_figures_forces_model_to_plot_and_inserts_before_sec5(tmp_path, monkeypatch):
    script(monkeypatch, [
        {"tools": [("get_series", {"id": "cgb_10y", "start": "2024-01-01", "end": "2026-12-22"})]},
        {"final": _EXPERT_DRAFT_NO_FIG},
        # _ensure_figures prompts the model to call event_study & event_window
        {"tools": [
            ("event_study", {"outcome": "s1", "event_dates": ["2025-06-18"], "horizons": [-5, 1, 5]}),
            ("event_window", {"series": "s1", "event_dates": ["2025-06-18"], "pre": 10, "post": 10,
                              "alt_windows": [5, 10, 20]}),
        ]},
        {"final": ""},
        # caption paragraph prompt
        {"final": "图注与读法：![图 1 事件研究系数](figure:f1)\n![图 2 事件窗口对比](figure:f2)"},
    ])
    out, a = run(tmp_path, "分析 2025-06-18 政策冲击对国债收益率的影响", mode="expert")
    assert out["status"] == "complete"
    assert len(a.tb.figures) >= 2
    for fid in a.tb.figures:
        assert (a.run_dir / "figures" / f"{fid}.png").is_file()
    ans = out["answer"]
    assert f"/api/hub/{out['run_id']}/figure/f1" in ans
    assert ans.index(f"/api/hub/{out['run_id']}/figure/f1") < ans.index("五、稳健性检验")
    assert "结论等级:" in ans


def test_expert_ensure_figures_python_fallback_when_model_refuses(tmp_path, monkeypatch):
    script(monkeypatch, [
        {"tools": [("get_series", {"id": "cgb_10y", "start": "2024-01-01", "end": "2026-12-22"})]},
        {"final": _EXPERT_DRAFT_NO_FIG},
        # Model refuses to call any plotting tool when nudged by _ensure_figures
        {"final": "面板未就绪，暂不画图。"},
        # Model also fails to return a caption paragraph referencing figure:
        {"final": "略。"},
    ])
    out, a = run(tmp_path, "分析 2025-06-18 政策冲击对国债收益率的影响", mode="expert")
    assert out["status"] == "complete"
    assert len(a.tb.figures) >= 2
    for fid in a.tb.figures:
        assert (a.run_dir / "figures" / f"{fid}.png").is_file()
    ans = out["answer"]
    assert f"/api/hub/{out['run_id']}/figure/f1" in ans
    assert ans.index(f"/api/hub/{out['run_id']}/figure/f1") < ans.index("五、稳健性检验")
    assert "结论等级:" in ans


def test_bibliography_years_not_flagged_as_unverified():
    text = (
        "## 一、引言\n前人研究（2016）与（Hillert-Maug-Obernberger-2016；Rambachan–Roth-2023；Seyhun-1986）讨论了流动性。\n\n"
        "**参考文献**\n"
        "- Amihud (2002), Journal of Financial Markets\n"
        "- Barclay, Smith (1988), Journal of Financial Economics\n"
        "- Glosten, Milgrom (1985), Journal of Financial Economics\n"
    )
    assert unverified_numbers(text, set(), "股票增持再贷款对股市流动性的影响") == []


def test_expert_zero_tool_bootstraps_snapshot_and_plots(tmp_path, monkeypatch):
    # Model skips all tools on step 1 and refuses when nudged; agent bootstraps local snapshot & plots
    script(monkeypatch, [
        {"final": _EXPERT_DRAFT_NO_FIG},
        {"final": "离线模式暂不画图。"},
        {"final": "略。"},
    ])
    out, a = run(tmp_path, "股东股票增持再贷款对股市流动性的影响", mode="expert")
    assert out["status"] == "complete"
    assert len(a.tb.figures) >= 1
    assert f"/api/hub/{out['run_id']}/figure/f1" in out["answer"]
    assert out["answer"].index(f"/api/hub/{out['run_id']}/figure/f1") < out["answer"].index("五、稳健性检验")


def test_local_data_inspect_and_controlled_python_whitelist(tmp_path, monkeypatch):
    data_dir = tmp_path / "data_clean"
    data_dir.mkdir()
    (data_dir / "README_schema.txt").write_text("TRD_Mnth: Msmvosd 千元, Mretwd 小数", encoding="utf-8")
    df_sample = pd.DataFrame({
        "Stkcd": ["000001", "000002", "000003", "000004"],
        "Trdmnt": ["2024-01"] * 4,
        "Mretwd": [-0.0312, -0.0108, 0.0154, 0.0426],
    })
    df_sample.to_parquet(data_dir / "TRD_Mnth.parquet", index=False)

    runs_root = tmp_path / "eval_runs"
    tb = Toolbox(tmp_path, runs_root / "t1", offline=True, today=T, data_dir=data_dir)
    ls = tb.run("inspect_local_data", {})
    assert ls["ok"] and any(f["file"] == "TRD_Mnth.parquet" for f in ls["files"])
    assert "千元" in ls["readme_schema"]

    meta = tb.run("inspect_local_data", {"table": "TRD_Mnth", "n": 2})
    assert meta["ok"] and meta["total_rows"] == 4 and len(meta["head"]) == 2

    # Read-only protection: trying to write into data_dir must fail
    bad_write = tb.run("run_local_python", {
        "code": "(DATA_DIR / 'hack.txt').write_text('no', encoding='utf-8')",
    })
    assert not bad_write["ok"] and "禁止写入" in bad_write["error"]
    assert not (data_dir / "hack.txt").exists()

    # Valid econometric script with negative statistics & scientific notation
    script(monkeypatch, [
        {"tools": [
            ("inspect_local_data", {"table": "TRD_Mnth", "n": 2}),
            ("run_local_python", {
                "code": (
                    "df = load_table('TRD_Mnth')\n"
                    "diff = float(df['Mretwd'].iloc[0] - df['Mretwd'].iloc[-1])\n"
                    "t_val, p_val = stats.ttest_1samp(df['Mretwd'], 0.0)\n"
                    "result = {'diff': diff, 't_stat': float(t_val), 'p_val': float(p_val)}\n"
                    "print('diff=', round(diff, 6), 't=', round(float(t_val), 4))\n"
                ),
            }),
        ]},
        {"final": lambda res: (
            f"首尾收益差为 {res[-1]['result']['diff']:.4f}（即 {res[-1]['result']['diff']*100:.2f}%），"
            f"单样本 t 统计量为 {res[-1]['result']['t_stat']:.4f}，p 值为 {res[-1]['result']['p_val']:.4f}。"
        )},
    ])
    agent = ResearchAgent(CFG, tmp_path, offline=True, mode="daily", today=T, data_dir=data_dir, runs_root=runs_root)
    out = asyncio.run(agent.run("检验本地月度收益样本"))
    assert out["status"] == "complete"
    assert "-0.0738" in out["answer"] and "-7.38%" in out["answer"]
    assert (runs_root / out["run_id"] / "agent_run.json").is_file()


def test_local_workspace_and_script_isolation(tmp_path, monkeypatch):
    data = tmp_path / "data"
    data.mkdir()
    (tmp_path / "private.txt").write_text("private")
    monkeypatch.setenv("DEEPSEEK_API_KEY", "never-forward")
    pd.DataFrame({"Stkcd": ["000032", "000045"], "day": ["a", "b"]}).to_parquet(data / "quotes.parquet")
    tb = Toolbox(tmp_path, tmp_path / "r", offline=True, data_dir=data)
    assert tb.run("inspect_local_data", {"table": "D/QUOTES.csv", "n": 1})["total_rows"] == 2
    assert "000045" not in tb.numbers()
    assert not tb.run("inspect_local_data", {"table": "../private.txt"})["ok"]
    a = tb.run("run_local_python", {"code": (
        "import os\nassert 'DEEPSEEK_API_KEY' not in os.environ\n"
        "try:\n (DATA_DIR.parent / 'private.txt').read_text()\n"
        "except PermissionError:\n pass\nelse:\n raise AssertionError('external read')\n"
        "assert pd.read_parquet('quotes.parquet').shape == (2, 2)\n"
        "d = load_table('D/quotes.csv', columns=['Stkcd'], filters=[('day','==','b')], nrows=1)\n"
        "d.to_csv('mid.csv',index=False)\n"
    )})
    assert a["ok"] and "mid.csv" in a["saved_files"], a
    assert "000045" in tb.numbers() and "000032" not in a["_verified_numbers"]
    b = tb.run("run_local_python", {"code": "assert 'd' not in globals()\nprint(Path('mid.csv').read_text())"})
    assert b["ok"] and "000045" in b["stdout"] and "saved_files" not in b
    assert a["analysis"] != b["analysis"]
    for step in (a, b):
        number = step["result_id"].removeprefix("r")
        assert (tb.run_dir / step["analysis"] / f"script_{number}.py").exists()
    assert (tb.run_dir / "workspace/mid.csv").exists()
    assert not tb.run("run_local_python", {"code": "raise SystemExit(0)"})["ok"]


@pytest.mark.parametrize("mode", ["daily", "deep", "expert"])
def test_caliber_ablation_keeps_mode_and_tools(tmp_path, mode):
    full = ResearchAgent(CFG, tmp_path, offline=True, mode=mode, data_dir=tmp_path)
    off = ResearchAgent(CFG, tmp_path, offline=True, mode=mode, data_dir=tmp_path, enable_caliber_guard=False)
    assert research_agent.study.CALIBER_GUIDE in full._system()
    assert research_agent.study.CALIBER_GUIDE not in off._system()
    assert research_agent.MODE_RULES[mode] in off._system()
    assert full.tb.names() == off.tb.names()


def test_fallback_keeps_verified_rows_and_whole_json():
    known = {"000006", "-0.00354"}
    text = '|代码|收益|\n|---|---|\n|000006|-0.00354|\n|000007|6.789|\n```json\n{"r":-0.00354}\n```\n```json\n{"r":296}\n```'
    kept = research_agent._verified_fragments(text, known, "")
    assert "|000006|-0.00354|" in kept and '{"r":-0.00354}' in kept
    assert "000007" not in kept and "296" not in kept and kept.count("```") == 2
    assert unverified_numbers("000007", known, "") == ["000007"]


def test_local_guard_repeated_probes_and_ablation(tmp_path, monkeypatch):
    inspect = {"tool": "inspect_local_data", "ok": True, "arguments": {}}
    def calc(code):
        return {"tool": "run_local_python", "ok": True, "arguments": {"code": code}}
    assert not research_agent._local_followup([inspect], 13)
    assert "Path" in research_agent._local_followup([inspect, inspect], 12)
    assert "停止查找" in research_agent._local_followup([calc("print(os.listdir('.'))")], 8)
    assert "主统计量" in research_agent._local_followup([calc("pass")] * 3, 5)
    assert not research_agent._local_followup([{"tool": "regress"}], 1)
    for enabled in (True, False):
        seen = script(monkeypatch, [
            {"tools": [("inspect_local_data", {}), ("inspect_local_data", {})]},
            {"final": "已确认本地目录。"},
        ])
        agent = ResearchAgent(CFG, tmp_path, offline=True, mode="deep", data_dir=tmp_path,
                              enable_caliber_guard=enabled)
        asyncio.run(agent.run("计算样本收益均值"))
        hints = [m for m in seen["msgs"][-1] if m["role"] == "user" and "Path" in m["content"]]
        assert bool(hints) is enabled


def test_review_of_backtest_code_is_not_an_execution_request(tmp_path, monkeypatch):
    script(monkeypatch, [{"final": "按月独立排序，并将形成期与持有期分开。"}])
    agent = ResearchAgent(CFG, tmp_path, offline=True, data_dir=tmp_path)
    out = asyncio.run(agent.run("请找出回测代码中的前视偏差并说明修正方法。"))
    assert out["status"] == "complete" and "独立排序" in out["answer"]
    assert not agent.tb.log


def test_direct_opening_preserves_substantive_titles_and_deep_mode(tmp_path, monkeypatch):
    for mode, title in (("daily", "## 结论"), ("daily", "## 结论与限制"), ("deep", "## 结论")):
        body = "当前证据不足以确认因果关系。"
        text = f"{title}\n\n{body}"
        script(monkeypatch, [{"final": text}])
        agent = ResearchAgent(CFG, tmp_path, offline=True, mode=mode)
        out = asyncio.run(agent.run("识别条件是否充分？"))
        assert out["clean_answer"] == (body if mode == "daily" and title == "## 结论" else text)


def test_local_month_matching_and_independent_timing_check(tmp_path):
    tb = Toolbox(tmp_path, tmp_path / "run", offline=True)
    output = tb.run("run_local_python", {"code": """
left = pd.DataFrame({'id':['a','a','b'],'month':['2023-12','2024-01','2024-01']})
right = pd.DataFrame({'id':['b','a','a'],'month':['2024-02','2024-01','2024-03'],'r':[8,3,6]})
out = align_months(left, right, by='id', month='month')
assert out['r'].iloc[0] == 3 and pd.isna(out['r'].iloc[1]) and out['r'].iloc[2] == 8
lag = align_months(left, right, by='id', month='month', offset=-1)
assert lag['r'].isna().all()
try:
    align_months(left, pd.concat([right,right]), by='id', month='month')
except pd.errors.MergeError:
    pass
else:
    raise AssertionError('duplicate keys were accepted')
misaligned = left.assign(holding_month=left['month'])
correct = left.assign(holding_month=out['match_month'])
"""})
    assert output["ok"], output
    assert len(output["timing_warnings"]) == 1
    assert "misaligned" in output["timing_warnings"][0]
    disabled = Toolbox(tmp_path, tmp_path / "off", offline=True, enable_caliber_guard=False)
    other = disabled.run("run_local_python", {"code": "df=pd.DataFrame({'ym':['2022-01'],'ym_hold':['2022-01']})"})
    assert other["ok"] and not other["timing_warnings"]
