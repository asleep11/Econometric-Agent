"""v0.7.2 handoff cases 01–09, 15: one structured plan that matches what the user asked."""
import datetime as dt

import pytest

from econ_agent.datahub import planner

T = dt.date(2026, 12, 22)


def plan(q, ctx=None, **kw):
    return planner.make_plan(q, today=T, context=ctx, **kw)


# 01 — the three-turn acceptance scenario
def test_three_rounds():
    p1 = plan("返回国债收益率，探究美元降息对国债收益率影响")
    assert p1.task == "event_analysis" and p1.event["subject"] == "fed" and p1.event["claimed"] == "cut"
    assert p1.required_variables == [] and "lpr_1y" not in p1.variables
    assert any("发行国" in m for m in p1.missing) and any("研究年月" in m for m in p1.missing)
    assert any("美元降息" in n for n in p1.notes)

    p2 = plan("2026 12月 10年期 中国", p1.slots)
    assert p2.operation == "supplement" and not p2.missing
    assert p2.required_variables == ["cgb_10y"] and p2.variables == ["cgb_10y", "fed_funds_upper"]
    assert p2.event == {"subject": "fed", "year": 2026, "month": 12, "claimed": "cut"}
    assert p2.verification == "pending" and (p2.study_start, p2.study_end) == ("2026-12-01", "2026-12-22")

    p3 = plan("那换成5年期呢？", p2.slots)
    assert p3.operation == "replace" and p3.required_variables == ["cgb_5y"]
    assert "cgb_10y" not in p3.variables and p3.event == p2.event and "lpr_1y" not in p3.variables


def test_replace_to_unsupported_tenor_reports_gap():
    p2 = plan("2026年12月美联储降息对中国10年期国债的影响")
    p3 = plan("换成7年期呢", p2.slots)
    assert p3.required_variables == [] and any("7 年期" in m for m in p3.missing)


def test_replace_year_and_country():
    p2 = plan("2026年12月美联储降息对中国10年期国债的影响")
    assert plan("换成2024年12月", p2.slots).event["year"] == 2024
    us = plan("那美国呢？", p2.slots)
    assert us.required_variables == ["ust_10y"] and us.event["subject"] == "fed"


def test_new_topic_drops_old_event():
    p2 = plan("2026年12月美联储降息对中国10年期国债的影响")
    p = plan("中国CPI走势", p2.slots)
    assert p.operation == "new" and p.event is None and p.variables == ["cn_cpi_yoy"]


# 02 is in test_chat_context.py (needs the orchestrator)

# 03 / 04
@pytest.mark.parametrize("q,key", [
    ("2年期美债收益率", "ust_2y"), ("美国2年期国债收益率", "ust_2y"), ("美国两年期国债收益率", "ust_2y"),
    ("中国2年期国债收益率", "cgb_2y"), ("查中国一年期LPR", "lpr_1y"), ("5年期LPR", "lpr_5y"),
    ("美国10年期国债收益率", "ust_10y"), ("中国30年期国债", "cgb_30y"),
])
def test_issuer_and_tenor(q, key):
    assert plan(q).required_variables == [key]


@pytest.mark.parametrize("q", ["2024年12月，美联储降息对中国10年期国债收益率有什么影响？",
                               "美联储降息对中国国债收益率的影响", "降息对国债收益率影响"])
def test_no_lpr_unless_asked(q):
    assert "lpr_1y" not in plan(q).variables


def test_lpr_when_asked():
    p = plan("2026年11月LPR调整了吗")
    assert p.event["subject"] == "lpr" and "lpr_1y" in p.variables


# 05
def test_explain_needs_no_date():
    p = plan("为什么降息了债券价格反而跌了？")
    assert p.task == "explain" and p.event is None and not p.missing


# 06
def test_scenario_is_not_an_event():
    p = plan("假如美联储降息25个基点，中国国债会怎么走？")
    assert p.task == "scenario" and p.event is None
    assert p.scenario == {"subject": "fed", "direction": "cut", "bp": 25.0}


# 07
@pytest.mark.parametrize("q", ["美联储不降息", "美联储暂停加息", "美联储没有降息吗", "美联储维持利率不变"])
def test_negation_is_hold(q):
    p = plan(q)
    assert p.event["claimed"] == "hold"


# 08
def test_house_price_not_beijing_for_nation():
    p = plan("中国房价跟M2有关系吗？")
    assert p.task == "relation" and "house_price_bj" not in p.variables
    assert any("北京不能代表全国" in m for m in p.missing)
    assert plan("北京房价跟M2有关系吗？").variables == ["cn_m2_yoy", "house_price_bj"] or \
        set(plan("北京房价跟M2有关系吗？").variables) == {"cn_m2_yoy", "house_price_bj"}


# 09
@pytest.mark.parametrize("q", ["2024 12月 美联储决议", "2024年12月美联储决议", "2024-12 美联储决议", "2024年十二月美联储决议"])
def test_date_forms(q):
    p = plan(q)
    assert (p.event["year"], p.event["month"]) == (2024, 12)


def test_month_without_year_uses_latest_and_says_so():
    p = plan("12月美联储决议")
    assert p.event["year"] == 2026 and any("未写年份" in n for n in p.notes)


# 10 (planner part)
@pytest.mark.parametrize("q", ["2026年13月中国国债收益率", "2026-02-30 国债", "2026年0月国债"])
def test_invalid_dates(q):
    p = plan(q)
    assert p.input_error and p.task == "invalid" and not p.variables


def test_invalid_date_keeps_context():
    p2 = plan("2026年12月美联储降息对中国10年期国债的影响")
    bad = plan("2026年13月", p2.slots)
    assert bad.input_error and bad.slots["tenor"] == 10 and bad.slots["subject"] == "fed"


# 15 (planner part): a model proposal cannot inject unknown tools or override explicit text
def test_proposal_validated():
    p = plan("美联储降息对国债的影响", proposal={"target_ids": ["cgb_10y", "os.system", "http://x"], "issuer": "CN",
                                              "tenor_years": 10, "subject": "fed", "year": 2026, "month": 12})
    assert p.required_variables == ["cgb_10y"] and p.event["year"] == 2026
    assert sum("不在数据目录" in n for n in p.notes) == 2
    p = plan("中国2年期国债收益率", proposal={"target_ids": ["cgb_10y"], "tenor_years": 10})
    assert p.required_variables == ["cgb_2y"]


def test_proposal_bad_types_dropped():
    p = plan("美联储决议", proposal={"year": "2026; drop", "month": 99, "subject": "ecb", "task": "rm"})
    assert p.event["subject"] == "fed" and p.event.get("latest")


def test_existing_examples_still_plan():
    assert plan("近期CPI、PPI和M2走势").variables == ["cn_cpi_yoy", "cn_ppi_yoy", "cn_m2_yoy"]
    assert set(plan("广东省经济增长和工业增加值情况").variables) == {"region_gdp_index", "region_iva_yoy"}
    assert set(plan("国债期货和螺纹钢期货最近走势").variables) == {"t_futures", "rebar"}
    assert plan("广州 人工智能 政策文件").task == "documents"
    assert plan("中美利差").required_variables == ["cgb_10y", "ust_10y"]
