---
name: classify-task
description: Classify a finance question as 描述 (description), 预测 (prediction), 归因 (attribution), or 因果推断 (causal inference) and split compound questions. Use right after understand-question.
---

# classify-task

## Purpose
Decide what kind of answer the data can support, and split a compound question into parts that can
and cannot be answered now.

## Decision table (design doc §2.1)

| User's phrasing | Type | Check first | Deliverable |
| --- | --- | --- | --- |
| 最近股价波动变大了吗 | 描述 description | return convention, window, missing days | volatility + historical comparison |
| 明天的波动会有多大 | 预测 prediction | information available at the time, time order, out-of-sample benchmark | prediction interval + OOS error |
| 今天下跌有多少跟随大盘 | 归因 attribution | benchmark index, estimation window, stability of the relation | explained part + residual |
| 某项政策是否导致股价下跌 | 因果推断 causal | counterfactual, surprise, concurrent shocks, identifying assumptions | conditional effect estimate or evidence gap |

## Procedure
1. Read `research_spec.md`.
2. Assign one type per sub-question. Write the table into `research_spec.md` under "## 问题分类".
3. If one sentence contains two questions (e.g. "多少跟随大盘" + "能否归因于某条新闻"), answer the
   directly estimable part first and list the part that needs extra evidence separately.
4. For 因果推断: check whether a credible counterfactual exists. If not, label the answer as 归因 only.
5. State which stages of the pipeline are required (e.g. 归因 → select-model, run-econometrics;
   因果推断 → check-identification must pass before any estimate is presented as causal).

## Outputs
- "## 问题分类" section appended to `research_spec.md`

## Exit gate
Every sub-question has a type and a matching deliverable; compound questions are split.

## Return upstream
If the question is really predictive or causal and the spec assumes attribution (or vice versa), return
to `understand-question`.
