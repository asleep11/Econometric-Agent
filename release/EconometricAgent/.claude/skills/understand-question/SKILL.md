---
name: understand-question
description: Turn a finance question into research_spec.md — target, dates, frequency, comparison object, unit, information cutoff. Use as the first step for any new case or when the user's question is ambiguous.
---

# understand-question

## Purpose
Write `cases/<case_id>/research_spec.md` so the rest of the workflow has an unambiguous object.

## Inputs
- The user's question (any language).
- Today's date and the trading calendar (a weekend/holiday "today" must be mapped to the last session
  or to the next session — state which).

## Procedure
1. Restate the question in one sentence. If "today" is used, replace it with an explicit trading date T
   (the last completed session unless the user says otherwise).
2. Fill the spec fields:
   - 标的 (instrument + name + exchange, e.g. 中际旭创 300308.SZ)
   - 事件日 T (explicit YYYY-MM-DD)
   - 频率 (daily unless stated), 窗口 (history needed for the main window + sensitivity windows)
   - 比较对象 / 基准 (e.g. 沪深300; industry index optional)
   - 单位与口径 (returns in decimals in the model; report in %; price_return vs total_return)
   - 信息截止时间 (for day-T explanation: T's close 15:00 Asia/Shanghai unless stated otherwise)
   - 要回答的问题 and 不回答的问题
3. Ask the user only questions that change the estimand or its interpretation (e.g. which benchmark,
   whether T is the last session). Do not ask about things you can default.
4. Write `research_spec.md` with a "状态: draft" line; mark "状态: confirmed" once the user accepts or
   the defaults are clearly stated as assumptions.

## Outputs
- `research_spec.md`

## Exit gate
Target, date, frequency, comparison object, unit, and information cutoff are all explicit. If a key
object is ambiguous (wrong ticker, unclear date), stop and ask.

## Return upstream
If the user changes the question later, rewrite `research_spec.md` and re-check `identification.md`.
