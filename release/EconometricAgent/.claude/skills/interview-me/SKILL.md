---
name: interview-me
description: Structured intake interview to clarify an ambiguous finance research question before locking research_spec.md. Ported from Sant'Anna workflow.
---

# interview-me

## Purpose
Resolve only the ambiguities that change the **estimand**, **benchmark**, **information cutoff**, or **data eligibility**.

## Steps
1. Identify the exact target instrument (`300308.SZ` vs ambiguous short name) and event date `T` (`YYYY-MM-DD`).
2. Confirm the task family: 描述 / 预测 / 归因 / 因果推断 (`describe` / `forecast` / `attribution` / `did` / `var` / `iv`).
3. Confirm comparison object (沪深300, 申万行业指数, or self-excluded `peer_return`).
4. Confirm return basis (`price_return` vs `total_return`) and information cutoff (`15:00 Asia/Shanghai` unless specified).
5. Save confirmed assumptions to `cases/<case_id>/research_spec.md`.

## Exit Gate
Do not start estimation until ticker, date, benchmark, basis, and cutoff are unambiguous.
