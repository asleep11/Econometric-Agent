---
name: select-model
description: Choose the benchmark and model for the target quantity, write identification.md — main spec, alternative specs, and what the model cannot answer. Use after classify-task, before fetching.
---

# select-model

## Purpose
Write `cases/<case_id>/identification.md` (design half): target quantity, mechanism, candidate
benchmark, main specification, alternative explanations, limits.

## Procedure
1. State the estimand. For the attribution case ("今天下跌有多少跟随大盘"):
   - target = the part of day-T stock return linearly associated with the market return under a
     historical relation; residual = the rest.
2. Main spec (default, matches config): OLS `stock_return = alpha + beta * market_return + eps` on
   the last `main_window` (120) valid fit intervals ending before T; intercept included; SE type
   `hac` (Newey-West); confidence 95%.
3. Alternatives to be run in `robustness` (all logged, none hidden):
   - windows 60 and 250
   - SE conventions classical and HC3
   - industry benchmark (if `industry_return` is available; disclose overlap if the target stock is a
     large index constituent)
4. Write down what the model **cannot** answer: it is not causal; the residual is not "the news
   effect"; an after-close announcement belongs to the next session.
5. Note the comparison-object choice and why (broad-market index e.g. 沪深300).

## Outputs
- `identification.md` (target, mechanism, candidate methods, main spec, alternatives, limits)

## Exit gate
A reader can tell which benchmark is used, why, and exactly what the result will and will not mean.

## Return upstream
If no meaningful comparison object exists in the data → return to `find-data` / tell the user the
question needs a different benchmark.
