---
name: check-identification
description: Stress-test the identification claims before estimating — counterfactual, surprise, concurrent shocks, assumptions — and record whether causal language is allowed.
---

# check-identification

## Purpose
Append "## 识别检查" to `identification.md` and decide whether the answer may use causal language.

## Checklist (design doc §2.1, §4)
| Item | Question | If weak |
| --- | --- | --- |
| 反事实 counterfactual | What would the stock have done without the event? Is there a credible comparison? | Report only description/attribution |
| 意外信息 surprise | Was the news already expected/priced? | Cannot claim news effect |
| 同期干扰 concurrent shocks | Industry moves, peer news, macro releases on the same day? | List as confounds; not controlled by a single-index model |
| 时间 availability | Was the information public before T's close (15:00 Asia/Shanghai)? | Move to next tradable session (`events_aligned.csv`) |
| 识别假设 assumptions | What must hold for the residual to be "the news effect"? | State it; without a design it does not hold |
| 数据可行性 viability | Does `data_request.csv` contain the variables needed? | Return to `find-data` |

## Procedure
1. Answer each row above in one or two sentences with the evidence (date, source, artifact).
2. Conclude with one of:
   - **归因 (attribution only)** — the default for the 120-day market-model decomposition.
   - **因果推断 (causal)** — only if a counterfactual/identification strategy exists; otherwise refuse it.
3. List the claims that must NOT appear in the report (e.g. "the stock fell because of the news").

## Outputs
- "## 识别检查" section in `identification.md`

## Exit gate
The claim level is explicit; causal wording is either backed by a design or explicitly ruled out.
