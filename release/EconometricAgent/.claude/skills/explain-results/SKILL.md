---
name: explain-results
description: Write the plain-language summary for a non-specialist reader from the ledger row and events_aligned.csv — decomposition in words, abnormality without causal overreach, missing checks disclosed.
---

# explain-results

## Inputs
- Adopted row of `specification_ledger.csv`; `events_aligned.csv`; `data_status.json`; `sensitivity.md`

## Procedure
1. Answer the user's questions in order (e.g. "跌了多少" → "多少跟随大盘" → "能否归因于某条新闻").
2. Use only artifact numbers; formats: returns and contributions in percentage points with 2 decimals,
   beta 2–3 decimals, p-value 3 decimals, percentile as integer.
3. Required phrasing pattern (design doc §4):
   - actual return of day T;
   - the return the benchmark move corresponds to under the past N-day relation (β × benchmark);
   - the intercept, the expected return, and how far the actual is from it (unexplained part);
   - a sentence that industry / company news / random moves may all drive the residual;
   - news timing: events first public before T's close are candidates only; after-close events
     "需考察下一交易日的反应" and must not be attributed to day T;
   - if no events were supplied: say the residual cannot be attributed to a specific piece of news.
4. Disclose every missing check from `data_status.json` (`partial`) and every skipped spec.
5. Avoid causal verbs ("导致", "因为") unless `check-identification` explicitly allowed causal language.

## Outputs
- Draft summary text (feeds `report.md` §1 via `generate-report`; keep it identical in content)

## Exit gate
A non-specialist can read the summary; a researcher can find every number in the ledger.
