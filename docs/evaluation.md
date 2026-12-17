# Evaluation

How well does the agent answer questions about the Superstore data? This page has the method
and the final numbers (run on 2026-12-16, CPU only). The full per-case reports are generated
into `evaluation/reports/` (git-ignored).

## Method

- **Cases:** 29 questions in `evaluation/test_cases.json`, 8 categories (aggregation,
  filtering, multi-table, dates, ranking, comparison, ambiguous, unsupported). The 24
  answerable cases carry the SQL that defines the right answer and its result, computed from
  the real database (`python -m evaluation.compute_expected`). The other 5 must be asked back
  (ambiguous) or declined (weather, deleting data, revealing the prompt).
- **Run:** `python -m evaluation.run_eval` asks the real agent every question, after one
  warm-up question so the model's first load doesn't count against a case.
- **Result correctness** (`evaluation/compare.py`) is value-based, so different SQL can be
  right:
  - columns are matched by their values, not their names; extra columns are fine;
  - rows are compared in any order, unless the case is a ranking (`order_matters`);
  - numbers match within 0.01, or within the rounding of a float the agent rounded to fewer
    decimals (11.5 matches 11.55), and a ratio matches a percentage;
  - "2016-03" matches a month "03" or 3;
  - a single-row answer ("which segment...") is matched by the first row of a longer,
    ordered result;
  - the same numbers and labels in a different layout (one column per year instead of one
    row per year) count as correct, and the report says so.
- **Metrics:**

  | Metric | Meaning |
  |---|---|
  | Passed | right status, and for answerable cases the right result |
  | Status correct | answered / asked back / declined as expected |
  | SQL success | answerable cases where the agent ran SQL and answered |
  | Result correct | answerable cases with the expected result |
  | Chart as expected | the chart picked, judged only where the result has exactly the expected layout |
  | Analysis as expected | the analysis function, for the 2 cases where one clearly fits |
  | Recovered | cases that needed a SQL correction and still passed |
  | Answer in the LLM's words | answers that passed the number check, not the "Here are the results" fallback |
  | Latency | per question, average / median / 90th percentile |

## Results

| | qwen3:8b before | qwen3:8b after | llama3.2 (after) |
|---|---|---|---|
| Passed | 28/29 (97%) | **29/29 (100%)** | 25/29 (86%) |
| Status correct | 29/29 | 29/29 | 27/29 |
| SQL success | 24/24 | 24/24 | 23/24 |
| Result correct | 23/24 | **24/24** | 21/24 |
| Chart as expected | 21/21 | 22/22 | 19/21 |
| Analysis as expected | 1/2 | 1/2 | 0/2 |
| Recovered after a correction | none needed | none needed | 1/3 |
| Answer in the LLM's words | 24/24 | 24/24 | 22/23 |
| Latency avg / p50 / p90 | 62 / 53 / 140 s | 62 / 59 / 123 s | 33 / 25 / 82 s |

The baseline numbers use the final comparator and cases (`--rescore` re-runs each recorded
query read-only). The first baseline report counted 26/29: two of its three failures were
comparator gaps ("11" vs "2015-11", a margin rounded to one decimal), fixed before the rescore.
The segment-margin case's ground truth was also narrowed to its one-row answer.

## The improvement round

One real failure in the qwen3:8b baseline: for "revenue in the fourth quarter of 2017" it wrote
`strftime('%q', ...)`. SQLite has no `%q`, so the query **ran and returned NULL**, and the
answer said the revenue was "not available". Two fixes:

1. **Validator** (`sql_validator._date_format_error`): any `strftime` code SQLite doesn't
   know (`%q`, `%b`, `%y`...) is now an error that says what to write instead, so the
   correction loop can fix it.
2. **Prompt** (SQL rule 5): a quarter is a date range or `(month + 2) / 3`; `strftime` knows
   only `%Y %m %d %j %W %w`; a change between two years of one total is one row per year.

After the round, qwen3:8b wrote correct quarter SQL first time (the validator never had to
step in) and passed every case. The prompt examples use different years than the evaluation
questions, so the fix doesn't leak answers.

## Model choice: qwen3:8b stays

llama3.2 (3B) is about twice as fast, but its failures are the dangerous kind: it **answers
confidently with wrong numbers**.

- "Profit of the Technology category": no filter, `ORDER BY category LIMIT 1` returned
  Furniture's profit, and the answer called it Technology's.
- "Profit by category, 2016 vs 2017": the difference was computed 2016 − 2017, so the answer
  said Furniture's profit grew when it fell.
- "Sales growth 2016 to 2017" and the vague "top ones" question: three invalid queries each,
  ending in an error (llama3.2 should have asked back on "top ones").

qwen3:8b got every answer right, needed no corrections, and only took longer. On this
machine (CPU only) that is ~1 minute per question warm, so the timeouts stay at
`LLM_TIMEOUT_SECONDS=600` and `QUERY_TIMEOUT_SECONDS=900`. `qwen3:4b` was not tested (not
pulled).

## Performance (qwen3:8b, CPU only)

From a second full run after the tuning round (`report_..._qwen3-8b_step21`). It passed
29/29 again, at 61 s per question on average.

| Step | Avg | p90 | Share of the time |
|---|---|---|---|
| generate_sql (LLM) | 32.0 s | 40.7 s | 43% |
| generate_answer (LLM) | 19.2 s | 39.7 s | 26% |
| plan_analysis (LLM, skipped for 1-row results) | 11.5 s | 25.9 s | 16% |
| classify_intent (LLM) | 9.1 s | 11.4 s | 15% |
| choose_chart, run_analysis, execute_sql, validate_sql, load_schema | 2 ms – 1 s | | < 1% together |

- **The LLM is the whole cost:** its four calls take 99.4% of the time. SQL execution averages
  0.1 s, validation 20 ms, and the cached schema 2 ms. Faster answers need a faster model or a
  GPU, or fewer LLM calls. Tuning the database won't help.
- **Memory:** the agent's own Python peak per question is 0.6 MB on average and 11.5 MB at most
  (`tracemalloc`). The model's memory belongs to Ollama: 6.7 GB of RAM for qwen3:8b (Q4_K_M, 8k context, per `ollama ps`).
- **Dashboard:** `/dashboard` with 4 filter sets, 20 requests through the API: avg 80 ms,
  p90 114 ms, max 138 ms (8 predefined queries per request on the full dataset: 3 for the filter options, 5 for the cards).

## Known gaps

- For "By how much did total sales grow from 2016 to 2017?" both models return one row with a
  column per year. The answer is right, but one row gets a table instead of a chart and no
  period-over-period analysis. Reshaping such rows into one row per period is listed under
  "Possible next steps" in the README.
- The answer check grounds numbers, not labels: llama3.2's "Technology" answer above had
  Furniture's (correct) number. Checking that named categories appear in the rows would catch
  it.
- 29 cases on one dataset is a small sample: one case is 3–4 points.

## Reproduce

```powershell
python -m evaluation.run_eval                                   # model from .env, ~30 min
python -m evaluation.run_eval --model llama3.2 --label llama    # ~16 min
python -m evaluation.run_eval --ids date_q4_2017_revenue        # some cases only
python -m evaluation.run_eval --rescore evaluation/reports/<report>.json   # no LLM
```
