# Architecture

How the app is put together: the two query paths, the agent's graph and state, the safety
layers and the prompts. For the measured accuracy and speed see
[evaluation.md](evaluation.md).

## Components

```mermaid
flowchart LR
    subgraph Frontend["Streamlit (frontend/)"]
        SB[Sidebar<br/>status + schema]
        DB[Dashboard tab<br/>filters, KPIs, charts]
        HI[History tab]
        CP[AI Assistant panel]
    end
    subgraph Backend["FastAPI (app/)"]
        R1["GET /dashboard"]
        R2["POST /analyst/query"]
        R3["GET /analyst/history"]
        Q[dashboard/queries.py<br/>predefined SQL]
        AG[AnalystAgent<br/>LangGraph]
        V[sql_validator]
        X[sql_executor<br/>timeout + row cap]
    end
    OL[(Ollama<br/>qwen3:8b)]
    S[(data/sales.db<br/>read-only)]
    H[(data/app.db<br/>history)]

    DB --> R1 --> Q --> V --> X --> S
    CP --> R2 --> AG
    AG <--> OL
    AG --> V
    R2 --> H
    HI --> R3 --> H
```

- The frontend has no SQL and no business logic: `frontend/api_client.py` is its only way
  out, and it renders what the API returns.
- **Two query paths, one gate.** Dashboard cards run fixed SQL from `app/dashboard/queries.py`,
  with filter values bound as `?` parameters. The agent writes its own SQL. Both go through
  the same validator and executor on the same read-only connection.
- Query history lives in a separate, writable `data/app.db`. The app refuses to start if it
  points at the sales database.

## The agent graph

A fixed LangGraph state machine (`app/agents/graph.py`). The LLM decides only *inside*
nodes (which intent, which SQL, which analysis, what to say), never which node runs next.

```mermaid
flowchart TD
    START((start)) --> CI[classify_intent]
    CI -->|unsupported / ambiguous| END1((end:<br/>decline or ask back))
    CI -->|data question| LS[load_schema]
    LS --> GS[generate_sql]
    GS --> VS[validate_sql]
    VS -->|valid| ES[execute_sql]
    VS -->|error, corrections left| GS
    ES -->|error, corrections left| GS
    ES -->|rows| PA[plan_analysis]
    PA -->|a function was planned| RA[run_analysis]
    PA -->|none / skipped| CC[choose_chart]
    RA --> CC
    CC --> GA[generate_answer]
    GA --> END2((end: answer))
    VS -->|no corrections left| RE[respond_error]
    ES -->|no corrections left| RE
    GS -->|LLM failure| RE
    RE --> END3((end: error))
```

| Node | LLM? | What it does |
|---|---|---|
| `classify_intent` | yes | Guardrails first (write requests, prompt extraction: no LLM call), then `data_question`, `ambiguous` (ask back) or `out_of_scope` (decline) |
| `load_schema` | | Cached schema with table and column descriptions and a glossary |
| `generate_sql` | yes | One SQLite query as JSON (`sql`, `explanation`, `tables_used`); on a retry it also sees the failed SQL and the error |
| `validate_sql` | | SQLGlot checks: one read-only SELECT, known tables and columns, no internal tables or dangerous functions, sensible query shape |
| `execute_sql` | | Read-only run with a timeout and a row cap |
| `plan_analysis` | yes* | Picks one function from a fixed registry, with parameters, plus a chart hint. *Skipped without the LLM for < 2 rows, no numeric column or a capped result |
| `run_analysis` | | `summary_stats`, `top_n`, `share_of_total`, `period_over_period`, `compare_groups`, `trend` or `biggest_change`, with Pydantic-validated parameters |
| `choose_chart` | | Rule-based: metric, bar, line, pie (only for share questions, 3–6 parts) or table |
| `generate_answer` | yes | A short explanation; every number must appear in the rows, the question or the analysis, otherwise one retry, then a plain "Here are the results" |
| `respond_error` | | A user-facing message plus the last SQL tried |

Every node is a small method decorated with `@traced`. The decorator records a
`TraceEvent` (node, ok/error, detail, duration) and turns an unexpected exception into an
error state, so `AnalystAgent.run()` never raises. The UI shows the trace under each answer
as "N steps completed".

### State

`AgentState` (`app/agents/state.py`) is one dict that flows through the graph. Nodes return
partial updates; `trace` has an append reducer.

| Field | Set by | Meaning |
|---|---|---|
| `question` | caller | The user's question |
| `intent` | classify_intent | `data_question`, `ambiguous` or `out_of_scope`, with a reason |
| `schema`, `schema_text` | load_schema | Parsed schema and its prompt text |
| `sql`, `explanation` | generate_sql | The query and the model's one-line explanation |
| `validation` | validate_sql | Errors, warnings, tables and columns used |
| `query_result` | execute_sql | Columns, rows, row count, `truncated`, duration |
| `analysis_plan`, `analysis` | plan / run_analysis | The chosen function and its facts |
| `chart_spec`, `chart` | choose_chart | Chart type and an uncolored Plotly figure (JSON) |
| `answer` | generate_answer / classify_intent / respond_error | What the user reads |
| `status` | any node | running → success, error, needs_clarification or unsupported |
| `error`, `error_node` | failing node | Message and where it happened |
| `attempts` | generate_sql | SQL generations so far (bounds the correction loop) |
| `trace` | every node | The steps shown in the UI |

The API returns all of this as an `AnalystResult` (`app/schemas/models.py`), which the
history stores whole, so a past answer re-renders with its chart and trace.

## Safety layers

The LLM is treated as untrusted: it can be wrong or be talked into anything, so nothing it
writes is trusted.

| Layer | Where | Stops |
|---|---|---|
| 1. Guardrails | `tools/guardrails.py` | Write requests and prompt-extraction attempts, before any LLM call |
| 2. Delimited input | `llm/prompts.py` (`delimit`) | The question (and failed SQL, error text) enters prompts as marked data, never as instructions |
| 3. SQL validator | `tools/sql_validator.py` | Anything but one SELECT: writes, stacked queries, ATTACH/PRAGMA, `sqlite_*` tables, dangerous functions, unknown names |
| 4. Executor | `tools/sql_executor.py` | Validates again (callers aren't trusted), binds parameters, stops queries after 5 s, caps rows at 1,000 |
| 5. Read-only connection | `database/connection.py` | URI `mode=ro` + `PRAGMA query_only=ON` + an authorizer that allows reads only |
| 6. Fixed analysis | `tools/analysis_tool.py` | The LLM never writes executable code: it picks a registered function and its parameters are validated |
| 7. Bounded loop | `agents/graph.py` | At most 2 SQL corrections, then a clean error |

`tests/test_security.py` attacks layers 3, 4 and 5 *separately* (31 attack queries, each
refused by every layer on its own), plus injection through the question and the dashboard
filters and a FakeLLM that "obeys" an injected instruction. It also checks that the database
file's hash is unchanged.

## Prompts

All prompts live in `app/llm/prompts.py`. Each task has its own **constant system prompt**
(rules, schema, examples), and the question goes only in the user prompt. Ollama then keeps
each system prompt's processed prefix cached between questions, which matters on a CPU.

| Prompt | Output | Notes |
|---|---|---|
| Intent | JSON: intent, reason, clarification question | 9 examples: data questions, ambiguous ones, and off-topic or forecast requests |
| SQL | JSON: sql, explanation, tables_used | 9 numbered rules (joins, glossary, dates, quarters, aliases, grouping), the schema and 7 runnable examples. In correction mode it adds the failed SQL, the error and the relevant columns |
| Analysis | JSON: function, params, chart_hint, reason | The registry's one-line descriptions, plus hints computed from the result (e.g. year column pairs) |
| Answer | Text | The rows (up to 20), the row count and the analysis facts; numbers outside them are rejected |

Structured output uses Ollama's JSON-schema mode with Pydantic models. Every field the model
must fill is *required*: small models silently skip optional ones. Few-shot examples must
stay valid and runnable (tested), and must differ from the evaluation questions (tested).

## Frontend

- `frontend/streamlit_app.py` holds the layout only: a wide page, the dashboard and History
  tabs on the left (`st.columns([2.2, 1])`), the AI Assistant on the right, status and
  schema in the sidebar.
- `components/`:
  - `dashboard.py`: filters, KPI cards and charts;
  - `chat_panel.py`: the trace, answer, chart, SQL and data of every reply;
  - `history.py`: the list of past questions and a selected answer;
  - `charts.py`: the shared Plotly theme and a colorblind-safe palette (revenue is always
    blue, profit always orange).
- The agent's charts arrive uncolored; the frontend colors them, so the backend has no
  styling code.
