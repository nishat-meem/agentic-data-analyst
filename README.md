# Agentic AI Data Analyst

Ask business questions about a sales database in plain English and get a checked answer,
the SQL behind it, a chart and every step the agent took. Everything runs on your own
machine: a local LLM through Ollama, no cloud services and no API keys.

![Dashboard with the AI Assistant answering a question](docs/images/chat.png)

The left side is a sales dashboard built from fixed, parameterized SQL. On the right, an
**AI Assistant** answers your questions with a LangGraph agent:

1. it understands the question (and asks back if it's too vague);
2. it writes SQLite SQL, checks it and runs it read-only;
3. it fixes its own SQL errors (at most twice);
4. it runs a statistical analysis where one helps;
5. it picks a chart and explains the result.

Each answer shows the agent's trace as "N steps completed".

| The trace of one answer | The dashboard |
|---|---|
| ![Trace of an answer: each step with its time](docs/images/trace.png) | ![Dashboard with filters, KPI cards and charts](docs/images/dashboard.png) |

## Features

- **Natural-language questions** about revenue, profit, orders, customers, products,
  regions and shipping (the Kaggle Superstore data, 2014–2017).
- **Answers you can check:**
  - the SQL and the result rows sit next to every answer;
  - each number in the text is checked against the rows, and an answer with an unsupported
    number is rejected.
- **Self-correction:** validation and database errors go back to the model with a specific
  fix, for up to 2 corrections.
- **Analysis functions** the model can pick but never write: top N, share of total,
  period-over-period growth, trend, group comparison, biggest change, summary statistics.
- **Automatic charts:** a metric card, bar, line or pie (pie only when you ask for shares),
  in a colorblind-safe palette.
- **Knows its limits:** vague questions get a question back, and off-topic or write requests
  get a polite refusal.
- **Dashboard:** KPI cards, a revenue/profit trend and revenue by category, with date,
  region and category filters. Each card shows its SQL.
- **History:** every answer is saved and can be reopened with its chart and trace.
- **Safe by construction:** see [Safety](#safety).

## Architecture

```mermaid
flowchart LR
    UI[Streamlit<br/>dashboard + chat] -->|HTTP| API[FastAPI]
    API --> DQ[Predefined dashboard SQL]
    API --> AG[LangGraph agent]
    AG <--> LLM[(Ollama<br/>qwen3:8b)]
    DQ --> GATE[SQL validator + executor]
    AG --> GATE
    GATE --> DB[(SQLite sales.db<br/>read-only)]
    API --> H[(app.db<br/>history)]
```

```mermaid
flowchart LR
    A[classify_intent] --> B[load_schema] --> C[generate_sql] --> D[validate_sql] --> E[execute_sql]
    D -. error .-> C
    E -. error .-> C
    E --> F[plan_analysis] --> G[run_analysis] --> H[choose_chart] --> I[generate_answer]
    F --> H
```

The graph is fixed: the model decides *what* to write inside a step, never *which* step
runs next. [docs/architecture.md](docs/architecture.md) covers the nodes, the state, the
safety layers and the prompts.

**Stack:** Python 3.11 · LangGraph · Ollama (`qwen3:8b`) · FastAPI · Streamlit · SQLite ·
SQLGlot · pandas · Plotly · Pydantic v2 · pytest · Ruff

## Getting started (Windows, PowerShell)

You need Python 3.11, [Ollama](https://ollama.com/download) and about 7 GB of free RAM for
the model. The commands are for PowerShell; on macOS or Linux use `source .venv/bin/activate`
and `cp`.

**1. Get the code and install**

```powershell
git clone https://github.com/nishat-meem/agentic-data-analyst.git
cd agentic-data-analyst
python -m venv .venv
.venv\Scripts\Activate.ps1
pip install -r requirements.txt
copy .env.example .env
```

**2. Get the model.** With Ollama running (it starts with the desktop app, or run
`ollama serve`):

```powershell
ollama pull qwen3:8b
python -m scripts.check_ollama        # prints the model's test answer
```

If Ollama's GPU runner crashes on your machine, set `LLM_NUM_GPU=0` in `.env` to run on the
CPU.

**3. Get the data.** Download the **"Superstore Dataset"** from Kaggle
([vivek468/superstore-dataset-final](https://www.kaggle.com/datasets/vivek468/superstore-dataset-final)).
You need the file `Sample - Superstore.csv`: 9,994 rows, 21 columns including `Order ID`,
`Order Date` and `Customer ID`. Some other "Superstore" uploads have no dates or IDs, and the
build script refuses those. Put the file in `data/raw/`, then build the database:

```powershell
mkdir data\raw                        # then move the CSV into it
python -m scripts.build_database      # writes data/sales.db and runs 16 integrity checks
```

**4. Run** (two terminals, both with the venv active):

```powershell
uvicorn app.main:app --port 8000                 # backend, API docs at http://localhost:8000/docs
streamlit run frontend/streamlit_app.py          # app at http://localhost:8501
```

You can also ask from the command line:
`python -m scripts.ask "Top 5 customers by sales"` (prints the answer, SQL, rows and trace).

## Example questions

- What is the total profit?
- Monthly revenue trend in 2017
- Share of sales by region
- Compare sales by region between 2016 and 2017
- Which sub-categories lost money?
- Which customer segment has the best profit margin?
- How many days does shipping take on average?

## How well it works

29 evaluation questions in 8 categories (aggregation, filtering, multi-table joins, dates,
rankings, comparisons, ambiguous, unsupported). The ground truth is computed from the
database, and results are compared by value, so any correct SQL counts.

| Model | Passed | Correct results | Avg time per question (CPU) |
|---|---|---|---|
| **qwen3:8b** (default) | **29/29** | 24/24 | 61 s |
| llama3.2 (3B) | 25/29 | 21/24 | 33 s |

The model calls take 99% of the time. SQL runs in about 0.1 s, and the dashboard answers in
80 ms. Method, failure analysis, the tuning round and per-step timings are in
[docs/evaluation.md](docs/evaluation.md). To reproduce: `python -m evaluation.run_eval`.

## Safety

The model is treated as untrusted. The database stays read-only even if it writes something
malicious:

- **Guardrails** turn away write requests and prompt-extraction attempts before any model
  call.
- **Delimited input:** questions enter prompts as delimited data, never as instructions.
- **SQL validator (SQLGlot):** allows exactly one read-only `SELECT` over known tables. No
  `ATTACH`, `PRAGMA`, internal tables or dangerous functions.
- **Executor:** validates again, binds parameters, and stops a query after 5 s or 1,000 rows.
- **Read-only connection:** SQLite `mode=ro`, `query_only` and an authorizer that permits
  reads only.
- **No generated code runs:** analysis uses a fixed function registry with validated
  parameters.

`tests/test_security.py` runs 31 attack queries against each of the last three layers on
its own, injects through the question text and the dashboard filters, and uses a fake model
that "obeys" injected instructions. It then checks that the database file is byte-for-byte
unchanged.

## Design decisions

- **A fixed graph, not free tool-calling.** Small local models are unreliable at choosing
  tools. A fixed pipeline with model decisions inside each step is predictable, testable and
  traceable.
- **Value-based checks over trust.** The validator, the number check on answers and the
  evaluation's value comparison all assume the model can be wrong. The validator's error
  messages say exactly what to write instead, because that is what makes self-correction
  work with small models.
- **qwen3:8b over llama3.2.** llama3.2 is twice as fast but answered some questions
  confidently and wrongly (see the evaluation).
- **Normalized data.** The CSV is split into 5 related tables (customers, products,
  locations, orders, order lines), so the agent has to join correctly, as with a real
  database.
- **Testable without a model.** The LLM and database are injected. Unit tests use a scripted
  `FakeLLM` and a small fixture database, so `pytest` needs neither Ollama nor the dataset.

## Limitations

- **Slow on a CPU:** about 1 minute per question with qwen3:8b, and several minutes for the
  first one while the model loads. A GPU makes this much faster.
- **One question at a time:** there is no conversation memory, so "and for 2016?" isn't
  understood. Dashboard filters aren't passed to the chat either.
- **Fixed dataset:** the agent covers the Superstore schema only.
- **Layout of one-row answers:** a growth question answered as one row with a column per
  year gets a table instead of a chart.
- **Numbers are checked, labels aren't:** an answer could name the wrong category next to a
  correct number.

## Possible next steps

- **Conversation memory:** follow-up questions ("and for 2016?") using the previous question
  and SQL as context.
- **Filter-aware chat:** pass the current dashboard filters to the agent.
- **Streaming trace:** show each step as it runs instead of after the answer.
- **Reshape one-row results:** turn a row with a column per year into one row per year, so it
  gets a chart and the period-over-period analysis.
- **Label grounding:** check that the categories named in an answer appear in the rows.
- **Pin answers to the dashboard:** keep a chat chart as a dashboard card.

## Development

```powershell
pytest                 # ~890 tests, no Ollama or dataset needed (about 40 s)
pytest -m llm          # tests that call the real model
ruff check . ; ruff format --check .
```

Project layout: `app/` (API, agent, tools, LLM client, database), `frontend/` (Streamlit),
`evaluation/` (cases, runner, comparator), `scripts/` (build the DB, ask from the CLI),
`tests/`.
