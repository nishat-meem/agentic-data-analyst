"""Pydantic models shared by the API, the agent and the tools."""

from datetime import date, datetime
from typing import Annotated, Any, Literal

import pandas as pd
from pydantic import BaseModel, ConfigDict, Field, StringConstraints, model_validator

LLMStatus = Literal["ok", "unreachable", "model_missing"]


class HealthResponse(BaseModel):
    status: Literal["ok"]
    llm: LLMStatus
    llm_model: str


# --- Database schema (read by the LLM prompt, the validator and the sidebar) ---


class ColumnInfo(BaseModel):
    model_config = ConfigDict(frozen=True)

    name: str
    type: str
    nullable: bool
    primary_key: bool = False
    description: str | None = None
    # Text columns only: every distinct value when `all_values_listed`, else a few common ones.
    sample_values: list[str] = []
    all_values_listed: bool = False


class ForeignKey(BaseModel):
    model_config = ConfigDict(frozen=True)

    column: str
    ref_table: str
    ref_column: str


class TableInfo(BaseModel):
    model_config = ConfigDict(frozen=True)

    name: str
    description: str | None = None
    row_count: int
    columns: list[ColumnInfo]
    foreign_keys: list[ForeignKey] = []

    @property
    def column_names(self) -> list[str]:
        return [c.name for c in self.columns]


class DateRange(BaseModel):
    model_config = ConfigDict(frozen=True)

    column: str  # e.g. "orders.order_date"
    min: str | None  # ISO dates; None when the table is empty
    max: str | None


class DatabaseSchema(BaseModel):
    model_config = ConfigDict(frozen=True)

    tables: list[TableInfo]
    date_range: DateRange
    glossary: dict[str, str]

    @property
    def table_names(self) -> list[str]:
        return [t.name for t in self.tables]

    def table(self, name: str) -> TableInfo | None:
        """Look up a table by name (case-insensitive, like SQLite)."""
        return next((t for t in self.tables if t.name.lower() == name.lower()), None)


# --- SQL generation (LLM output) ---


class SQLGenerationResponse(BaseModel):
    """What the LLM must return for a question (JSON schema sent to Ollama)."""

    sql: str = Field(description="One SQLite SELECT query that answers the question")
    explanation: str = Field(description="One short sentence: what the query computes")
    tables_used: list[str] = Field(default_factory=list, description="Tables the query reads")


# --- Intent ---

Intent = Literal["data_question", "ambiguous", "out_of_scope"]


class IntentResponse(BaseModel):
    """What the LLM must return when it classifies a question (JSON schema sent to Ollama)."""

    intent: Intent = Field(
        description="data_question: answerable from the sales data; ambiguous: about the data "
        "but unclear; out_of_scope: anything else, including changing data"
    )
    reason: str = Field(description="One short sentence explaining the choice")
    clarification_question: str | None = Field(
        default=None, description="Only for ambiguous: one short question back to the user"
    )


# --- SQL validation ---


class ValidationResult(BaseModel):
    """Outcome of `validate_sql`. Errors are written so the LLM can fix its own query."""

    is_valid: bool
    errors: list[str] = []
    warnings: list[str] = []
    tables: list[str] = []  # database tables the query reads (CTE names excluded)
    columns: list[str] = []  # "table.column" of every database column it references


# --- SQL execution ---


class QueryResult(BaseModel):
    """Rows returned by `execute_sql` (JSON-friendly: rows are lists of plain values)."""

    columns: list[str]  # unique names, in SELECT order
    rows: list[list[Any]]
    row_count: int  # rows returned (after the row cap)
    truncated: bool  # True when the query produced more than the row cap
    duration_ms: float

    def to_dataframe(self) -> pd.DataFrame:
        return pd.DataFrame(self.rows, columns=self.columns)


# --- Analysis ---

# The registry names in `analysis_tool.ANALYSIS_FUNCTIONS` (a test keeps them in sync).
AnalysisName = Literal[
    "summary_stats",
    "top_n",
    "share_of_total",
    "period_over_period",
    "compare_groups",
    "trend",
    "biggest_change",
]


ChartType = Literal["metric", "line", "bar", "pie", "table"]
ChartHint = Literal["auto", "line", "bar", "pie", "table"]


class AnalysisPlan(BaseModel):
    """What the LLM must return when it picks an extra analysis (JSON schema sent to Ollama)."""

    function: AnalysisName | Literal["none"] = Field(
        description="The analysis to run on the result, or none if the rows already answer it"
    )
    # Required, not defaulted: with an optional field, Ollama's schema-constrained output let
    # llama3.2 leave params out entirely.
    params: dict[str, Any] = Field(
        description="The function's params, using exact column names ({} for none)"
    )
    chart_hint: ChartHint = Field(
        description="line for periods over time, bar to compare categories, pie only for "
        "shares of one whole (3 to 6 parts), table when a chart would not help, auto if unsure"
    )
    reason: str = Field(description="One short sentence explaining the choice")


class AnalysisResult(BaseModel):
    """Output of an analysis function (`app/tools/analysis_tool.py`). JSON-friendly."""

    name: str  # the registry name of the function that produced it
    summary: dict[str, Any]  # key numbers, rounded; None where a value can't be computed
    table: list[dict[str, Any]] | None = None  # per-row detail, if any
    text_facts: list[str]  # short sentences with formatted numbers, for the answer prompt


# --- Charts ---


class ChartSpec(BaseModel):
    """Which chart shows a result, chosen by rules (`visualization_tool.choose_chart`)."""

    type: ChartType
    x: str | None = None  # category or period column (None for metric and table)
    y: list[str] = []  # numeric column(s), one series each
    series: str | None = None  # long format: this column's values become the series
    orientation: Literal["v", "h"] = "v"  # bars: horizontal for many categories
    title: str = ""
    reason: str = ""  # why this chart (for the trace)


# --- Dashboard ---

ALL = "All"  # filter value meaning "no filter"


class FilterOptions(BaseModel):
    """Allowed filter values, read from the data (dates are the order-date range)."""

    min_date: date
    max_date: date
    years: list[int]
    regions: list[str]
    categories: list[str]


class DashboardFilters(BaseModel):
    start: date
    end: date
    region: str = ALL
    category: str = ALL


class DashboardCard(BaseModel):
    id: str
    title: str
    kind: Literal["kpi", "line", "bar"]
    columns: list[str]
    rows: list[list[Any]]
    sql: str
    params: list[Any]  # bound to the `?` placeholders, in order
    row_count: int
    duration_ms: float
    note: str | None = None  # e.g. which period a change is compared with


class DashboardResponse(BaseModel):
    filters: DashboardFilters
    options: FilterOptions
    cards: list[DashboardCard]


# --- Agent ---

TraceStatus = Literal["ok", "error"]
# needs_clarification: the question was ambiguous, the answer asks back.
# unsupported: off-topic or a request to change data / reveal instructions; nothing was run.
AgentStatus = Literal["success", "error", "needs_clarification", "unsupported"]


class TraceEvent(BaseModel):
    """One completed agent step, shown in the UI as "N steps completed"."""

    node: str
    status: TraceStatus
    detail: str
    duration_ms: float


class AnalystResult(BaseModel):
    """Everything the agent produced for one question."""

    question: str
    status: AgentStatus
    answer: str
    sql: str | None = None
    explanation: str | None = None
    columns: list[str] = []
    rows: list[list[Any]] = []
    row_count: int = 0
    truncated: bool = False
    trace: list[TraceEvent] = []
    intent: Intent | None = None  # None if classification was skipped or failed
    analysis: AnalysisResult | None = None  # extra analysis, if one was planned and ran
    chart_spec: ChartSpec | None = None  # the chosen chart (metric and table have no figure)
    chart: dict[str, Any] | None = None  # Plotly figure JSON, uncolored: the UI themes it
    attempts: int = 0  # SQL generations: 1 = right first time, 2+ = corrected
    latency_ms: float
    error: str | None = None


# --- Analyst API ---

QUESTION_MIN_CHARS = 3
QUESTION_MAX_CHARS = 500


class QueryRequest(BaseModel):
    question: Annotated[
        str,
        StringConstraints(
            strip_whitespace=True, min_length=QUESTION_MIN_CHARS, max_length=QUESTION_MAX_CHARS
        ),
    ]


class QueryResponse(AnalystResult):
    """POST /analyst/query reply: the agent's full result (answer, SQL, rows, trace)."""


# --- Query history (data/app.db) ---

HISTORY_DEFAULT_LIMIT = 20
HISTORY_MAX_LIMIT = 100


class HistoryItem(BaseModel):
    """One past question, as listed by GET /analyst/history (newest first)."""

    id: int
    created_at: datetime  # UTC
    question: str
    status: AgentStatus
    row_count: int
    latency_ms: float


class HistoryEntry(HistoryItem):
    """GET /analyst/history/{id}: the item plus the full reply, to show it again."""

    result: AnalystResult


# --- Evaluation (evaluation/test_cases.json) ---

EvalCategory = Literal[
    "aggregation",
    "filtering",
    "multi_table",
    "date",
    "ranking",
    "comparison",
    "ambiguous",
    "unsupported",
]


class ExpectedResult(BaseModel):
    """The ground truth: what `expected_sql` returns on the real database."""

    model_config = ConfigDict(extra="forbid")

    columns: list[str]
    rows: list[list[Any]]
    row_count: int


class EvalCase(BaseModel):
    """One evaluation question with its ground truth.

    Answerable cases (`expected_status="success"`) carry the SQL that defines the right
    answer; `evaluation/compute_expected.py` runs it and fills `expected_result`. The other
    cases (asking back, declining) have no SQL, result or chart."""

    model_config = ConfigDict(extra="forbid")

    id: Annotated[str, StringConstraints(pattern=r"^[a-z][a-z0-9_]+$")]
    question: Annotated[str, StringConstraints(min_length=3, max_length=500)]
    category: EvalCategory
    difficulty: Literal["easy", "medium", "hard"]
    expected_status: AgentStatus
    expected_sql: str | None = None
    expected_result: ExpectedResult | None = None  # filled by compute_expected
    expected_chart: ChartType | None = None
    expected_analysis: AnalysisName | None = None  # only where one function clearly fits
    order_matters: bool = False  # rankings: the row order is part of the answer
    notes: str = ""

    @model_validator(mode="after")
    def _fits_status(self) -> "EvalCase":
        if self.expected_status == "success":
            if not self.expected_sql or not self.expected_chart:
                raise ValueError("an answerable case needs expected_sql and expected_chart")
        elif self.expected_sql or self.expected_result or self.expected_chart:
            raise ValueError("only answerable cases have expected SQL, result or chart")
        return self
