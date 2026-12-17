"""Analysis functions the agent can run on a query result (a DataFrame).

The LLM never writes code here: it picks a name from `ANALYSIS_FUNCTIONS` and supplies
params. `run_analysis` validates them with the function's Pydantic model against the
DataFrame: unknown params are rejected, every `*column` must exist, and value columns must
be numeric. The functions are pure. Each returns an `AnalysisResult` whose `text_facts` are
short sentences with numbers already computed and formatted, so the answer can quote them
instead of doing arithmetic.

Conventions: rows with a missing value are skipped; repeated labels/periods are summed;
percent changes use the absolute old value as the base (so a loss shrinking from -100 to -50
is +50%) and are None when the old value is 0.
"""

import math
import re
from collections.abc import Callable, Iterable
from typing import Any, Literal, NamedTuple

import pandas as pd
from pydantic import (
    BaseModel,
    ConfigDict,
    Field,
    ValidationError,
    ValidationInfo,
    model_validator,
)

from app.schemas.models import AnalysisResult

MAX_FACTS = 8
MAX_TABLE_ROWS = 100
ROUND_DIGITS = 4
FLAT_TREND = 0.01  # |slope| below 1% of the average value per period counts as flat
NO_ROWS = "There are no rows to analyze."


class AnalysisError(ValueError):
    """Params or data don't fit the analysis. The message is fit for the user and the LLM."""


# --- Params ---

NUMERIC_FIELDS = frozenset({"column", "value_column", "before_column", "after_column"})


def is_numeric(series: pd.Series) -> bool:
    return pd.api.types.is_numeric_dtype(series) and not pd.api.types.is_bool_dtype(series)


class AnalysisParams(BaseModel):
    """Base for all params. Validate with `context={"frame": df}` to check the columns.

    Unknown keys are ignored: they can't do anything, and small models often add some.
    """

    model_config = ConfigDict(extra="ignore")

    @model_validator(mode="after")
    def _check_columns(self, info: ValidationInfo) -> "AnalysisParams":
        frame = (info.context or {}).get("frame")
        if frame is None:
            return self
        available = ", ".join(map(str, frame.columns))
        named = [column for field, column in self if field.endswith("column") and column]
        if len(named) != len(set(named)):
            raise ValueError(f"Each column param needs a different column, got {', '.join(named)}.")
        for field, column in self:
            if not field.endswith("column") or column is None:
                continue
            if column not in frame.columns:
                raise ValueError(
                    f"Unknown column `{column}` for {field}. Columns in the result: {available}."
                )
            if field in NUMERIC_FIELDS and not frame.empty and not is_numeric(frame[column]):
                raise ValueError(f"Column `{column}` ({field}) must hold numbers, not text.")
        return self


class SummaryStatsParams(AnalysisParams):
    column: str = Field(description="Numeric column to describe")


class TopNParams(AnalysisParams):
    label_column: str = Field(description="Column naming each row, e.g. customer_name")
    value_column: str = Field(description="Numeric column to rank by")
    n: int = Field(default=5, ge=1, le=50)
    ascending: bool = Field(default=False, description="True for the bottom N")


class ShareOfTotalParams(AnalysisParams):
    label_column: str
    value_column: str


class PeriodOverPeriodParams(AnalysisParams):
    period_column: str = Field(description="Column with years or months, e.g. '2016-03'")
    value_column: str
    group_column: str | None = Field(default=None, description="Optional: one series per group")


class CompareGroupsParams(AnalysisParams):
    group_column: str
    value_column: str
    aggregate: Literal["sum", "mean"] = "sum"


class TrendParams(AnalysisParams):
    period_column: str
    value_column: str
    window: int = Field(default=3, ge=2, le=12, description="Moving-average window")


class BiggestChangeParams(AnalysisParams):
    label_column: str
    before_column: str = Field(description="Numeric column for the earlier period")
    after_column: str = Field(description="Numeric column for the later period")


_YEAR_SUFFIX = re.compile(r"^(.+?)_?((?:19|20)\d\d)$")


def year_column_pairs(columns: Iterable[str]) -> list[tuple[str, str]]:
    """Per measure, the (earliest, latest) columns that differ only by a year suffix, e.g.
    ("sales_2016", "sales_2017"): the wide shape that biggest_change compares."""
    by_measure: dict[str, list[tuple[str, str]]] = {}
    for column in columns:
        if match := _YEAR_SUFFIX.match(column):
            by_measure.setdefault(match.group(1), []).append((match.group(2), column))
    return [(min(years)[1], max(years)[1]) for years in by_measure.values() if len(years) >= 2]


# --- Helpers ---


def _plain(value: Any) -> Any:
    """numpy scalar → Python, NaN → None, floats rounded: safe for JSON."""
    if hasattr(value, "item"):
        value = value.item()
    if isinstance(value, float):
        return None if math.isnan(value) else round(value, ROUND_DIGITS)
    return value


def _records(frame: pd.DataFrame) -> list[dict[str, Any]]:
    return [
        {str(k): _plain(v) for k, v in row.items()}
        for row in frame.head(MAX_TABLE_ROWS).to_dict("records")
    ]


def num(value: float) -> str:
    """1234.5 → '1,234.50', 384.0 → '384', 0.156 → '0.156' (3 significant digits below 1)."""
    if float(value).is_integer():
        return f"{value:,.0f}"
    if abs(value) < 1:
        return f"{value:.3g}"
    return f"{value:,.2f}"


def signed(value: float) -> str:
    return ("+" if value > 0 else "") + num(value)


def pct_text(value: float | None) -> str:
    return "n/a" if value is None else f"{value:+.1f}%"


def pct_change(new: float, old: float) -> float | None:
    if old == 0 or pd.isna(old) or pd.isna(new):
        return None
    return (new - old) / abs(old) * 100


def _empty(name: str) -> AnalysisResult:
    return AnalysisResult(name=name, summary={"rows": 0}, table=None, text_facts=[NO_ROWS])


def _result(
    name: str,
    summary: dict[str, Any],
    facts: Iterable[str],
    table: pd.DataFrame | None = None,
) -> AnalysisResult:
    return AnalysisResult(
        name=name,
        summary={key: _plain(value) for key, value in summary.items()},
        table=_records(table) if table is not None else None,
        text_facts=list(facts)[:MAX_FACTS],
    )


def _totals(frame: pd.DataFrame, by: str | list[str], value: str, how: str = "sum") -> pd.Series:
    """Value per label/period (repeats combined), skipping rows without a value."""
    return frame.dropna(subset=[value]).groupby(by, sort=True)[value].agg(how)


# --- Functions ---


def summary_stats(frame: pd.DataFrame, params: SummaryStatsParams) -> AnalysisResult:
    name, column = "summary_stats", params.column
    values = frame[column].dropna()
    if values.empty:
        return _empty(name)
    summary = {
        "column": column,
        "count": len(values),
        "sum": values.sum(),
        "mean": values.mean(),
        "median": values.median(),
        "min": values.min(),
        "max": values.max(),
        "std": values.std() if len(values) > 1 else None,
    }
    facts = [
        f"{column}: total {num(values.sum())}, average {num(values.mean())}, "
        f"median {num(values.median())}, from {num(values.min())} to {num(values.max())} "
        f"over {len(values):,} rows."
    ]
    if skipped := int(frame[column].isna().sum()):
        rows = "1 row has" if skipped == 1 else f"{skipped} rows have"
        facts.append(f"{rows} no {column} value and {'was' if skipped == 1 else 'were'} skipped.")
    return _result(name, summary, facts)


def top_n(frame: pd.DataFrame, params: TopNParams) -> AnalysisResult:
    name, label, value = "top_n", params.label_column, params.value_column
    data = frame[[label, value]].dropna(subset=[value])
    if data.empty:
        return _empty(name)
    ranked = data.sort_values(value, ascending=params.ascending, kind="stable").head(params.n)
    word = "Bottom" if params.ascending else "Top"
    facts = [
        f"{word} {rank}: {row[label]} with {num(row[value])}."
        for rank, (_, row) in enumerate(ranked.iterrows(), start=1)
    ]
    total = data[value].sum()
    share = None
    if total > 0 and (data[value] >= 0).all():
        share = ranked[value].sum() / total * 100
        facts.insert(
            0,
            f"The {word.lower()} {len(ranked)} make up {share:.1f}% of the total {value} "
            f"({num(ranked[value].sum())} of {num(total)}).",
        )
    summary = {"n": len(ranked), "total": total, "share_pct": share}
    return _result(name, summary, facts, ranked)


def share_of_total(frame: pd.DataFrame, params: ShareOfTotalParams) -> AnalysisResult:
    name, label, value = "share_of_total", params.label_column, params.value_column
    values = _totals(frame, label, value).sort_values(ascending=False, kind="stable")
    if values.empty:
        return _empty(name)
    if (values < 0).any():
        raise AnalysisError(
            f"Shares need values of zero or more, but `{value}` has negative values "
            "(e.g. losses). Use compare_groups instead."
        )
    total = values.sum()
    if total == 0:
        raise AnalysisError(f"The total of `{value}` is 0, so shares can't be computed.")
    shares = values / total * 100
    table = pd.DataFrame({label: values.index, value: values.values, "share_pct": shares.values})
    shown = MAX_FACTS - 1
    facts = [
        f"{group} has {share:.1f}% of the total {value} ({num(amount)} of {num(total)})."
        for group, amount, share in zip(
            values.index[:shown], values[:shown], shares[:shown], strict=True
        )
    ]
    if len(values) > shown:
        facts.append(f"The other {len(values) - shown} together have {shares[shown:].sum():.1f}%.")
    summary = {
        "total": total,
        "groups": len(values),
        "largest": values.index[0],
        "largest_share_pct": shares.iloc[0],
    }
    return _result(name, summary, facts, table)


def _series_changes(values: pd.Series) -> pd.DataFrame:
    """Per period: value, change and % change vs the previous period."""
    previous = values.shift()
    return pd.DataFrame(
        {
            "period": values.index,
            "value": values.values,
            "change": (values - previous).values,
            "change_pct": [pct_change(n, o) for n, o in zip(values, previous, strict=True)],
        }
    )


def _series_facts(changes: pd.DataFrame, value: str, prefix: str = "") -> list[str]:
    first, last = changes.iloc[0], changes.iloc[-1]
    if len(changes) == 1:
        return [f"{prefix}Only one period ({first.period}), so there is no change to compare."]
    total = pct_change(last.value, first.value)
    facts = [
        f"{prefix}{value} went from {num(first.value)} in {first.period} to "
        f"{num(last.value)} in {last.period} ({pct_text(total)})."
    ]
    growth = changes.dropna(subset=["change_pct"])
    if not prefix and len(growth) > 1:
        best = growth.loc[growth.change_pct.idxmax()]
        worst = growth.loc[growth.change_pct.idxmin()]
        facts.append(
            f"Largest rise: {pct_text(best.change_pct)} in {best.period}; "
            f"largest fall: {pct_text(worst.change_pct)} in {worst.period}."
        )
    elif len(changes) > 2:
        facts.append(f"{prefix}Latest change: {pct_text(last.change_pct)} in {last.period}.")
    return facts


def _series_summary(changes: pd.DataFrame) -> dict[str, Any]:
    first, last = changes.iloc[0], changes.iloc[-1]
    return {
        "periods": len(changes),
        "first_period": first.period,
        "last_period": last.period,
        "first_value": first.value,
        "last_value": last.value,
        "total_change_pct": pct_change(last.value, first.value),
        "latest_change_pct": last.change_pct if len(changes) > 1 else None,
    }


def period_over_period(frame: pd.DataFrame, params: PeriodOverPeriodParams) -> AnalysisResult:
    name, period, value, group = (
        "period_over_period",
        params.period_column,
        params.value_column,
        params.group_column,
    )
    if group is None:
        values = _totals(frame, period, value)
        if values.empty:
            return _empty(name)
        changes = _series_changes(values)
        table = changes.rename(columns={"period": period, "value": value})
        return _result(name, _series_summary(changes), _series_facts(changes, value), table)

    totals = _totals(frame, [group, period], value)
    if totals.empty:
        return _empty(name)
    per_group: dict[str, dict[str, Any]] = {}
    group_facts: list[str] = []
    tables = []
    for key, values in totals.groupby(level=0, sort=True):
        changes = _series_changes(values.droplevel(0))
        group_facts += _series_facts(changes, value, prefix=f"{key}: ")
        per_group[str(key)] = {k: _plain(v) for k, v in _series_summary(changes).items()}
        tables.append(changes.assign(group=key))
    overall = _series_changes(_totals(frame, period, value))
    facts = _series_facts(overall, value, prefix="Overall: ")[:1]
    if len(per_group) + 1 <= MAX_FACTS:
        facts += group_facts
    else:  # too many groups to list: count them and name the biggest movers
        facts += _movers(per_group, group)
    table = pd.concat(tables)[["group", "period", "value", "change", "change_pct"]]
    table = table.rename(columns={"group": group, "period": period, "value": value})
    summary = {"overall": {k: _plain(v) for k, v in _series_summary(overall).items()}}
    return _result(name, {**summary, "groups": per_group}, facts, table)


def _movers(per_group: dict[str, dict[str, Any]], group: str, shown: int = 3) -> list[str]:
    """For many groups: how many rose or fell (first to last period), and the extremes."""
    changes = {k: v["total_change_pct"] for k, v in per_group.items()}
    known = sorted(
        ((k, c) for k, c in changes.items() if c is not None), key=lambda kc: kc[1], reverse=True
    )
    rose = sum(1 for _, c in known if c > 0)
    fell = sum(1 for _, c in known if c < 0)
    same = len(known) - rose - fell
    unchanged = f", {same} stayed the same" if same else ""
    facts = [f"Of {len(per_group)} {group} values, {rose} rose{unchanged} and {fell} fell."]
    if rising := [f"{k} ({pct_text(c)})" for k, c in known[:shown] if c > 0]:
        facts.append(f"Largest rises: {', '.join(rising)}.")
    if falling := [f"{k} ({pct_text(c)})" for k, c in reversed(known[-shown:]) if c < 0]:
        facts.append(f"Largest falls: {', '.join(falling)}.")
    return facts


def compare_groups(frame: pd.DataFrame, params: CompareGroupsParams) -> AnalysisResult:
    name, group, value = "compare_groups", params.group_column, params.value_column
    values = _totals(frame, group, value, params.aggregate).sort_values(ascending=False)
    if values.empty:
        return _empty(name)
    measure = f"average {value}" if params.aggregate == "mean" else value
    if len(values) == 1:
        only = values.index[0]
        facts = [f"Only one group: {only} with {measure} {num(values.iloc[0])}."]
        return _result(name, {"groups": 1, "highest": only, "lowest": only}, facts)
    average = values.mean()
    high, low = values.index[0], values.index[-1]
    gap = values.iloc[0] - values.iloc[-1]
    gap_pct = pct_change(values.iloc[0], values.iloc[-1])
    vs_average = [pct_change(v, average) for v in values]
    facts = [
        f"{high} is highest with {measure} {num(values.iloc[0])} "
        f"({pct_text(vs_average[0])} vs the group average of {num(average)}).",
        f"{low} is lowest with {num(values.iloc[-1])} ({pct_text(vs_average[-1])} vs average).",
        f"The gap between {high} and {low} is {num(gap)}"
        + (f"; {high} is {gap_pct:.1f}% higher." if gap_pct is not None else "."),
    ]
    table = pd.DataFrame({group: values.index, value: values.values, "vs_average_pct": vs_average})
    summary = {
        "groups": len(values),
        "highest": high,
        "highest_value": values.iloc[0],
        "lowest": low,
        "lowest_value": values.iloc[-1],
        "average": average,
        "gap": gap,
        "gap_pct": gap_pct,
    }
    return _result(name, summary, facts, table)


def trend(frame: pd.DataFrame, params: TrendParams) -> AnalysisResult:
    name, period, value = "trend", params.period_column, params.value_column
    values = _totals(frame, period, value)
    if values.empty:
        return _empty(name)
    if len(values) < 2:
        only = values.index[0]
        facts = [f"Only one period ({only}): not enough data for a trend."]
        return _result(name, {"periods": 1, "direction": None}, facts)

    x = pd.Series(range(len(values)), dtype=float)
    y = pd.Series(values.values, dtype=float)
    slope = ((x - x.mean()) * (y - y.mean())).sum() / ((x - x.mean()) ** 2).sum()
    mean = y.mean()
    relative = slope / abs(mean) if mean else (math.copysign(math.inf, slope) if slope else 0.0)
    direction = "flat" if abs(relative) < FLAT_TREND else ("up" if slope > 0 else "down")
    moving = values.rolling(params.window, min_periods=params.window).mean()

    first, last = values.index[0], values.index[-1]
    movement = "is roughly flat" if direction == "flat" else f"trends {direction}"
    per_period = f"{relative * 100:+.1f}%" if math.isfinite(relative) else "n/a"
    facts = [
        f"{value} {movement} from {first} to {last}: {signed(slope)} per period on average "
        f"({per_period} of the mean {num(mean)}), over {len(values)} periods.",
        f"Highest: {num(values.max())} in {values.idxmax()}; "
        f"lowest: {num(values.min())} in {values.idxmin()}.",
    ]
    if not pd.isna(moving.iloc[-1]):
        facts.append(f"The latest {params.window}-period moving average is {num(moving.iloc[-1])}.")
    table = pd.DataFrame(
        {period: values.index, value: values.values, "moving_average": moving.values}
    )
    summary = {
        "periods": len(values),
        "direction": direction,
        "slope": slope,
        "slope_pct_of_mean": relative * 100 if math.isfinite(relative) else None,
        "first_period": first,
        "last_period": last,
        "peak_period": values.idxmax(),
        "low_period": values.idxmin(),
        "latest_moving_average": moving.iloc[-1],
    }
    return _result(name, summary, facts, table)


def biggest_change(frame: pd.DataFrame, params: BiggestChangeParams) -> AnalysisResult:
    name = "biggest_change"
    label, before, after = params.label_column, params.before_column, params.after_column
    data = frame.dropna(subset=[before, after]).groupby(label, sort=False)[[before, after]].sum()
    if data.empty:
        return _empty(name)
    data["change"] = data[after] - data[before]
    data["change_pct"] = [pct_change(n, o) for n, o in zip(data[after], data[before], strict=True)]
    data = data.sort_values("change", ascending=False, kind="stable")

    def describe(key: Any, row: pd.Series) -> str:
        return (
            f"{key}: {num(row[before])} → {num(row[after])} "
            f"({signed(row['change'])}, {pct_text(row['change_pct'])})."
        )

    top, bottom = data.iloc[0], data.iloc[-1]
    facts = []
    facts.append(
        f"Largest increase: {describe(data.index[0], top)}"
        if top["change"] > 0
        else f"No {label} increased."
    )
    facts.append(
        f"Largest decrease: {describe(data.index[-1], bottom)}"
        if bottom["change"] < 0
        else f"No {label} decreased."
    )
    total_before, total_after = data[before].sum(), data[after].sum()
    total_pct = pct_change(total_after, total_before)
    facts.append(
        f"In total: {num(total_before)} → {num(total_after)} "
        f"({signed(total_after - total_before)}, {pct_text(total_pct)})."
    )
    summary = {
        "largest_increase": data.index[0] if top["change"] > 0 else None,
        "largest_increase_change": top["change"] if top["change"] > 0 else None,
        "largest_decrease": data.index[-1] if bottom["change"] < 0 else None,
        "largest_decrease_change": bottom["change"] if bottom["change"] < 0 else None,
        "total_before": total_before,
        "total_after": total_after,
        "total_change_pct": total_pct,
    }
    return _result(name, summary, facts, data.reset_index())


# --- Registry ---


class AnalysisFunction(NamedTuple):
    func: Callable[[pd.DataFrame, Any], AnalysisResult]
    params: type[AnalysisParams]
    description: str  # one line, for the planning prompt (Step 15)


ANALYSIS_FUNCTIONS: dict[str, AnalysisFunction] = {
    "summary_stats": AnalysisFunction(
        summary_stats,
        SummaryStatsParams,
        "Count, total, average, median, min and max of one numeric column.",
    ),
    "top_n": AnalysisFunction(
        top_n,
        TopNParams,
        "The N highest (or lowest) rows by a value, and their share of the total.",
    ),
    "share_of_total": AnalysisFunction(
        share_of_total, ShareOfTotalParams, "Each label's percentage of the total value."
    ),
    "period_over_period": AnalysisFunction(
        period_over_period,
        PeriodOverPeriodParams,
        "Growth % from each period to the next (years or months), optionally per group.",
    ),
    "compare_groups": AnalysisFunction(
        compare_groups,
        CompareGroupsParams,
        "Highest vs lowest group, the gap between them and each group vs the average.",
    ),
    "trend": AnalysisFunction(
        trend, TrendParams, "Direction and slope of a value over periods, with a moving average."
    ),
    "biggest_change": AnalysisFunction(
        biggest_change,
        BiggestChangeParams,
        "Largest increase and decrease per label between a before and an after column.",
    ),
}


def _validation_message(name: str, exc: ValidationError) -> str:
    parts = []
    for error in exc.errors(include_url=False):
        message = error["msg"].removeprefix("Value error, ")
        location = ".".join(map(str, error["loc"]))
        parts.append(f"{location}: {message}" if location else message)
    return f"Invalid params for {name}: " + "; ".join(parts)


def run_analysis(name: str, params: dict[str, Any], frame: pd.DataFrame) -> AnalysisResult:
    """Validate `params` for the named function against `frame`, then run it.

    Raises `AnalysisError` with a clear message for an unknown function, bad params,
    unknown or non-numeric columns, or data the function can't handle.
    """
    entry = ANALYSIS_FUNCTIONS.get(name)
    if entry is None:
        raise AnalysisError(
            f"Unknown analysis `{name}`. Choose one of: {', '.join(ANALYSIS_FUNCTIONS)}."
        )
    try:
        validated = entry.params.model_validate(params, context={"frame": frame})
    except ValidationError as exc:
        raise AnalysisError(_validation_message(name, exc)) from exc
    return entry.func(frame, validated)
