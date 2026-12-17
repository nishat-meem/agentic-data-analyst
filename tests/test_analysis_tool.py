"""Analysis functions: hand-calculated expected values (arithmetic in the comments), edge
cases (empty, single row, zero denominators, negatives, missing values) and clear errors."""

import json
from typing import Any, get_args

import pandas as pd
import pytest

from app.llm.prompts import ANALYSIS_EXAMPLES, ANALYSIS_SYSTEM_PROMPT
from app.schemas.models import AnalysisName, AnalysisPlan
from app.tools.analysis_tool import (
    ANALYSIS_FUNCTIONS,
    NO_ROWS,
    AnalysisError,
    AnalysisParams,
    num,
    pct_change,
    run_analysis,
    year_column_pairs,
)

REGIONS = pd.DataFrame(
    {
        "region": ["West", "East", "Central", "South"],
        "sales": [400.0, 300.0, 200.0, 100.0],
        "profit": [50.0, -20.0, 30.0, 0.0],
    }
)
# Deliberately unsorted: functions must order periods themselves.
YEARS = pd.DataFrame({"year": ["2016", "2014", "2017", "2015"], "revenue": [120.0, 100, 150, 80]})
CHANGES = pd.DataFrame(
    {
        "sub_category": ["Chairs", "Tables", "Paper"],
        "profit_2016": [100.0, 200.0, 0.0],
        "profit_2017": [150.0, 120.0, 10.0],
    }
)

# Valid params for each function, on a frame with the needed columns.
VALID: dict[str, tuple[dict[str, Any], pd.DataFrame]] = {
    "summary_stats": ({"column": "sales"}, REGIONS),
    "top_n": ({"label_column": "region", "value_column": "sales"}, REGIONS),
    "share_of_total": ({"label_column": "region", "value_column": "sales"}, REGIONS),
    "period_over_period": ({"period_column": "year", "value_column": "revenue"}, YEARS),
    "compare_groups": ({"group_column": "region", "value_column": "profit"}, REGIONS),
    "trend": ({"period_column": "year", "value_column": "revenue"}, YEARS),
    "biggest_change": (
        {
            "label_column": "sub_category",
            "before_column": "profit_2016",
            "after_column": "profit_2017",
        },
        CHANGES,
    ),
}


def run(name: str, frame: pd.DataFrame | None = None, **overrides: Any) -> Any:
    params, default_frame = VALID[name]
    return run_analysis(name, {**params, **overrides}, default_frame if frame is None else frame)


# --- Registry ---


def test_registry_covers_every_function_with_a_params_model() -> None:
    assert set(ANALYSIS_FUNCTIONS) == set(VALID)
    for name, entry in ANALYSIS_FUNCTIONS.items():
        assert issubclass(entry.params, AnalysisParams)
        assert entry.description
        assert run(name).name == name


def test_plan_names_match_the_registry_and_the_prompt() -> None:
    assert get_args(AnalysisName) == tuple(ANALYSIS_FUNCTIONS)
    for name in ANALYSIS_FUNCTIONS:
        assert f"- {name}: " in ANALYSIS_SYSTEM_PROMPT
    assert "value_column (number)" in ANALYSIS_SYSTEM_PROMPT
    assert "n = 5" in ANALYSIS_SYSTEM_PROMPT  # defaults are shown


@pytest.mark.parametrize(
    ("question", "columns", "function", "params", "chart_hint", "reason"), ANALYSIS_EXAMPLES
)
def test_planning_examples_run(
    question: str,
    columns: dict[str, str],
    function: str,
    params: dict[str, Any],
    chart_hint: str,
    reason: str,
) -> None:
    AnalysisPlan(function=function, params=params, chart_hint=chart_hint, reason=reason)
    frame = pd.DataFrame(
        {name: [1.0, 2.0] if kind == "number" else ["a", "b"] for name, kind in columns.items()}
    )
    assert reason and question in ANALYSIS_SYSTEM_PROMPT
    if function != "none":
        assert run_analysis(function, params, frame).text_facts


@pytest.mark.parametrize("name", VALID)
def test_results_are_json_safe(name: str) -> None:
    result = run(name)

    text = json.dumps(result.model_dump(), allow_nan=False)  # no NaN, no numpy types
    assert json.loads(text)["text_facts"] == result.text_facts
    assert 1 <= len(result.text_facts) <= 8


@pytest.mark.parametrize("name", VALID)
def test_empty_frame_gives_a_no_rows_result(name: str) -> None:
    params, frame = VALID[name]

    result = run_analysis(name, params, frame.iloc[0:0])

    assert result.text_facts == [NO_ROWS]
    assert result.summary == {"rows": 0}
    assert result.table is None


# --- Helpers ---


def test_number_formatting_and_percent_change() -> None:
    assert num(1234.5) == "1,234.50"
    assert num(384.0) == "384"
    assert num(1.5) == "1.50"
    assert num(-0.5) == "-0.5"  # below 1: 3 significant digits
    assert num(0.156) == "0.156"
    assert num(0.004512) == "0.00451"
    assert pct_change(150, 100) == 50.0
    assert pct_change(-50, -100) == 50.0  # a loss shrinking is an improvement
    assert pct_change(10, 0) is None


# --- summary_stats ---


def test_summary_stats() -> None:
    result = run("summary_stats")

    # std = sqrt((150² + 50² + 50² + 150²) / 3) = sqrt(50000 / 3) = 129.0994
    assert result.summary == {
        "column": "sales",
        "count": 4,
        "sum": 1000.0,
        "mean": 250.0,
        "median": 250.0,
        "min": 100.0,
        "max": 400.0,
        "std": 129.0994,
    }
    assert result.text_facts == [
        "sales: total 1,000, average 250, median 250, from 100 to 400 over 4 rows."
    ]


def test_summary_stats_single_row_and_missing_values() -> None:
    single = run("summary_stats", REGIONS.head(1))
    assert single.summary["std"] is None
    assert single.summary["count"] == 1

    gaps = run("summary_stats", pd.DataFrame({"sales": [10.0, None, 30.0]}))
    assert gaps.summary["count"] == 2 and gaps.summary["mean"] == 20.0
    assert gaps.text_facts[1] == "1 row has no sales value and was skipped."


# --- top_n ---


def test_top_n_with_share_of_total() -> None:
    result = run("top_n", n=2)

    assert [row["region"] for row in result.table] == ["West", "East"]
    # (400 + 300) / 1000 = 70%
    assert result.summary == {"n": 2, "total": 1000.0, "share_pct": 70.0}
    assert result.text_facts == [
        "The top 2 make up 70.0% of the total sales (700 of 1,000).",
        "Top 1: West with 400.",
        "Top 2: East with 300.",
    ]


def test_bottom_n_and_n_larger_than_the_rows() -> None:
    bottom = run("top_n", n=1, ascending=True)
    assert bottom.text_facts[1] == "Bottom 1: South with 100."

    assert run("top_n", n=50).summary["n"] == 4


def test_top_n_skips_the_share_when_values_are_negative() -> None:
    result = run("top_n", value_column="profit", n=2)

    assert result.summary["share_pct"] is None
    assert result.text_facts == ["Top 1: West with 50.", "Top 2: Central with 30."]


# --- share_of_total ---


def test_share_of_total() -> None:
    result = run("share_of_total")

    assert [row["share_pct"] for row in result.table] == [40.0, 30.0, 20.0, 10.0]
    assert result.summary == {
        "total": 1000.0,
        "groups": 4,
        "largest": "West",
        "largest_share_pct": 40.0,
    }
    assert result.text_facts[0] == "West has 40.0% of the total sales (400 of 1,000)."


def test_share_of_total_combines_repeated_labels_and_groups_the_rest() -> None:
    frame = pd.DataFrame({"state": [f"S{i}" for i in range(10)] + ["S0"], "sales": [10.0] * 11})

    result = run("share_of_total", frame, label_column="state")

    assert result.summary["largest"] == "S0"  # 10 + 10 = 20 of 110
    assert result.text_facts[0] == "S0 has 18.2% of the total sales (20 of 110)."
    # 7 lines listed, then the other 3 states: 3 × 10 / 110 = 27.3%
    assert result.text_facts[-1] == "The other 3 together have 27.3%."


def test_share_of_total_rejects_negative_or_zero_totals() -> None:
    with pytest.raises(AnalysisError, match="negative values"):
        run("share_of_total", value_column="profit")
    zeros = pd.DataFrame({"region": ["A", "B"], "sales": [0.0, 0.0]})
    with pytest.raises(AnalysisError, match="total of `sales` is 0"):
        run("share_of_total", zeros)


# --- period_over_period ---


def test_period_over_period() -> None:
    result = run("period_over_period")

    # 2014 100 → 2015 80 (-20%) → 2016 120 (+50%) → 2017 150 (+25%); 100 → 150 = +50%
    assert [(row["year"], row["change"], row["change_pct"]) for row in result.table] == [
        ("2014", None, None),
        ("2015", -20.0, -20.0),
        ("2016", 40.0, 50.0),
        ("2017", 30.0, 25.0),
    ]
    assert result.summary["total_change_pct"] == 50.0
    assert result.summary["latest_change_pct"] == 25.0
    assert result.text_facts == [
        "revenue went from 100 in 2014 to 150 in 2017 (+50.0%).",
        "Largest rise: +50.0% in 2016; largest fall: -20.0% in 2015.",
    ]


def test_period_over_period_zero_base_and_single_period() -> None:
    from_zero = run(
        "period_over_period", pd.DataFrame({"year": ["2016", "2017"], "revenue": [0, 5]})
    )
    assert from_zero.summary["total_change_pct"] is None
    assert from_zero.text_facts == ["revenue went from 0 in 2016 to 5 in 2017 (n/a)."]

    single = run("period_over_period", YEARS.head(1))
    assert single.text_facts == ["Only one period (2016), so there is no change to compare."]


def test_period_over_period_per_group() -> None:
    frame = pd.DataFrame(
        {
            "year": ["2016", "2017", "2016", "2017"],
            "region": ["West", "West", "East", "East"],
            "revenue": [100.0, 130.0, 200.0, 150.0],
        }
    )

    result = run("period_over_period", frame, group_column="region")

    # Overall 300 → 280 = -6.7%; East 200 → 150 = -25%; West 100 → 130 = +30%
    assert result.text_facts == [
        "Overall: revenue went from 300 in 2016 to 280 in 2017 (-6.7%).",
        "East: revenue went from 200 in 2016 to 150 in 2017 (-25.0%).",
        "West: revenue went from 100 in 2016 to 130 in 2017 (+30.0%).",
    ]
    assert result.summary["groups"]["West"]["total_change_pct"] == 30.0
    assert len(result.table) == 4


def test_period_over_period_many_groups_names_the_biggest_movers() -> None:
    months = [f"{m:02d}" for m in range(1, 13)]
    later = [100.0 + m for m in range(1, 13)]
    later[0], later[1], later[2] = 150.0, 50.0, 103.0  # 01 +48.5%, 02 -51.0%, 03 unchanged
    later[3] = 52.0  # 04: 104 → 52 = -50%
    frame = pd.DataFrame(
        {
            "year": ["2016"] * 12 + ["2017"] * 12,
            "month": months * 2,
            "revenue": [100.0 + m for m in range(1, 13)] + later,
        }
    )

    result = run("period_over_period", frame, group_column="month")

    assert result.text_facts[1:] == [
        "Of 12 month values, 1 rose, 9 stayed the same and 2 fell.",
        "Largest rises: 01 (+48.5%).",
        "Largest falls: 02 (-51.0%), 04 (-50.0%).",
    ]


# --- compare_groups ---


def test_compare_groups() -> None:
    result = run("compare_groups")

    # Profit: West 50, Central 30, South 0, East -20. Average 15. Gap 50 - (-20) = 70.
    # West vs average: (50 - 15) / 15 = +233.3%; West vs East: (50 + 20) / |-20| = 350%
    assert result.summary == {
        "groups": 4,
        "highest": "West",
        "highest_value": 50.0,
        "lowest": "East",
        "lowest_value": -20.0,
        "average": 15.0,
        "gap": 70.0,
        "gap_pct": 350.0,
    }
    assert result.text_facts == [
        "West is highest with profit 50 (+233.3% vs the group average of 15).",
        "East is lowest with -20 (-233.3% vs average).",
        "The gap between West and East is 70; West is 350.0% higher.",
    ]


def test_compare_groups_mean_and_single_group() -> None:
    frame = pd.DataFrame({"segment": ["A", "A", "B"], "discount": [0.1, 0.3, 0.1]})

    result = run("compare_groups", frame, group_column="segment", value_column="discount",
                 aggregate="mean")  # fmt: skip

    assert result.summary["highest"] == "A" and result.summary["highest_value"] == 0.2
    assert result.text_facts[0].startswith("A is highest with average discount 0.2 ")

    single = run("compare_groups", REGIONS.head(1))
    assert single.text_facts == ["Only one group: West with profit 50."]


def test_compare_groups_zero_lowest_has_no_percentage_gap() -> None:
    frame = pd.DataFrame({"region": ["A", "B"], "profit": [10.0, 0.0]})

    assert run("compare_groups", frame).text_facts[-1] == "The gap between A and B is 10."


# --- trend ---


def test_trend_up() -> None:
    result = run("trend")

    # Sorted: 100, 80, 120, 150 at x = 0..3. Means: x 1.5, y 112.5.
    # Σ(dx·dy) = (-1.5)(-12.5) + (-0.5)(-32.5) + (0.5)(7.5) + (1.5)(37.5) = 95; Σdx² = 5
    # slope = 19 per period = 19 / 112.5 = +16.9% of the mean; MA(3) = (80+120+150)/3
    assert result.summary["direction"] == "up"
    assert result.summary["slope"] == 19.0
    assert result.summary["slope_pct_of_mean"] == pytest.approx(16.8889, abs=1e-4)
    assert result.summary["latest_moving_average"] == pytest.approx(116.6667, abs=1e-4)
    assert (result.summary["peak_period"], result.summary["low_period"]) == ("2017", "2015")
    assert result.text_facts == [
        "revenue trends up from 2014 to 2017: +19 per period on average "
        "(+16.9% of the mean 112.50), over 4 periods.",
        "Highest: 150 in 2017; lowest: 80 in 2015.",
        "The latest 3-period moving average is 116.67.",
    ]
    assert [row["moving_average"] for row in result.table][:2] == [None, None]


@pytest.mark.parametrize(
    ("values", "direction"),
    [
        ([4.0, 3.0, 2.0, 1.0], "down"),
        ([100.0, 100.5, 99.8, 100.2], "flat"),  # slope 0.03 = 0.03% of the mean
    ],
)
def test_trend_direction(values: list[float], direction: str) -> None:
    frame = pd.DataFrame({"year": ["2014", "2015", "2016", "2017"], "revenue": values})

    assert run("trend", frame).summary["direction"] == direction


def test_trend_edge_cases() -> None:
    single = run("trend", YEARS.head(1))
    assert single.summary == {"periods": 1, "direction": None}

    zero_mean = run("trend", pd.DataFrame({"year": ["2016", "2017"], "revenue": [-1.0, 1.0]}))
    assert zero_mean.summary["direction"] == "up"
    assert zero_mean.summary["slope_pct_of_mean"] is None
    assert "(n/a of the mean 0)" in zero_mean.text_facts[0]

    short = run("trend", pd.DataFrame({"year": ["2016", "2017"], "revenue": [1.0, 2.0]}))
    assert len(short.text_facts) == 2  # no moving average: window 3 > 2 periods


# --- biggest_change ---


def test_biggest_change() -> None:
    result = run("biggest_change")

    # Chairs 100 → 150 (+50, +50%); Paper 0 → 10 (+10, n/a); Tables 200 → 120 (-80, -40%)
    # Total 300 → 280 (-20, -6.7%)
    assert [row["sub_category"] for row in result.table] == ["Chairs", "Paper", "Tables"]
    assert result.table[1]["change_pct"] is None
    assert result.text_facts == [
        "Largest increase: Chairs: 100 → 150 (+50, +50.0%).",
        "Largest decrease: Tables: 200 → 120 (-80, -40.0%).",
        "In total: 300 → 280 (-20, -6.7%).",
    ]
    assert result.summary["largest_decrease_change"] == -80.0
    assert result.summary["total_change_pct"] == pytest.approx(-6.6667, abs=1e-4)


def test_biggest_change_when_nothing_decreased() -> None:
    result = run("biggest_change", CHANGES.iloc[[0, 2]])

    assert result.text_facts[1] == "No sub_category decreased."
    assert result.summary["largest_decrease"] is None


# --- Errors ---


def test_unknown_function_lists_the_choices() -> None:
    with pytest.raises(AnalysisError, match="Unknown analysis `forecast`. Choose one of: "):
        run_analysis("forecast", {}, REGIONS)


@pytest.mark.parametrize(
    ("params", "message"),
    [
        (
            {"label_column": "region", "value_column": "revenu"},
            "Unknown column `revenu` for value_column. Columns in the result: region, sales, "
            "profit.",
        ),
        (
            {"label_column": "sales", "value_column": "region"},
            "Column `region` (value_column) must hold numbers, not text.",
        ),
        (
            {"label_column": "region", "value_column": "region"},
            "Each column param needs a different column, got region, region.",
        ),
        ({"label_column": "region", "value_column": "sales", "n": 0}, "n: Input should be greater"),
        ({"label_column": "region"}, "value_column: Field required"),
    ],
)
def test_invalid_params_give_clear_errors(params: dict[str, Any], message: str) -> None:
    with pytest.raises(AnalysisError) as info:
        run_analysis("top_n", params, REGIONS)

    assert str(info.value).startswith("Invalid params for top_n: ")
    assert message in str(info.value)


def test_moving_average_window_is_bounded() -> None:
    with pytest.raises(AnalysisError, match="window"):
        run("trend", window=50)


def test_functions_do_not_modify_the_input() -> None:
    before = {name: frame.copy() for name, (_, frame) in VALID.items()}

    for name in VALID:
        run(name)

    for name, (_, frame) in VALID.items():
        pd.testing.assert_frame_equal(frame, before[name])


def test_unknown_params_are_ignored() -> None:
    # Seen live: llama3.2 adds keys like "reason" or "n" to functions that don't take them.
    params = {"label_column": "region", "value_column": "sales", "reason": "x", "limit": 3}

    assert run_analysis("share_of_total", params, REGIONS).summary["largest"] == "West"


def test_year_column_pairs() -> None:
    assert year_column_pairs(["sales_2016", "sales_2017", "month"]) == [
        ("sales_2016", "sales_2017")
    ]
    assert year_column_pairs(["profit_2015", "profit_2014", "profit_2017"]) == [
        ("profit_2014", "profit_2017")  # earliest vs latest
    ]
    assert year_column_pairs(["revenue2016", "revenue2017"]) == [("revenue2016", "revenue2017")]
    assert year_column_pairs(["year", "sales", "sales_2016"]) == []
