"""Answer grounding: every number in an answer must come from the rows, the question, the
SQL or the row counts, or be a difference / % change of two shown values, within the
rounding its written precision allows."""

import pytest

from app.tools.answer_check import numbers_in, unsupported_numbers

ROWS = [["West", 725457.82, 0.1489], ["East", 678781.24, -0.02], ["2016-01-15", 1820.0, 3]]


def test_numbers_in_reads_commas_decimals_and_scales() -> None:
    assert numbers_in("$1,820.00 and 2.3 million, 12.5K, 2016") == [
        (1820.0, 0.005),
        (2_300_000.0, 50_000.0),
        (12_500.0, 50.0),
        (2016.0, 0.5),
    ]
    assert numbers_in("5 months, 3 bins") == [(5.0, 0.5), (3.0, 0.5)]  # not 5M, not 3B


@pytest.mark.parametrize(
    "answer",
    [
        "The West had $725,457.82 in sales.",
        "The West led with about $725,458.",  # rounded to whole dollars
        "The West led with $0.73 million.",  # rounded with a scale word
        "West's margin was 14.9%.",  # a ratio written as a percentage
        "The East lost 2.0%.",  # negative values match by size
        "Orders started on 2016-01-15.",  # numbers inside text cells
        "Revenue in 2017 was $1,820.00.",  # 2017 comes from the SQL filter
        "The top 3 regions",  # small integers are always fine
        "All 12 rows are shown.",  # the row count
    ],
)
def test_grounded_answers_pass(answer: str) -> None:
    sql = "SELECT ... WHERE strftime('%Y', o.order_date) = '2017'"
    assert unsupported_numbers(answer, ROWS, ("Sales by region?", sql), counts=(12,)) == []


REGIONS = [["Central", 147429.38, 147098.13], ["East", 180685.82, 213082.9]]


@pytest.mark.parametrize(
    "answer",
    [
        "East grew by $32,397.08 from 2016 to 2017.",  # difference within a row
        "Central fell by $331.25.",
        "East grew 17.9%.",  # % change within a row
        "East had $33,256.44 more than Central in 2016.",  # difference within a column
    ],
)
def test_differences_and_changes_between_two_values_pass(answer: str) -> None:
    assert unsupported_numbers(answer, REGIONS, ("Compare revenue 2016 vs 2017",)) == []


def test_wrong_arithmetic_is_caught() -> None:
    # Seen live: the model rewrote a correct +32,397.08 as +6,397.08.
    assert unsupported_numbers("East grew by $6,397.08.", REGIONS) == ["6,397.08"]


def test_invented_total_is_caught() -> None:
    answer = "Total sales were $1,406,239.06; the West had $725,457.82."

    assert unsupported_numbers(answer, ROWS, ("Show sales",)) == ["1,406,239.06"]


def test_precision_matters() -> None:
    # 725,457.82 written as 725,500 is off by more than the last digit allows.
    assert unsupported_numbers("About $725,500.", ROWS) == ["725,500"]
    assert unsupported_numbers("About $725.5K.", ROWS) == []  # 725.5K ± 50
