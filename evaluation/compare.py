"""Is the agent's result the expected one? Value-based, so different SQL can be right.

- Columns are matched by their values, not their names; extra columns (an id next to a
  name, a rank number) are fine. Every expected column must be found.
- Rows are compared as a multiset, or as a sequence when `order_matters`.
- Numbers match within 0.01 (absolute), or within the rounding of a float the agent rounded
  to fewer decimals (11.5 matches 11.55). A ratio matches a percentage (x100 or /100).
- Labels match case-insensitively; "2016" matches 2016; "2016-03" matches "03" or 3.
- One expected row ("which city has the highest...") is matched by the first actual row,
  so a top-5 list whose first row is right still answers a top-1 question.
- Last resort: the same multiset of numbers in a different shape (long vs wide format)
  counts as correct, and says so.
"""

import itertools
import re
from collections.abc import Sequence
from typing import Any, NamedTuple

from app.schemas.models import ExpectedResult

TOLERANCE = 0.01
SCALES = (1.0, 100.0, 0.01)  # same unit, ratio vs percentage
_NUMERIC_TEXT = re.compile(r"^-?\d+(\.\d+)?$")
_YEAR_MONTH = re.compile(r"^\d{4}-(\d{2})$")


class Comparison(NamedTuple):
    correct: bool
    reason: str  # why it is (or isn't) a match, for the report


def _number(value: Any) -> float | None:
    if isinstance(value, bool):
        return None
    if isinstance(value, int | float):
        return float(value)
    if isinstance(value, str) and _NUMERIC_TEXT.match(value.strip()):
        return float(value)
    return None


def _label(value: Any) -> str:
    return str(value).strip().lower()


def _tolerance(actual: Any, scale: float) -> float:
    """0.01, or half the last decimal place of a float the agent rounded to fewer decimals
    (14.0 matches 14.03, 0.14 as a ratio matches 14.03 %). Integers stay strict."""
    text = repr(actual) if isinstance(actual, float) else ""
    if "." not in text or "e" in text:
        return TOLERANCE
    decimals = len(text.split(".")[1])
    return max(TOLERANCE, 0.5 * 10**-decimals * scale + 1e-9)


def _cell_equal(expected: Any, actual: Any, scale: float) -> bool:
    e, a = _number(expected), _number(actual)
    if e is not None and a is not None:
        return abs(e - a * scale) <= _tolerance(actual, scale)
    if expected is None or actual is None:
        return expected is None and actual is None
    return _label(expected) == _label(actual) or _same_month(expected, actual)


def _same_month(expected: Any, actual: Any) -> bool:
    """A "YYYY-MM" month on one side, the month alone ("03" or 3) on the other."""
    for full, part in ((expected, actual), (actual, expected)):
        month = _YEAR_MONTH.match(_label(full))
        number = _number(part)
        if month and number is not None and not _YEAR_MONTH.match(_label(part)):
            return int(month.group(1)) == number
    return False


def _column(rows: Sequence[Sequence[Any]], index: int) -> list[Any]:
    return [row[index] for row in rows]


def _is_numeric_column(values: list[Any]) -> bool:
    present = [v for v in values if v is not None]
    return bool(present) and all(_number(v) is not None for v in present)


def _rows_match(
    expected: list[tuple[Any, ...]],
    actual: list[tuple[Any, ...]],
    scales: tuple[float, ...],
    ordered: bool,
) -> bool:
    if len(expected) != len(actual):
        return False

    def equal(e_row: tuple[Any, ...], a_row: tuple[Any, ...]) -> bool:
        return all(_cell_equal(e, a, s) for e, a, s in zip(e_row, a_row, scales, strict=True))

    if ordered:
        return all(equal(e, a) for e, a in zip(expected, actual, strict=True))
    unmatched = list(actual)
    for e_row in expected:  # greedy multiset match; rows are small
        hit = next((i for i, a_row in enumerate(unmatched) if equal(e_row, a_row)), None)
        if hit is None:
            return False
        unmatched.pop(hit)
    return True


def _match_columns(
    expected: ExpectedResult, rows: list[list[Any]], ordered: bool
) -> tuple[int, ...] | None:
    """Actual column indexes, one per expected column, under which the rows match."""
    width = len(rows[0]) if rows else 0
    if width < len(expected.columns):
        return None
    expected_rows = [tuple(row) for row in expected.rows]
    numeric = [_is_numeric_column(_column(expected.rows, j)) for j in range(len(expected.columns))]
    for mapping in itertools.permutations(range(width), len(expected.columns)):
        projected = [tuple(row[k] for k in mapping) for row in rows]
        scale_options = [SCALES if is_num else (1.0,) for is_num in numeric]
        for scales in itertools.product(*scale_options):
            if _rows_match(expected_rows, projected, scales, ordered):
                return mapping
    return None


def _is_year_column(values: list[Any]) -> bool:
    numbers = [_number(v) for v in values]
    return all(n is not None and n.is_integer() and 1900 <= n <= 2100 for n in numbers)


def _measures(rows: Sequence[Sequence[Any]]) -> list[float]:
    """Every number in the rows except year labels (a long format has a year column)."""
    if not rows:
        return []
    keep = [k for k in range(len(rows[0])) if not _is_year_column(_column(rows, k))]
    return sorted(n for row in rows for k in keep if (n := _number(row[k])) is not None)


def _labels(rows: Sequence[Sequence[Any]]) -> set[str]:
    return {_label(v) for row in rows for v in row if v is not None and _number(v) is None}


def _same_numbers(expected: ExpectedResult, rows: list[list[Any]]) -> bool:
    """Long vs wide format: exactly the same measure values, laid out differently, and every
    expected label (category, month...) somewhere in the rows."""
    if not _labels(expected.rows) <= _labels(rows):
        return False
    wanted, have = _measures(expected.rows), _measures(rows)
    return (
        bool(wanted)
        and len(wanted) == len(have)
        and all(abs(w - h) <= TOLERANCE for w, h in zip(wanted, have, strict=True))
    )


def compare_result(
    expected: ExpectedResult, columns: list[str], rows: list[list[Any]], order_matters: bool
) -> Comparison:
    if not rows:
        return Comparison(False, "no rows returned")
    if _match_columns(expected, rows, order_matters) is not None:
        return Comparison(True, "same values")
    first_row_answers = expected.row_count == 1 and len(rows) > 1
    if first_row_answers and _match_columns(expected, rows[:1], ordered=True) is not None:
        return Comparison(True, f"first of {len(rows)} rows is the answer")
    if order_matters and _match_columns(expected, rows, ordered=False) is not None:
        return Comparison(False, "right rows, wrong order")
    if _same_numbers(expected, rows):
        return Comparison(True, "same numbers, different shape")
    if len(rows) != expected.row_count:
        return Comparison(False, f"{len(rows)} rows, expected {expected.row_count}")
    return Comparison(False, "different values")
