"""Checks that every number in an LLM answer comes from the data the LLM was shown.

Small models "summarise" partial results by inventing totals. This catches that
deterministically: each number in the answer must match a value from the shown rows, the
question, the SQL (its filters, e.g. a year) or the row counts, or be the difference or
% change between two shown values. The match allows the rounding of the number's written
precision ("$2.3 million" matches 2,297,200.86; "12.3%" matches 0.1234 or 12.34).
"""

import re
from collections.abc import Iterable, Iterator
from itertools import combinations
from typing import Any

_NUMBER = re.compile(
    r"(?<![\w.])(\d{1,3}(?:,\d{3})+|\d+)(\.\d+)?\s*(million|thousand|billion|[kmb](?![a-z]))?",
    re.IGNORECASE,
)
_SCALES = {"k": 1e3, "thousand": 1e3, "m": 1e6, "million": 1e6, "b": 1e9, "billion": 1e9}
SMALL_INTEGER_MAX = 12  # "top 3", "12 months": too common to flag, too small to mislead


def numbers_in(text: str) -> list[tuple[float, float]]:
    """(value, tolerance) for each number in the text; tolerance = half its last digit."""
    found = []
    for whole, fraction, scale in _NUMBER.findall(text):
        decimals = len(fraction) - 1 if fraction else 0
        factor = _SCALES.get(scale.lower(), 1.0) if scale else 1.0
        value = float(whole.replace(",", "") + (fraction or "")) * factor
        found.append((value, 0.5 * 10**-decimals * factor))
    return found


def _is_number(cell: Any) -> bool:
    return isinstance(cell, int | float) and not isinstance(cell, bool)


def _derived(values: list[float]) -> Iterator[float]:
    """Differences and % changes between two values: what a comparison may state.
    Never sums over many rows: that is exactly what small models get wrong."""
    for a, b in combinations(values, 2):
        difference = abs(a - b)
        yield difference
        yield from (difference / abs(base) * 100 for base in (a, b) if base)


def _known_values(
    rows: list[list[Any]], extra: Iterable[float], texts: Iterable[str]
) -> Iterator[float]:
    for row in rows:
        numbers = [float(cell) for cell in row if _is_number(cell)]
        for value in numbers:
            yield abs(value)
            yield abs(value) * 100  # a ratio written as a percentage
        yield from _derived(numbers)  # e.g. revenue_2017 - revenue_2016
        for cell in row:
            if not _is_number(cell) and cell is not None:
                yield from (value for value, _ in numbers_in(str(cell)))
    width = max((len(row) for row in rows), default=0)
    for i in range(width):  # e.g. West minus East in the same column
        yield from _derived([float(r[i]) for r in rows if i < len(r) and _is_number(r[i])])
    yield from extra
    for text in texts:
        yield from (value for value, _ in numbers_in(text))


def unsupported_numbers(
    answer: str,
    rows: list[list[Any]],
    sources: Iterable[str] = (),
    counts: Iterable[int] = (),
) -> list[str]:
    """Numbers in `answer` that match nothing in the rows, the source texts or the counts.

    `sources` are texts whose numbers are fair to repeat: the question and the SQL.
    """
    known = list(_known_values(rows, (float(c) for c in counts), sources))
    missing = []
    for match, (value, tolerance) in zip(_NUMBER.finditer(answer), numbers_in(answer), strict=True):
        if value <= SMALL_INTEGER_MAX and value.is_integer():
            continue
        if not any(abs(value - k) <= tolerance + 1e-9 for k in known):
            missing.append(match.group(0).strip())
    return missing
