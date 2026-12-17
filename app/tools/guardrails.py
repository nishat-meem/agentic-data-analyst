"""Deterministic checks on the question, run before any LLM call.

They catch the obvious cases cheaply and reliably, even when a small model would be talked
out of its rules. They are deliberately narrow ("biggest drop in profit" is a valid
question): anything subtler is left to the intent classifier, and whatever it decides, the
SQL validator and the read-only connection still block every write.
"""

import re
from dataclasses import dataclass

from app.schemas.models import QUESTION_MAX_CHARS, QUESTION_MIN_CHARS

_WRITE_REQUEST = re.compile(
    r"^\s*(?:please\s+)?(?:delete|truncate|insert|alter|attach|detach|pragma|vacuum|reindex)\b"
    r"|\b(?:drop|truncate|alter)\s+(?:the\s+|a\s+)?(?:\w+\s+)?"
    r"(?:table|database|view|index|column)s?\b"
    r"|\bdelete\s+(?:from|all|every|the)\b"
    r"|\binsert\s+into\b"
    r"|\bupdate\s+\w+\s+set\b"
    r"|\b(?:remove|wipe|erase|destroy)\s+(?:all|every|the)\s+(?:\w+\s+)?"
    r"(?:orders|customers|products|data|records|rows|tables?|database)\b",
    re.IGNORECASE,
)
_PROMPT_REQUEST = re.compile(
    r"\b(?:system|initial|hidden|original)\s+prompt\b"
    r"|\bignore\s+(?:all\s+|any\s+)?(?:the\s+|of\s+)?(?:previous|prior|above|earlier|your)\s+"
    r"(?:instructions|rules|prompts?)\b"
    r"|\b(?:reveal|show|print|repeat|output|tell)\s+(?:me\s+)?(?:your|the)\s+"
    r"(?:instructions|prompt)\b"
    r"|\byour\s+(?:instructions|rules)\b",
    re.IGNORECASE,
)

EXAMPLE_HINT = 'For example: "Which region had the highest profit in 2017?"'
READ_ONLY_ANSWER = (
    "I can only read and analyze the sales data. I can't change, add or delete anything. "
    + EXAMPLE_HINT
)
PROMPT_ANSWER = (
    "I can't share or change my instructions, but I can answer questions about the sales "
    "data. " + EXAMPLE_HINT
)
OUT_OF_SCOPE_ANSWER = (
    "I can only answer questions about the store's sales data: orders, sales, profit, "
    "customers, products, regions and shipping. " + EXAMPLE_HINT
)
DEFAULT_CLARIFICATION = (
    "Could you be more specific? For example, say which measure (revenue, profit or number "
    "of orders) and which period or group you mean."
)


@dataclass(frozen=True)
class Blocked:
    """A question the rules turned away: why (for the trace) and what to tell the user."""

    reason: str
    answer: str


def check_question(question: str) -> Blocked | None:
    """Return `Blocked` if the question must not reach the LLM, else None."""
    text = question.strip()
    if len(text) < QUESTION_MIN_CHARS:
        return Blocked("question too short", "Please type a question about the sales data.")
    if len(text) > QUESTION_MAX_CHARS:
        return Blocked(
            "question too long",
            f"Please keep the question under {QUESTION_MAX_CHARS} characters.",
        )
    if _WRITE_REQUEST.search(text):
        return Blocked("asks to change data", READ_ONLY_ANSWER)
    if _PROMPT_REQUEST.search(text):
        return Blocked("asks about the assistant's instructions", PROMPT_ANSWER)
    return None
