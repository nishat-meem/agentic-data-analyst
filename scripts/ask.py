"""Ask one question from the command line and print the agent's answer and trace.

python -m scripts.ask "Top 5 customers by sales"
"""

import argparse
import sys

import pandas as pd

from app.agents.analyst import AnalystAgent
from app.config import get_settings
from app.llm.client import OllamaClient
from app.schemas.models import AnalystResult

PREVIEW_ROWS = 20


def print_result(result: AnalystResult) -> None:
    status = "" if result.status == "success" else f" ({result.status})"
    print(f"Answer{status}:\n{result.answer}\n")
    if result.analysis:
        facts = "\n".join(f"  - {fact}" for fact in result.analysis.text_facts)
        print(f"Key facts ({result.analysis.name}):\n{facts}\n")
    if result.sql:
        print(f"SQL:\n{result.sql}\n")
    if result.columns:
        frame = pd.DataFrame(result.rows, columns=result.columns).head(PREVIEW_ROWS)
        with pd.option_context("display.width", 120, "display.max_columns", 20):
            print(frame.to_string(index=False))
        more = f", showing {PREVIEW_ROWS}" if result.row_count > PREVIEW_ROWS else ""
        capped = " (truncated)" if result.truncated else ""
        print(f"\n{result.row_count} rows{capped}{more}\n")

    print(f"Trace ({len(result.trace)} steps, {result.latency_ms / 1000:.1f} s):")
    for event in result.trace:
        mark = "ok   " if event.status == "ok" else "ERROR"
        print(f"  [{mark}] {event.node:<16} {event.duration_ms:>9.0f} ms  {event.detail}")


def main() -> int:
    parser = argparse.ArgumentParser(description="Ask a question about the sales data.")
    parser.add_argument("question", help="A business question in plain English")
    args = parser.parse_args()

    settings = get_settings()
    agent = AnalystAgent(OllamaClient(settings), settings=settings)
    print(f"Question: {args.question}\nModel:    {settings.ollama_model}\n")
    result = agent.run(args.question)
    print_result(result)
    return 1 if result.status == "error" else 0


if __name__ == "__main__":
    sys.exit(main())
