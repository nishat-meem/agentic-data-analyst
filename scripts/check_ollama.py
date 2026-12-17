"""Check that Ollama and the configured model work: `python -m scripts.check_ollama`.

Exits with code 1 if anything fails.
"""

import sys
import time

from pydantic import BaseModel, Field

from app.config import get_settings
from app.llm.client import LLMError, OllamaClient


class ArithmeticCheck(BaseModel):
    answer: int = Field(description="The numeric result")
    explanation: str = Field(description="One short sentence")


def main() -> int:
    settings = get_settings()
    llm = OllamaClient(settings)
    print(f"Ollama URL : {settings.ollama_base_url}")
    gpu = "auto" if settings.llm_num_gpu is None else settings.llm_num_gpu
    print(f"Model      : {llm.model_name} (think={settings.llm_think}, num_gpu={gpu})")

    status = llm.status()
    print(f"Status     : {status}")
    if status == "unreachable":
        print("FAIL: Ollama is not reachable. Start it with `ollama serve`.")
        return 1
    if status == "model_missing":
        print(f"FAIL: model not installed. Run `ollama pull {llm.model_name}`.")
        return 1

    try:
        start = time.perf_counter()
        text = llm.generate_text(
            "You are a concise assistant.", "Reply with exactly the word: ready"
        )
        print(f"Text       : {text!r} ({time.perf_counter() - start:.1f}s, includes model load)")

        start = time.perf_counter()
        result = llm.generate_structured(
            "You are a precise calculator. Reply in JSON.",
            "What is 17 + 25?",
            ArithmeticCheck,
        )
        print(f"Structured : {result!r} ({time.perf_counter() - start:.1f}s)")
    except LLMError as exc:
        print(f"FAIL: {exc}")
        return 1

    if result.answer != 42:
        print("WARN: JSON parsed fine, but the answer is wrong.")
    print("OK: Ollama round trip works.")
    return 0


if __name__ == "__main__":
    sys.exit(main())
