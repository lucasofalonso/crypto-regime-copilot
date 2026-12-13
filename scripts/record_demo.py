import argparse
import json
from collections.abc import Callable
from datetime import date
from functools import partial
from typing import Any

from crypto_regime_copilot.agent.evaluation import check_citations, check_percentages
from crypto_regime_copilot.app.backends import ASSETS, LANGUAGES, LiveBackend, name_analysis
from crypto_regime_copilot.paths import RECORDED_ANSWERS_PATH

PAST_DATE = date(2025, 3, 1)
MAX_ATTEMPTS = 3


def record(kind: str, question: str, run: Callable[[], dict[str, Any]]) -> dict[str, Any]:
    """
    Ask the agent and keep what the demo mode shows.

    An answer that did not end normally, or with an invented citation or
    number, is asked again: the visitor of the demo cannot ask again, as a user
    of the live mode can.

    Raises:
        RuntimeError: If no attempt was good.
    """
    for _ in range(MAX_ATTEMPTS):
        result = run()
        answer, call_log = result["answer"], result["call_log"]
        is_grounded = check_citations(answer, call_log) and check_percentages(answer, call_log)
        if result["stop_reason"] == "end_turn" and is_grounded:
            # The history repeats the call_log and holds objects of the OpenAI client
            result.pop("history")
            return {"kind": kind, "question": question, **result}

    raise RuntimeError(f"{question}: no good answer, the last one ended with {result['stop_reason']}")


def main() -> None:
    argparse.ArgumentParser(
        description="Record the answers of the demo mode with the real agent (uses the OpenAI API)."
    ).parse_args()

    backend = LiveBackend()
    entries = []
    for as_of in [backend.last_date, PAST_DATE.isoformat()]:
        for question in backend.examples:
            entries.append(record("question", question, partial(backend.ask, question, as_of, None, ASSETS[0])))
        for asset in ASSETS:
            for language in LANGUAGES:
                run = partial(backend.analyze, asset, language, as_of)
                entries.append(record("analysis", name_analysis(asset, language), run))

    RECORDED_ANSWERS_PATH.parent.mkdir(exist_ok=True)
    RECORDED_ANSWERS_PATH.write_text(json.dumps(entries, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(f"Recorded {len(entries)} answers in {RECORDED_ANSWERS_PATH}")
    print(f"Total cost: US$ {sum(entry['cost_usd'] or 0 for entry in entries):.4f}")


if __name__ == "__main__":
    main()
