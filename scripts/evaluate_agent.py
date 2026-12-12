import argparse
import json
from datetime import datetime, timezone

import pandas as pd

from crypto_regime_copilot.agent.context import build_agent_context
from crypto_regime_copilot.agent.evaluation import evaluate_agent, load_questions
from crypto_regime_copilot.paths import DATA_DIR
from crypto_regime_copilot.rag.base import get_llm_client, get_llm_model


def main() -> None:
    parser = argparse.ArgumentParser(description="Ask the evaluation questions to the agent (uses the OpenAI API).")
    parser.add_argument("--only", nargs="+", metavar="ID", help="Run only these question ids")
    args = parser.parse_args()

    questions = [question for question in load_questions() if not args.only or question["id"] in args.only]
    results = evaluate_agent(questions, build_agent_context(), get_llm_client(), get_llm_model())

    output_path = DATA_DIR / "agent_eval" / f"{datetime.now(timezone.utc):%Y%m%dT%H%M%SZ}.json"
    output_path.parent.mkdir(parents=True, exist_ok=True)
    output_path.write_text(json.dumps(results, ensure_ascii=False, indent=2), encoding="utf-8")

    table = pd.DataFrame(
        [{"id": r["id"], "question": r["question"][:45], **{k: "pass" if v else "FAIL" for k, v in r["checks"].items()}} for r in results]
    )
    passed = sum(all(result["checks"].values()) for result in results)
    print(table.to_string(index=False))
    print(f"\n{passed} of {len(results)} questions passed every check")
    print(f"Total cost: US$ {sum(result['cost_usd'] or 0 for result in results):.4f}")
    print(f"Answers and call logs: {output_path}")


if __name__ == "__main__":
    main()
