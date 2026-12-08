from collections.abc import Callable
from pathlib import Path

import pandas as pd

from crypto_regime_copilot.paths import KB_DIR

QUESTIONS_PATH = KB_DIR / "eval" / "retrieval_questions.csv"

# A retriever takes a question and k and returns chunk ids, best first. Any
# search method fits, so every method is measured the same way.
Retriever = Callable[[str, int], list[str]]


def evaluate(
    retriever: Retriever,
    questions_path: Path = QUESTIONS_PATH,
    k: int = 5,
) -> tuple[dict[str, float], pd.DataFrame]:
    """
    Measure how well a retriever finds the expected chunk of each question.

    Hit rate@k is the share of questions whose expected chunk is among the
    first k results. MRR is the mean of 1 / rank of the expected chunk,
    counting 0 when it is not in the first k, so it also rewards finding
    it near the top. Questions without an expected chunk (out of the
    knowledge base) are listed but left out of both metrics.

    Args:
        retriever: Function from (question, k) to a list of chunk ids.
        questions_path: CSV with the columns question and expected_chunk_id.
        k: Number of results considered.

    Returns:
        The metrics hit_rate and mrr, and one row per question with the
        rank of the expected chunk (empty if missing) and the top result.
    """
    questions = pd.read_csv(questions_path, dtype=str, keep_default_na=False)
    rows = []

    for question, expected in questions.itertuples(index=False):
        results = retriever(question, k)
        rank = results.index(expected) + 1 if expected in results else None

        rows.append(
            {
                "question": question,
                "expected": expected or None,
                "rank": rank,
                "top_result": results[0] if results else None,
            }
        )

    # Nullable integers: a missing rank stays empty instead of turning ranks into floats
    details = pd.DataFrame(rows).astype({"rank": "Int64"})
    scored = details[details["expected"].notna()]
    reciprocal_ranks = [1 / rank if pd.notna(rank) else 0.0 for rank in scored["rank"]]

    metrics = {
        "hit_rate": float(scored["rank"].notna().mean()),
        "mrr": float(sum(reciprocal_ranks) / len(scored)),
    }

    return metrics, details
