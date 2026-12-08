from collections.abc import Callable
from typing import Any

import pandas as pd

from crypto_regime_copilot.db.engine import get_engine
from crypto_regime_copilot.kb.embeddings import get_embedder
from crypto_regime_copilot.kb.evaluation import Retriever, evaluate
from crypto_regime_copilot.kb.search import hybrid_search, text_search, vector_search

K = 5


def chunk_ids(search: Callable[[str, int], list[dict[str, Any]]]) -> Retriever:
    """Turn a search that returns chunks into a retriever that returns their ids."""
    return lambda question, k: [chunk["chunk_id"] for chunk in search(question, k)]


def main() -> None:
    # Evaluates the chunks in the database: run scripts/build_kb.py first
    engine = get_engine()
    model = get_embedder()

    searches = {
        "vector": lambda question, k: vector_search(engine, model, question, k),
        "text": lambda question, k: text_search(engine, question, k),
        "hybrid": lambda question, k: hybrid_search(engine, model, question, k),
    }

    metrics = {}
    ranks = {}
    for name, search in searches.items():
        metrics[name], details = evaluate(chunk_ids(search), k=K)
        ranks[name] = details["rank"]

    # Questions without an expected chunk are out of the knowledge base and
    # out of the metrics
    ranks = pd.DataFrame({"expected": details["expected"], **ranks}).dropna(subset=["expected"])

    print(f"Rank of the expected chunk (<NA> = not in the top {K}):\n")
    print(ranks.to_string())
    print(f"\nRetrieval over {len(ranks)} questions (k = {K}):\n")
    print(pd.DataFrame(metrics).round(3).to_string())


if __name__ == "__main__":
    main()
