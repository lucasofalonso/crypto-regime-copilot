from datetime import date
from typing import Any

from sqlalchemy import Engine, select

from crypto_regime_copilot.db.schema import EMBEDDING_MODEL, kb_chunks
from crypto_regime_copilot.kb.embeddings import Embedder, get_embedder
from crypto_regime_copilot.kb.search import vector_search
from crypto_regime_copilot.market.queries import get_latest_indicators
from crypto_regime_copilot.rag.base import RAGBase


class RAGPgVector(RAGBase):
    """RAG over Postgres: vector search in kb_chunks and values from indicators."""

    def __init__(self, engine: Engine, embedder: Embedder | None = None, **kwargs: Any):
        """
        Args:
            engine: Engine for the project's database.
            embedder: Model that embeds the questions. None loads
                EMBEDDING_MODEL; pass one only to inject a fake in tests.
            **kwargs: Arguments of RAGBase.

        Raises:
            ValueError: If kb_chunks is empty or holds embeddings from
                another model.
        """
        super().__init__(**kwargs)
        self.engine = engine
        self.embedder = embedder or get_embedder()
        self.check_embedding_model()

    def check_embedding_model(self) -> None:
        """
        Fail if kb_chunks was embedded by a model other than EMBEDDING_MODEL.

        Vectors from different models are not comparable. With the same
        dimension the search would still run and silently rank badly.
        """
        with self.engine.connect() as connection:
            models = set(connection.execute(select(kb_chunks.c.embedding_model).distinct()).scalars())
        if models != {EMBEDDING_MODEL}:
            raise ValueError(
                f"kb_chunks holds embeddings from {models or 'no model'}, but the search uses "
                f"{EMBEDDING_MODEL}: run scripts/build_kb.py"
            )

    def search(self, query: str, num_results: int = 5) -> list[dict[str, Any]]:
        return vector_search(self.engine, self.embedder, query, k=num_results, **self.filters)

    def get_indicator_values(self, asset: str, as_of: date | None = None) -> dict[str, Any] | None:
        return get_latest_indicators(self.engine, asset, as_of)
