from collections import defaultdict
from typing import Any

from sqlalchemy import Engine, Text, cast, func, select
from sqlalchemy.dialects.postgresql import TSQUERY

from crypto_regime_copilot.db.schema import TEXT_SEARCH_CONFIG, kb_chunks
from crypto_regime_copilot.kb.embeddings import Embedder

# Columns returned by a search: what the RAG prompt needs to cite and filter
RESULT_COLUMNS = ["chunk_id", "source", "indicator", "section", "status", "text"]

# Constant of reciprocal rank fusion: the usual value, from the original paper
RRF_K = 60


def vector_search(
    engine: Engine,
    model: Embedder,
    query: str,
    k: int = 5,
    **filters: str,
) -> list[dict[str, Any]]:
    """
    Find the chunks whose embeddings are closest to the query's embedding.

    The query is embedded with the same model and normalization as the
    chunks. Postgres ranks every chunk by cosine distance (the <=> operator),
    so without a vector index the search is exact.

    Args:
        engine: Engine for the project's database.
        model: The model that embedded the chunks.
        query: Question in English.
        k: Number of chunks to return.
        **filters: Exact matches on kb_chunks columns, such as
            status="implemented" or indicator="drawdown_30d".

    Returns:
        Up to k chunks, closest first, with the RESULT_COLUMNS and a
        similarity between -1 and 1.
    """
    q = model.encode(query, normalize_embeddings=True)
    distance = kb_chunks.c.embedding.cosine_distance(q)

    statement = (
        select(*[kb_chunks.c[column] for column in RESULT_COLUMNS], (1 - distance).label("similarity"))
        .where(*[kb_chunks.c[column] == value for column, value in filters.items()])
        .order_by(distance)
        .limit(k)
    )

    with engine.connect() as connection:
        return [dict(row) for row in connection.execute(statement).mappings()]


def text_search(
    engine: Engine,
    query: str,
    k: int = 5,
    **filters: str,
) -> list[dict[str, Any]]:
    """
    Find the chunks that share the most words with the query.

    websearch_to_tsquery reduces the query to lexemes (stems without stop
    words) joined by AND. A question rarely has all its words in one chunk,
    so the ANDs become ORs: any shared lexeme is a match, and ts_rank orders
    the matches by how often the lexemes appear in each chunk. ts_rank does
    not weigh rare words more than common ones (there is no IDF).

    Args:
        engine: Engine for the project's database.
        query: Question in English.
        k: Number of chunks to return.
        **filters: Exact matches on kb_chunks columns, as in vector_search.

    Returns:
        Up to k chunks, best first, with the RESULT_COLUMNS and the score
        of ts_rank. Chunks without any lexeme of the query are left out.
    """
    and_query = cast(func.websearch_to_tsquery(TEXT_SEARCH_CONFIG, query), Text)
    or_query = cast(func.replace(and_query, " & ", " | "), TSQUERY)
    score = func.ts_rank(kb_chunks.c.search_vector, or_query)

    statement = (
        select(*[kb_chunks.c[column] for column in RESULT_COLUMNS], score.label("score"))
        .where(kb_chunks.c.search_vector.op("@@")(or_query))
        .where(*[kb_chunks.c[column] == value for column, value in filters.items()])
        .order_by(score.desc(), kb_chunks.c.chunk_id)
        .limit(k)
    )

    with engine.connect() as connection:
        return [dict(row) for row in connection.execute(statement).mappings()]


def reciprocal_rank_fusion(rankings: list[list[str]], k: int = RRF_K) -> dict[str, float]:
    """
    Merge rankings by summing 1 / (k + rank) over the rankings of each item.

    Only positions count, so scores on different scales (a cosine similarity
    and a ts_rank) need no normalization. An item missing from a ranking
    gets nothing from it.

    Args:
        rankings: Lists of ids, best first.
        k: Constant that flattens the difference between top positions.

    Returns:
        The fused score of every id, highest first.
    """
    scores: dict[str, float] = defaultdict(float)
    for ranking in rankings:
        for rank, item in enumerate(ranking, start=1):
            scores[item] += 1 / (k + rank)
    return dict(sorted(scores.items(), key=lambda pair: pair[1], reverse=True))


def hybrid_search(
    engine: Engine,
    model: Embedder,
    query: str,
    k: int = 5,
    candidates: int = 20,
    **filters: str,
) -> list[dict[str, Any]]:
    """
    Fuse the vector and the text search with reciprocal rank fusion.

    Each search returns more candidates than k, so that a chunk ranked just
    below k in one search can still be lifted by the other.

    Args:
        engine: Engine for the project's database.
        model: The model that embedded the chunks.
        query: Question in English.
        k: Number of chunks to return.
        candidates: Number of chunks taken from each search before fusing.
        **filters: Exact matches on kb_chunks columns, as in vector_search.

    Returns:
        Up to k chunks, best first, with the RESULT_COLUMNS and the RRF score.
    """
    vector_results = vector_search(engine, model, query, candidates, **filters)
    text_results = text_search(engine, query, candidates, **filters)

    fused = reciprocal_rank_fusion([
        [row["chunk_id"] for row in vector_results],
        [row["chunk_id"] for row in text_results],
    ])
    rows = {row["chunk_id"]: row for row in vector_results + text_results}

    return [
        {**{column: rows[chunk_id][column] for column in RESULT_COLUMNS}, "score": score}
        for chunk_id, score in list(fused.items())[:k]
    ]
