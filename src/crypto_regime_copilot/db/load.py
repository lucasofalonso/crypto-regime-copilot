import pandas as pd

from typing import Any

from sqlalchemy import Connection, delete, func, literal_column, tuple_
from sqlalchemy.dialects.postgresql import insert

from crypto_regime_copilot.db.schema import indicator_versions, indicators, kb_chunks, prices
from crypto_regime_copilot.features.market import (
    INDICATOR_COLUMNS,
    INDICATOR_DESCRIPTION,
    INDICATOR_VERSION,
)

PRICE_COLUMNS = ["open", "high", "low", "close", "volume", "snapshot_id"]

# Columns of kb_chunks rewritten by a reload; chunk_id is the key and
# updated_at is set by the database
KB_CHUNK_COLUMNS = [
    "source",
    "category",
    "indicator",
    "section",
    "status",
    "indicator_version",
    "text",
    "content_hash",
    "embedding_model",
    "embedding",
]


def to_records(data: pd.DataFrame, **constants: str) -> list[dict[str, Any]]:
    """
    Convert daily data into rows for a database insert.

    The DatetimeIndex becomes a "date" column of calendar days, each keyword
    argument becomes a column with that value in every row, and NaN becomes
    None, which the driver sends as NULL.

    Args:
        data: Daily data indexed by a UTC DatetimeIndex.
        **constants: Columns with the same value in every row, such as
            asset="BTC-USD".

    Returns:
        One dictionary per row, keyed by column name.
    """
    frame = (
        data
        .rename_axis("date")
        .reset_index()
        .assign(date=lambda df: df["date"].dt.date, **constants)
    )

    return frame.astype(object).where(frame.notna(), None).to_dict(orient="records")


def register_indicator_version(connection: Connection) -> None:
    """
    Register the current indicator version, unless it is already registered.

    A registered version is never changed, so that the rows stored under it
    keep their meaning. A change to the indicators needs a new version.

    Args:
        connection: Connection inside the transaction of the load.
    """
    statement = insert(indicator_versions).on_conflict_do_nothing(
        index_elements=["indicator_version"],
    )

    connection.execute(
        statement,
        {
            "indicator_version": INDICATOR_VERSION,
            "indicators": INDICATOR_COLUMNS,
            "description": INDICATOR_DESCRIPTION,
        },
    )


def upsert_prices(connection: Connection, records: list[dict[str, Any]]) -> None:
    """
    Insert daily prices, replacing the values of (asset, date) pairs already stored.

    Args:
        connection: Connection inside the transaction of the load.
        records: Rows built by to_records, with asset and snapshot_id.
    """
    statement = insert(prices)
    statement = statement.on_conflict_do_update(
        index_elements=["asset", "date"],
        set_={column: statement.excluded[column] for column in PRICE_COLUMNS},
    )

    connection.execute(statement, records)


def upsert_indicators(connection: Connection, records: list[dict[str, Any]]) -> None:
    """
    Insert indicators, replacing the values of (asset, date, version) keys already stored.

    Args:
        connection: Connection inside the transaction of the load.
        records: Rows built by to_records, with asset and indicator_version.
    """
    statement = insert(indicators)
    statement = statement.on_conflict_do_update(
        index_elements=["asset", "date", "indicator_version"],
        set_={column: statement.excluded[column] for column in INDICATOR_COLUMNS},
    )

    connection.execute(statement, records)


def upsert_kb_chunks(connection: Connection, records: list[dict[str, Any]]) -> tuple[int, int]:
    """
    Insert knowledge base chunks, updating only the stored chunks that changed.

    A stored chunk is rewritten only if one of its columns differs from the
    new record; the embedding is compared through content_hash. Unchanged
    chunks are left as they are, so their updated_at keeps the time of their
    last real change.

    Args:
        connection: Connection inside the transaction of the load.
        records: Chunks built by embed_chunks.

    Returns:
        The number of inserted chunks and the number of updated chunks.
    """
    compared = [column for column in KB_CHUNK_COLUMNS if column != "embedding"]

    statement = insert(kb_chunks)
    statement = statement.on_conflict_do_update(
        index_elements=["chunk_id"],
        set_={
            **{column: statement.excluded[column] for column in KB_CHUNK_COLUMNS},
            "updated_at": func.now(),
        },
        where=tuple_(*[kb_chunks.c[column] for column in compared]).is_distinct_from(
            tuple_(*[statement.excluded[column] for column in compared])
        ),
    )
    # xmax is 0 for a row version created by an insert and not 0 for one
    # created by an update; rows skipped by the WHERE are not returned
    statement = statement.returning(literal_column("xmax = 0").label("inserted"))

    inserted = [row.inserted for row in connection.execute(statement, records)]

    return sum(inserted), len(inserted) - sum(inserted)


def prune_kb_chunks(connection: Connection, chunk_ids: list[str]) -> int:
    """
    Delete the stored chunks whose notes or sections no longer exist.

    Args:
        connection: Connection inside the transaction of the load.
        chunk_ids: The chunk ids of the current knowledge base.

    Returns:
        The number of deleted chunks.

    Raises:
        ValueError: If chunk_ids is empty, which would delete every chunk.
    """
    if not chunk_ids:
        raise ValueError("No current chunk ids: refusing to delete every chunk")

    result = connection.execute(delete(kb_chunks).where(kb_chunks.c.chunk_id.not_in(chunk_ids)))

    return result.rowcount
