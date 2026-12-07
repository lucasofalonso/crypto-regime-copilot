import pandas as pd

from typing import Any

from sqlalchemy import Connection
from sqlalchemy.dialects.postgresql import insert

from crypto_regime_copilot.db.schema import indicator_versions, indicators, prices
from crypto_regime_copilot.features.market import (
    INDICATOR_COLUMNS,
    INDICATOR_DESCRIPTION,
    INDICATOR_VERSION,
)

PRICE_COLUMNS = ["open", "high", "low", "close", "volume", "snapshot_id"]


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