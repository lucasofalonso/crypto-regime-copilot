from datetime import date
from typing import Any

import pandas as pd
from sqlalchemy import Engine, select

from crypto_regime_copilot.db.schema import indicators
from crypto_regime_copilot.features.market import INDICATOR_COLUMNS, INDICATOR_VERSION


def get_latest_indicators(
    engine: Engine,
    asset: str,
    as_of: date | None = None,
    indicator_version: str = INDICATOR_VERSION,
) -> dict[str, Any] | None:
    """
    Read the indicator values of an asset on its latest date up to as_of.

    Args:
        engine: Engine for the project's database.
        asset: Ticker as stored in the tables, such as "BTC-USD".
        as_of: Latest date to consider. None means the most recent row.
            It must be a date: a string is sent as VARCHAR, which Postgres
            does not compare with a DATE column.
        indicator_version: Version of the indicators to read.

    Returns:
        The row as a dict (asset, date, indicator_version and the indicator
        columns), with None for values still in the warm-up of their window.
        None if there is no row: an unknown ticker or a date before the
        start of the series.
    """
    statement = select(indicators).where(
        indicators.c.asset == asset,
        indicators.c.indicator_version == indicator_version,
    )
    if as_of is not None:
        statement = statement.where(indicators.c.date <= as_of)
    statement = statement.order_by(indicators.c.date.desc()).limit(1)

    with engine.connect() as connection:
        row = connection.execute(statement).mappings().first()

    return dict(row) if row else None


def get_indicator_history(
    engine: Engine,
    asset: str,
    as_of: date,
    indicator_version: str = INDICATOR_VERSION,
) -> pd.DataFrame:
    """
    Read every stored indicator row of an asset up to a date.

    Args:
        engine: Engine for the project's database.
        asset: Ticker as stored in the tables, such as "BTC-USD".
        as_of: Last date to read, inclusive.
        indicator_version: Version of the indicators to read.

    Returns:
        The indicator columns indexed by date (datetime), in ascending order.
    """
    statement = (
        select(indicators)
        .where(
            indicators.c.asset == asset,
            indicators.c.indicator_version == indicator_version,
            indicators.c.date <= as_of,
        )
        .order_by(indicators.c.date)
    )
    history = pd.read_sql(statement, engine)
    history["date"] = pd.to_datetime(history["date"])

    return history.set_index("date")[INDICATOR_COLUMNS]
