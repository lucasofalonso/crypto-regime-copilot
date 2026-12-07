import pandas as pd

from crypto_regime_copilot.assets_config import BTC_TICKER, ETH_TICKER
from crypto_regime_copilot.data.ohlcv import drop_partial_day, normalize_ohlcv, validate_ohlcv
from crypto_regime_copilot.db.engine import get_engine
from crypto_regime_copilot.db.load import (
    register_indicator_version,
    to_records,
    upsert_indicators,
    upsert_prices,
)
from crypto_regime_copilot.db.schema import create_tables
from crypto_regime_copilot.features.market import (
    INDICATOR_COLUMNS,
    INDICATOR_VERSION,
    add_market_indicators,
)
from crypto_regime_copilot.paths import DATA_RAW_YAHOO_DIR


def main() -> None:
    # Snapshot ids are UTC timestamps, so the latest one is the last by name
    raw_dir = max(DATA_RAW_YAHOO_DIR.iterdir())
    snapshot_id = raw_dir.name

    # Prepare and validate everything before writing, so a failed validation
    # leaves the database unchanged
    price_records = []
    indicator_records = []

    for ticker in (BTC_TICKER, ETH_TICKER):
        raw = pd.read_parquet(raw_dir / f"{ticker}.parquet")
        data = drop_partial_day(normalize_ohlcv(raw), snapshot_id)
        # Validate after dropping the date with partial candle
        validate_ohlcv(data)

        price_records += to_records(data, asset=ticker, snapshot_id=snapshot_id)
        indicator_records += to_records(
            add_market_indicators(data)[INDICATOR_COLUMNS],
            asset=ticker,
            indicator_version=INDICATOR_VERSION,
        )

    engine = get_engine()
    create_tables(engine)

    # One transaction: the version, the prices and the indicators are stored
    # together or not at all
    # The order matters: must be a version of indicators before filling the data of prices and indicators itself
    with engine.begin() as connection:
        register_indicator_version(connection)
        upsert_prices(connection, price_records)
        upsert_indicators(connection, indicator_records)

    print(
        f"Loaded snapshot {snapshot_id}: {len(price_records)} price rows "
        f"and {len(indicator_records)} indicator rows"
    )


if __name__ == "__main__":
    main()