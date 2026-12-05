from datetime import datetime, timezone

from crypto_regime_copilot.assets_config import (
    BTC_TICKER,
    ETH_TICKER,
    START_DATE,
)
from crypto_regime_copilot.ingestion.yahoo import fetch_ohlcv_data
from crypto_regime_copilot.paths import DATA_RAW_YAHOO_DIR


def main() -> None:
    snapshot_id = datetime.now(timezone.utc).strftime(
        "%Y%m%dT%H%M%S%fZ"
    )

    # Fetch everything before writing, so a failed fetch leaves no partial snapshot
    datasets = {}

    for ticker in (BTC_TICKER, ETH_TICKER):
        data = fetch_ohlcv_data(ticker, START_DATE)

        if data.empty:
            raise ValueError(f"No data returned for {ticker}")

        datasets[ticker] = data

    raw_dir = DATA_RAW_YAHOO_DIR / snapshot_id
    raw_dir.mkdir(parents=True, exist_ok=False)

    for ticker, data in datasets.items():
        output_path = raw_dir / f"{ticker}.parquet"

        data.to_parquet(
            output_path,
            engine="pyarrow",
            index=True,
        )

        print(f"Saved {len(data)} rows to {output_path}")


if __name__ == "__main__":
    main()
