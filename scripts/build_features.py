import json

import pandas as pd

from crypto_regime_copilot.assets_config import BTC_TICKER, ETH_TICKER
from crypto_regime_copilot.data.ohlcv import normalize_ohlcv, validate_ohlcv
from crypto_regime_copilot.features.market import add_market_metrics
from crypto_regime_copilot.paths import DATA_INTERIM_YAHOO_DIR, DATA_RAW_YAHOO_DIR


def main() -> None:
    # Snapshot ids are UTC timestamps, so the latest one is the last by name
    raw_dir = max(DATA_RAW_YAHOO_DIR.iterdir())
    snapshot_id = raw_dir.name

    # Process everything before writing, so a failed validation leaves no partial output
    datasets = {}

    for ticker in (BTC_TICKER, ETH_TICKER):
        data = normalize_ohlcv(pd.read_parquet(raw_dir / f"{ticker}.parquet"))
        validate_ohlcv(data)

        datasets[ticker] = add_market_metrics(data)

    interim_dir = DATA_INTERIM_YAHOO_DIR / snapshot_id
    interim_dir.mkdir(parents=True, exist_ok=True)

    metadata = {"snapshot_id": snapshot_id, "assets": {}}

    for ticker, data in datasets.items():
        output_path = interim_dir / f"{ticker}.parquet"

        data.to_parquet(
            output_path,
            engine="pyarrow",
            index=True,
        )

        metadata["assets"][ticker] = {"max_date": data.index.max().isoformat()}

        print(f"Saved {len(data)} rows to {output_path}")

    metadata_path = interim_dir / "metadata.json"
    metadata_path.write_text(json.dumps(metadata, indent=2) + "\n", encoding="utf-8")

    print(f"Saved metadata to {metadata_path}")


if __name__ == "__main__":
    main()
