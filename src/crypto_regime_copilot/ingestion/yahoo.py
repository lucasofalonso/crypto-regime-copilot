import pandas as pd
import yfinance as yf


def fetch_ohlcv_data(asset_ticker: str, start_date: str) -> pd.DataFrame:
    """
    Fetch daily OHLCV data for an asset from Yahoo Finance.

    Prices are adjusted (auto_adjust=True) and corporate actions
    (dividends and splits) are not included.

    Args:
        asset_ticker: Yahoo Finance ticker of the asset (e.g. "BTC-USD").
        start_date: First date to fetch, inclusive, in "YYYY-MM-DD" format.

    Returns:
        DataFrame with the columns Open, High, Low, Close and Volume,
        indexed by a timezone-aware DatetimeIndex named "Date". Empty if
        Yahoo returns no data for the ticker.
    """
    return yf.Ticker(asset_ticker).history(
        start=start_date,
        auto_adjust=True,
        actions=False,
    )
