import pandas as pd

OHLCV_COLUMNS = ["open", "high", "low", "close", "volume"]


def normalize_ohlcv(data: pd.DataFrame) -> pd.DataFrame:
    """
    Convert the column names of raw OHLCV data to lowercase.

    Args:
        data: Raw OHLCV data, as returned by fetch_ohlcv_data.

    Returns:
        Copy of the input with lowercase column names.
    """
    return data.rename(columns=str.lower)


def validate_ohlcv(data: pd.DataFrame) -> None:
    """
    Check the schema and the index of normalized daily OHLCV data.

    Prints a confirmation message when all checks pass.

    Args:
        data: Normalized OHLCV data, as returned by normalize_ohlcv.

    Raises:
        ValueError: If the data is empty, if an OHLCV column is missing, is
            not numeric or has missing values, or if the index is not a UTC
            DatetimeIndex without missing dates and with exactly one row per
            day in ascending order.
    """
    if data.empty:
        raise ValueError("OHLCV data is empty")

    missing_columns = [column for column in OHLCV_COLUMNS if column not in data.columns]

    if missing_columns:
        raise ValueError(f"Missing columns: {missing_columns}")

    non_numeric_columns = [
        column
        for column in OHLCV_COLUMNS
        if not pd.api.types.is_numeric_dtype(data[column])
    ]

    if non_numeric_columns:
        raise ValueError(f"Non-numeric columns: {non_numeric_columns}")

    if data[OHLCV_COLUMNS].isna().any().any():
        raise ValueError("OHLCV columns have missing values")

    if not isinstance(data.index, pd.DatetimeIndex) or str(data.index.tz) != "UTC":
        raise ValueError("Index is not a UTC DatetimeIndex")

    if data.index.hasnans:
        raise ValueError("Index has missing dates")

    # A 1-day step between every pair of consecutive rows also rules out
    # duplicate dates and descending order
    intervals = data.index.to_series().diff().dropna()

    if not (intervals == pd.Timedelta(days=1)).all():
        raise ValueError("Index does not have exactly one row per day in ascending order")

    print(f"OHLCV data is valid: {len(data)} rows from {data.index[0].date()} to {data.index[-1].date()}")


def drop_partial_day(data: pd.DataFrame, snapshot_id: str) -> pd.DataFrame:
    """
    Drop the rows of days that had not closed when the snapshot was taken.

    The snapshot id starts with its UTC collection date (YYYYMMDD), and a
    daily candle is complete only for the days before that date.

    Args:
        data: Daily OHLCV data indexed by a UTC DatetimeIndex.
        snapshot_id: Id of the snapshot the data comes from, such as
            "20261205T142153341799Z".

    Returns:
        The rows dated before the day the snapshot was taken.
    """
    collection_day = pd.Timestamp(snapshot_id[:8], tz="UTC")

    return data[data.index < collection_day]