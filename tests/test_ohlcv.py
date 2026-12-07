import pandas as pd
import pytest

from crypto_regime_copilot.data.ohlcv import drop_partial_day, normalize_ohlcv, validate_ohlcv


def make_raw_ohlcv() -> pd.DataFrame:
    return pd.DataFrame(
        {
            "Open": [10.0, 11.0, 12.0, 13.0, 14.0],
            "High": [11.0, 12.0, 13.0, 14.0, 15.0],
            "Low": [9.0, 10.0, 11.0, 12.0, 13.0],
            "Close": [10.5, 11.5, 12.5, 13.5, 14.5],
            "Volume": [100, 200, 300, 400, 500],
        },
        index=pd.date_range("2024-01-01", periods=5, freq="D", tz="UTC", name="Date"),
    )


def make_ohlcv() -> pd.DataFrame:
    return normalize_ohlcv(make_raw_ohlcv())


def test_normalize_lowercases_column_names():
    raw = make_raw_ohlcv()

    result = normalize_ohlcv(raw)

    assert list(result.columns) == ["open", "high", "low", "close", "volume"]
    assert result["close"].tolist() == [10.5, 11.5, 12.5, 13.5, 14.5]
    assert result.index.equals(raw.index)


def test_normalize_does_not_change_input():
    raw = make_raw_ohlcv()

    normalize_ohlcv(raw)

    assert list(raw.columns) == ["Open", "High", "Low", "Close", "Volume"]


def test_validate_accepts_valid_data(capsys):
    validate_ohlcv(make_ohlcv())

    assert "OHLCV data is valid: 5 rows from 2024-01-01 to 2024-01-05" in capsys.readouterr().out


def test_validate_rejects_empty_data():
    with pytest.raises(ValueError, match="OHLCV data is empty"):
        validate_ohlcv(make_ohlcv().iloc[0:0])


def test_validate_rejects_missing_column():
    data = make_ohlcv().drop(columns="volume")

    with pytest.raises(ValueError, match=r"Missing columns: \['volume'\]"):
        validate_ohlcv(data)


def test_validate_rejects_raw_column_names():
    with pytest.raises(ValueError, match="Missing columns"):
        validate_ohlcv(make_raw_ohlcv())


def test_validate_rejects_non_numeric_column():
    data = make_ohlcv()
    data["close"] = data["close"].astype(str)

    with pytest.raises(ValueError, match=r"Non-numeric columns: \['close'\]"):
        validate_ohlcv(data)


def test_validate_rejects_missing_values():
    data = make_ohlcv()
    data.loc[data.index[2], "close"] = None

    with pytest.raises(ValueError, match="OHLCV columns have missing values"):
        validate_ohlcv(data)


def test_validate_rejects_non_datetime_index():
    data = make_ohlcv().reset_index(drop=True)

    with pytest.raises(ValueError, match="Index is not a UTC DatetimeIndex"):
        validate_ohlcv(data)


def test_validate_rejects_non_utc_timezone():
    data = make_ohlcv().tz_convert("America/New_York")

    with pytest.raises(ValueError, match="Index is not a UTC DatetimeIndex"):
        validate_ohlcv(data)


def test_validate_rejects_nat_in_index():
    data = make_ohlcv()
    data.index = data.index.where(data.index != data.index[2])

    with pytest.raises(ValueError, match="Index has missing dates"):
        validate_ohlcv(data)


def test_validate_rejects_duplicate_dates():
    data = make_ohlcv()
    data = pd.concat([data, data.iloc[[-1]]])

    with pytest.raises(ValueError, match="exactly one row per day"):
        validate_ohlcv(data)


def test_validate_rejects_descending_order():
    data = make_ohlcv().iloc[::-1]

    with pytest.raises(ValueError, match="exactly one row per day"):
        validate_ohlcv(data)


def test_validate_rejects_missing_day():
    data = make_ohlcv().drop(index=pd.Timestamp("2024-01-03", tz="UTC"))

    with pytest.raises(ValueError, match="exactly one row per day"):
        validate_ohlcv(data)


def test_drop_partial_day_drops_the_collection_day():
    # make_ohlcv() covers 2024-01-01 to 2024-01-05
    result = drop_partial_day(make_ohlcv(), "20240105T142153341799Z")

    assert result.index[-1] == pd.Timestamp("2024-01-04", tz="UTC")
    assert len(result) == 4


def test_drop_partial_day_keeps_the_previous_day_right_after_midnight():
    # Collected 30 seconds into 2024-01-05: the 2024-01-04 candle had already closed
    result = drop_partial_day(make_ohlcv(), "20240105T000030000000Z")

    assert result.index[-1] == pd.Timestamp("2024-01-04", tz="UTC")


def test_drop_partial_day_keeps_all_rows_of_an_earlier_period():
    data = make_ohlcv()

    result = drop_partial_day(data, "20240110T120000000000Z")

    pd.testing.assert_frame_equal(result, data)
