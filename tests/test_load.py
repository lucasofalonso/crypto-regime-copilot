import datetime

import pandas as pd

from crypto_regime_copilot.db.load import to_records

NAN = float("nan")


def make_daily(values: list[float]) -> pd.DataFrame:
    return pd.DataFrame(
        {"return_1d": values},
        index=pd.date_range("2024-01-01", periods=len(values), freq="D", tz="UTC", name="Date"),
    )


def test_to_records_turns_the_index_into_calendar_days():
    records = to_records(make_daily([NAN, 0.1]))

    assert [record["date"] for record in records] == [
        datetime.date(2024, 1, 1),
        datetime.date(2024, 1, 2),
    ]


def test_to_records_turns_nan_into_none():
    # The driver sends None as NULL; a NaN would be stored as the number NaN
    records = to_records(make_daily([NAN, 0.1]))

    assert records[0]["return_1d"] is None
    assert records[1]["return_1d"] == 0.1


def test_to_records_adds_the_constants_to_every_row():
    records = to_records(make_daily([NAN, 0.1]), asset="BTC-USD", indicator_version="v1")

    assert records == [
        {"date": datetime.date(2024, 1, 1), "return_1d": None, "asset": "BTC-USD", "indicator_version": "v1"},
        {"date": datetime.date(2024, 1, 2), "return_1d": 0.1, "asset": "BTC-USD", "indicator_version": "v1"},
    ]
