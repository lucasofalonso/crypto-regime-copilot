# Crypto Regime Copilot

A copilot for reading the market regime of Bitcoin and Ethereum. The long-term goal is to combine market indicators with a knowledge base to describe what the market is doing.

This repository currently holds the data foundation. It collects daily prices from Yahoo Finance, computes backward-looking indicators and loads both into PostgreSQL.

## Table of contents

- [Pipeline](#pipeline)
- [Requirements](#requirements)
- [Setup](#setup)
- [Usage](#usage)
- [Database](#database)
- [Indicators (v1)](#indicators-v1)
- [Limitations](#limitations)
- [Next steps](#next-steps)
- [Project structure](#project-structure)

## Pipeline

```
Yahoo Finance ──ingest_data.py──▶ data/raw/yahoo/<snapshot_id>/*.parquet ──load_db.py──▶ PostgreSQL
```

1. **Ingestion** (`scripts/ingest_data.py`). This script fetches the daily OHLCV history (open, high, low, close and volume) of the assets in `configs/assets.yaml` and saves it as Parquet files in a new snapshot folder.
   - The `snapshot_id` is the UTC time of collection, for example `20261207T141657917998Z`, so the folder names sort in chronological order.
   - Snapshots are never overwritten. The raw data is the primary source of everything downstream.
2. **Load** (`scripts/load_db.py`). This script reads the latest snapshot and processes each asset in four steps:
   1. normalizes the data;
   2. drops the incomplete candle of the collection day;
   3. validates the data;
   4. computes the indicators.

   Then it creates the tables if needed and writes everything in a single transaction.

Everything is prepared and validated before anything is written. If validation fails, the database is left unchanged. The load is an upsert, so running it twice with the same snapshot changes nothing, and a newer snapshot updates the stored rows.

## Requirements

- [uv](https://docs.astral.sh/uv/). It installs Python 3.12+ and the dependencies.
- [Docker](https://docs.docker.com/get-docker/) with Docker Compose. It runs PostgreSQL 17 with [pgvector](https://github.com/pgvector/pgvector).

## Setup

```bash
cp .env.example .env    # then set POSTGRES_PASSWORD
uv sync
docker compose up -d
docker compose ps       # wait until the service is "healthy"
```

PostgreSQL is exposed on host port `5433`. You can change this with `POSTGRES_PORT` in `.env`.

> **Note:** the credentials in `.env` are applied only when the database volume is first created. Changing them later requires recreating the volume with `docker compose down -v`, which deletes the stored data.

## Usage

```bash
uv run python scripts/ingest_data.py   # new snapshot in data/raw/yahoo
uv run python scripts/load_db.py       # load the latest snapshot into PostgreSQL
```

Run the tests:

```bash
uv run pytest
```

## Database

| Table | Key | Content |
|---|---|---|
| `prices` | `(asset, date)` | Daily OHLCV, plus the `snapshot_id` the row was loaded from |
| `indicator_versions` | `indicator_version` | The indicator columns and a description of each version |
| `indicators` | `(asset, date, indicator_version)` | Indicator values. `indicator_version` references `indicator_versions` |
| `kb_chunks` | `id` | Reserved for the knowledge base: text chunks with 384-dimension embeddings. Currently empty |

**Indicator versions are immutable.**
- Any change to the columns or to how they are computed must become a new version, so the rows already stored keep their meaning.
- Loading an existing version does not change the registered version.

## Indicators (v1)

All indicators are backward-looking and use only closed days. Each one is `NULL` in the first rows of an asset, until its window is filled.

| Indicator | Formula | Leading `NULL`s |
|---|---|---|
| `return_1d` | `close / close 1 day before - 1` | 1 |
| `return_7d` | `close / close 7 days before - 1` | 7 |
| `return_30d` | `close / close 30 days before - 1` | 30 |
| `volatility_30d` | Sample standard deviation of `return_1d` over 30 days | 30 |
| `drawdown_30d` | `close / highest close over 30 days - 1` (zero or negative) | 29 |
| `volume_zscore_30d` | `(volume - 30-day mean) / 30-day standard deviation` | 29 |

## Limitations

- **Only closed UTC days.** Yahoo Finance daily candles follow the UTC day. The candle of the collection day is still open, so it is dropped. Data collected on 2026-12-07 therefore ends on 2026-12-06.
- **Manual collection.** Snapshots are only created when `ingest_data.py` is run.
- **Single source.** All prices come from Yahoo Finance, through [yfinance](https://github.com/ranaroussi/yfinance), with no cross-check against another source.

## Next steps

- **Daily scheduling.** Run ingestion and load shortly after the UTC day closes, around 00:05 UTC. This could use cron, or an ingestion service in Docker Compose.

## Project structure

```
configs/assets.yaml        assets, start date and interval
scripts/                   ingest_data.py, load_db.py
src/crypto_regime_copilot/
├── ingestion/             Yahoo Finance client
├── data/                  OHLCV normalization, validation, partial-day cut
├── features/              indicators and their version
└── db/                    engine, schema and load functions
notebooks/stages/          notebooks for each pipeline stage
tests/                     pytest suite
docker-compose.yml         PostgreSQL + pgvector
```
