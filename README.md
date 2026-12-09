# Crypto Regime Copilot

A copilot for reading the market regime of Bitcoin and Ethereum. The long-term goal is to combine market indicators with a knowledge base to describe what the market is doing.

This repository currently holds two foundations, both stored in PostgreSQL, and a first way of answering questions with them:
- **Market data.** Daily prices from Yahoo Finance and the backward-looking indicators computed from them.
- **Knowledge base.** Notes that explain each indicator and the project's conventions, split into chunks and embedded for semantic search.
- **Retrieval-augmented answers.** An LLM answers a question about an asset with the notes that explain the indicators and the values of those indicators, citing both.

## Table of contents

- [Pipeline](#pipeline)
- [Requirements](#requirements)
- [Setup](#setup)
- [Usage](#usage)
- [Database](#database)
- [Indicators (v1)](#indicators-v1)
- [Knowledge base](#knowledge-base)
- [Retrieval-augmented answers](#retrieval-augmented-answers)
- [Limitations](#limitations)
- [Next steps](#next-steps)
- [Project structure](#project-structure)

## Pipeline

```
Yahoo Finance ──ingest_data.py──▶ data/raw/yahoo/<snapshot_id>/*.parquet ──load_db.py──▶ PostgreSQL
kb/*/*.md ──build_kb.py──▶ PostgreSQL (kb_chunks)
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

3. **Knowledge base** (`scripts/build_kb.py`). This script splits the notes in `kb/` into chunks, embeds them and writes them in a single transaction. See [Knowledge base](#knowledge-base).

## Requirements

- [uv](https://docs.astral.sh/uv/). It installs Python 3.12+ and the dependencies.
- [Docker](https://docs.docker.com/get-docker/) with Docker Compose. It runs PostgreSQL 17 with [pgvector](https://github.com/pgvector/pgvector).

## Setup

```bash
cp .env.example .env    # then set POSTGRES_PASSWORD, OPENAI_API_KEY and LLM_MODEL
uv sync
docker compose up -d
docker compose ps       # wait until the service is "healthy"
```

PostgreSQL is exposed on host port `5433`. You can change this with `POSTGRES_PORT` in `.env`.

`OPENAI_API_KEY` and `LLM_MODEL` (for example `gpt-5.4-mini`) are only needed for the retrieval-augmented answers.

> **Note:** the credentials in `.env` are applied only when the database volume is first created. Changing them later requires recreating the volume with `docker compose down -v`, which deletes the stored data.

## Usage

```bash
uv run python scripts/ingest_data.py   # new snapshot in data/raw/yahoo
uv run python scripts/load_db.py       # load the latest snapshot into PostgreSQL
uv run python scripts/build_kb.py      # embed the kb/ notes into PostgreSQL
uv run python scripts/evaluate_retrieval.py   # hit rate and MRR of each search method
```

The first run of `build_kb.py` downloads the embedding model (about 90 MB) to the Hugging Face cache in your home folder, outside the repository. PyTorch is installed from its CPU-only index, which avoids the CUDA libraries of the default Linux build.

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
| `kb_chunks` | `chunk_id` | One chunk per note section: text, metadata, 384-dimension embedding and a generated `tsvector` for text search. `indicator_version` references `indicator_versions` and is `NULL` for planned indicators and concept notes |

**Indicator versions are immutable.**
- Any change to the columns or to how they are computed must become a new version, so the rows already stored keep their meaning.
- Loading an existing version does not change the registered version.

**Schema changes.** The scripts create missing tables but never alter existing ones. `kb_chunks` is rebuilt from the notes in seconds, so after a change to its definition it is enough to drop it and run `build_kb.py` again. The market tables would need an `ALTER TABLE` or a migration tool such as Alembic.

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

## Knowledge base

The notes in `kb/` explain what the indicators mean, so that answers about the market can cite them. They are written in English and contain no market values: the numbers always come from the database.

```
kb/indicators/   one note per indicator, implemented (v1) or planned
kb/concepts/     conventions (closed UTC days, warm-up NULLs, versions) and annualization
kb/eval/         questions for the retrieval evaluation
```

Each indicator note has YAML front matter (indicator, status, version, window, unit) and the same four sections: *What it measures*, *How it is computed in this project*, *How to read it in crypto* and *Pitfalls*. Tests check that the front matter matches the code and that every computed indicator has a note.

**Chunks.** Each `##` section of a note is one chunk, with the id `<note>:<section slug>`, for example `drawdown_30d:pitfalls`. The ids do not depend on the order of the sections, so inserting a section does not change the others. The 40 current chunks have at most 166 tokens, below the 256-token limit of the model.

**Embeddings.** [all-MiniLM-L6-v2](https://huggingface.co/sentence-transformers/all-MiniLM-L6-v2), 384 dimensions, normalized. The text embedded is the chunk preceded by a header with the note and section names (`drawdown_30d — Pitfalls`), which places each chunk within its subject. Each row records the model that embedded it, because vectors from different models are not comparable.

**Load.** `build_kb.py` is idempotent.
- A chunk is rewritten only when its text, metadata or model changed.
- Chunks that no longer exist in the notes are deleted.
- A second run with the same notes reports every chunk as unchanged.

**Search** (`src/crypto_regime_copilot/kb/search.py`)

| Function | How it ranks |
|---|---|
| `vector_search` | Cosine distance between the query and chunk embeddings (pgvector `<=>`). Exact: there are too few rows for an approximate index |
| `text_search` | `ts_rank` over the generated `tsvector` (note name, section and text, English stemming, GIN index). The query lexemes are joined with OR, because AND required every word of the question and matched almost nothing |
| `hybrid_search` | Reciprocal rank fusion of the two: each list adds `1 / (60 + rank)` to a chunk's score |

All three accept exact-match filters, such as `status="implemented"`.

**Evaluation.** `kb/eval/retrieval_questions.csv` holds 15 questions, each mapped to the chunk that should answer it, plus one question outside the knowledge base, which is excluded from the metrics. `evaluate()` takes any function from a question to a ranked list of chunk ids, so every method is measured in the same way. Results with `k = 5`:

| Method | Hit rate@5 | MRR |
|---|---|---|
| Vector | 1.000 | 0.856 |
| Text | 1.000 | 0.752 |
| Hybrid | 1.000 | 0.856 |

All methods find the expected chunk in the top 5. Vector search usually finds the right note but sometimes ranks a sibling section first. Text search does better when the question repeats words of the chunk or of its section title. Hybrid search fixes two of those cases but loses positions in three others, so its MRR ties with vector search.

**Decision:** vector search is the default, because the hybrid search runs two queries for no measured gain. The other two methods stay in the code so that the comparison can be repeated as the knowledge base grows.

## Retrieval-augmented answers

`RAGPgVector` (`src/crypto_regime_copilot/rag/`) answers a question about one asset with two sources in the same prompt:
- **What the indicators mean:** the 5 chunks closest to the question, from `vector_search`. Planned indicators are not filtered out: their chunks are labeled `planned - not computed yet by this project`, so the LLM can explain them without giving a value.
- **What the indicators are worth:** the asset's latest row of `indicators` (or the latest up to a given date), from `get_latest_indicators` (`src/crypto_regime_copilot/market/queries.py`).

```python
from crypto_regime_copilot.db.engine import get_engine
from crypto_regime_copilot.rag.base import get_llm_client
from crypto_regime_copilot.rag.pgvector import RAGPgVector

rag = RAGPgVector(get_engine(), llm_client=get_llm_client())
result = rag.rag("How is BTC doing right now in terms of drawdown and volatility?", "BTC-USD")
print(result["answer"])
```

`rag()` returns the answer with what produced it: the retrieved `chunk_ids`, the date of the values, the full prompt, the token usage and the cost in US dollars.

**The numbers are formatted in code, not by the LLM.** Fractions become percentages with 2 decimals, `volatility_30d` is marked as daily and not annualized, and `NULL` becomes `not available (window warm-up)`. The LLM only copies them.

**Rules for the LLM** (`INSTRUCTIONS` in `rag/base.py`):
- answer only from the context, and say so when the answer is not there;
- cite the `chunk_id` in square brackets after every statement taken from the knowledge base;
- never give a value for a planned indicator;
- take every number from the indicator values, with its date, and never estimate or calculate new ones;
- treat the values as valid only for their date, and never replace a missing value with another indicator;
- end with a note that the answer is not investment advice.

Part of an answer, for BTC on 2026-12-08:

> For BTC on 2026-12-08, the 30-day drawdown is -37.12%, which means the price is well below its recent 30-day high and fits a deep recent decline rather than a near-high/uptrend state. [drawdown_30d:how-to-read-it-in-crypto] [drawdown_30d:pitfalls]
>
> Its 30-day volatility is 4.03% daily, not annualized. High volatility alongside negative returns and a deep drawdown is the typical profile of a stressed market. [volatility_30d:how-to-read-it-in-crypto]

With `gpt-5.4-mini`, the four test questions used between 1,000 and 1,150 input tokens and cost between US$ 0.0013 and US$ 0.0020 each.

The pipeline is fixed: every question retrieves both sources, even a purely conceptual one, and the asset is passed explicitly. Deciding what to retrieve is left to an agent.

## Limitations

- **Only closed UTC days.** Yahoo Finance daily candles follow the UTC day. The candle of the collection day is still open, so it is dropped. Data collected on 2026-12-07 therefore ends on 2026-12-06.
- **Manual collection.** Snapshots are only created when `ingest_data.py` is run.
- **Single source.** All prices come from Yahoo Finance, through [yfinance](https://github.com/ranaroussi/yfinance), with no cross-check against another source.
- **Small, optimistic evaluation.** The 15 questions were written by the author of the notes, knowing their wording. They are enough to compare methods, not to estimate how well real questions will be answered.
- **No relevance threshold.** Searches always return k chunks, even for questions outside the knowledge base. In the evaluation, the out-of-scope question had a top similarity of 0.31, against at least 0.43 for the others, but 15 questions are too few to set a cut-off.
- **Answers are not evaluated automatically.** The rules for the LLM were checked by hand on a few questions. Nothing measures yet whether citations exist in the context or whether every number comes from the indicator values.
- **One question, one asset, no memory.** Each call answers a single question about one asset, with no conversation history.

## Next steps

- **Daily scheduling.** Run ingestion and load shortly after the UTC day closes, around 00:05 UTC. This could use cron, or an ingestion service in Docker Compose.
- **Agent.** Turn the search and the indicator query into tools, so that an LLM decides what to retrieve, which asset a question is about and when to ask back, with a conversation history.

## Project structure

```
configs/assets.yaml        assets, start date and interval
kb/                        knowledge base notes and evaluation questions
scripts/                   ingest_data.py, load_db.py, build_kb.py, evaluate_retrieval.py
src/crypto_regime_copilot/
├── ingestion/             Yahoo Finance client
├── data/                  OHLCV normalization, validation, partial-day cut
├── features/              indicators and their version
├── db/                    engine, schema and load functions
├── kb/                    notes, embeddings, search and evaluation
├── market/                queries on the market tables
└── rag/                   RAG pipeline, context formatting and LLM rules
notebooks/stages/          notebooks for each pipeline stage
tests/                     pytest suite
docker-compose.yml         PostgreSQL + pgvector
```
