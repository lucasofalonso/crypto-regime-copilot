# Crypto Regime Copilot

A copilot for reading the market regime of Bitcoin and Ethereum. You ask a question in a chat, and an agent answers with the project's own indicators, a model, similar days in the past and notes that explain them.

## Problem

Someone who holds or studies Bitcoin and Ethereum reads the market every day: is it in an uptrend or a downtrend, how far is it from its recent high, and is the next week more likely to be up? The usual answers are either loose opinions or indicators without context. This project answers with evidence that can be checked: indicators computed from daily candles, a model that scores how much the next 7 days look like an "up" week and is measured against simple baselines, the past days most similar to today, and notes that explain each number. The user asks in a chat, picks an asset and a date, and every answer shows which sources it used. Crypto is the new problem definition: two assets that trade 24 hours a day, daily UTC candles, a 7-day horizon and a strategy of weekly deposits, instead of a week-long strategy on the largest stocks.

![The chat, with a panel that shows how the answer was built](docs/images/app.png)

The repository is built in layers:
- **Market data.** Daily prices from Yahoo Finance and the backward-looking indicators computed from them.
- **Knowledge base.** Notes that explain each indicator and the project's conventions, split into chunks and embedded for semantic search.
- **Retrieval-augmented answers.** An LLM answers a question about an asset with the notes that explain the indicators and the values of those indicators, citing both.
- **Regime model and backtest.** A classifier scores how much the next 7 days look like an "up" week, and a backtest measures whether a strategy that follows it beats buying without ever selling, after fees.
- **Agent and app.** An LLM chooses which of these sources to consult, through typed tools, and a web chat shows each step.

This is an educational project, not investment advice.

## Table of contents

- [Problem](#problem)
- [For reviewers](#for-reviewers)
- [Pipeline](#pipeline)
- [Requirements](#requirements)
- [Setup](#setup)
- [Usage](#usage)
- [Database](#database)
- [Indicators (v1)](#indicators-v1)
- [Knowledge base](#knowledge-base)
- [Retrieval-augmented answers](#retrieval-augmented-answers)
- [Regime model and backtest](#regime-model-and-backtest)
- [Agent](#agent)
- [App](#app)
- [Limitations](#limitations)
- [Next steps](#next-steps)
- [Project structure](#project-structure)

## For reviewers

All the criteria of the [course rubric](https://github.com/DataTalksClub/stock-markets-analytics-zoomcamp/blob/main/projects/README.md), with what this project does for each. The end-to-end run is [`notebooks/00_end_to_end.ipynb`](notebooks/00_end_to_end.ipynb).

| Criterion | Status | Where |
|---|---|---|
| **1. Problem description** | | |
| Problem described briefly | Implemented | [Problem](#problem) |
| Problem described with context, end goal and how the solution is used | Implemented | [Problem](#problem), [App](#app) |
| New problem definition | Implemented | Crypto (BTC and ETH), daily UTC candles, 7-day horizon, weekly deposits: [Problem](#problem) |
| Clear description of each step, findings and how to reproduce | Implemented | The sections below, [Usage](#usage), the stage notebooks in `notebooks/stages/` |
| **2. Data sources** | | |
| Data sources and features from the lectures | Implemented | Yahoo Finance (`src/crypto_regime_copilot/ingestion/yahoo.py`); growth, volatility, moving averages, RSI and calendar in [Features](#features-v2) |
| 20+ new features with their description | Implemented | [Features](#features-v2): 19 features beyond the growth, volatility, moving average, RSI and calendar sets (the 12 window features, drawdown, max drawdown, volatility ratio, volume z-score, volume change, the other asset's growth and the asset flag), plus the 4 rule flags |
| New data source (not YFinance or FRED) | Not implemented | Only Yahoo Finance |
| Large dataset with more than 1 million records | Not implemented | 6,536 daily rows (2 assets since 2018) |
| **3. Data transformations and EDA** | | |
| Data combined into one data frame, feature sets defined | Implemented | `build_dataset` in `src/crypto_regime_copilot/models/dataset.py` stacks both assets; `TO_PREDICT`, `NUMERIC`, `DUMMIES` and `OTHER` in [Features](#features-v2) and section 5 of the end-to-end notebook |
| At least 5 new features from transformations | Implemented | Window statistics, distance to the moving averages, volatility ratio, log volume change, the target binned into down/neutral/up at the train tertiles, one-hot calendar |
| Exploratory data analysis | Implemented | `notebooks/stages/06_model_backtest.ipynb`: the target by split, the correlation of the features with the next 7-day return, market states with PCA and KMeans; `notebooks/experiments/` |
| **4. Modeling** | | |
| One model from the lectures (decision tree, random forest) | Implemented | Random forest in `src/crypto_regime_copilot/models/classifiers.py` |
| More than one model generates predictions | Implemented | 4 manual rules, 2 logistic regressions and a random forest: [Models](#models) |
| Custom decision rules | Implemented | Rules pred1 to pred4 in `src/crypto_regime_copilot/models/rules.py`; the RSI threshold is chosen on the train by its precision of "up" |
| Hyperparameter tuning | Implemented | `C` of the logistic regression and the depth of the trees, chosen on the validation: [Models](#models) |
| New models | Implemented | Logistic regression, binary and multiclass |
| **5. Trading simulation** | | |
| Vector simulation of at least one strategy | Implemented | `backtest` in `src/crypto_regime_copilot/backtest/strategy.py` |
| Two or more strategies | Implemented | The model, the 4 rules, the other classifiers and buy-and-hold, each with its own signal (`evaluate_candidates` in `src/crypto_regime_copilot/models/training.py`) |
| Exact simulation with reinvestment of gains | Implemented | `simulate_contributions` in `src/crypto_regime_copilot/backtest/contributions.py` goes day by day: gains stay in the portfolio and all the cash is invested when the signal is on |
| Profitability against a benchmark: CAGR, Sharpe, max drawdown | Implemented | [Strategy](#strategy) |
| Advanced features: risk management, entry and exit timing, sizing | Not implemented | The only protection is leaving to cash when P(up) is below 0.5; no stop loss, position sizing or portfolio optimization |
| New strategy | Partial | Weekly deposits that wait in cash until the model's signal, a variant of DCA ([Strategy](#strategy)); no long-short or market-condition filter |
| Better CAGR than a realistic benchmark | Partial | In the test, the model's CAGR beats buy-and-hold of the same asset on both assets, but not in the 2023 validation, and 6% of the moved signals do as well ([Strategy](#strategy)) |
| Deep exploratory analysis of the predictions | Partial | By asset and by period, market states, the moved-signal test and ideas in [Limitations](#limitations); wrong predictions are not studied one by one |
| **6. Automation** | | |
| Notebooks exported to scripts, one notebook runs the workflow | Implemented | `src/`, `scripts/` and [`notebooks/00_end_to_end.ipynb`](notebooks/00_end_to_end.ipynb): download, transform, predict, simulate, latest signals and action |
| Dependencies managed | Implemented | `pyproject.toml`, `uv.lock`, [Setup](#setup) |
| Re-run by a cron job | Not implemented | The scripts are run by hand; see [Next steps](#next-steps) |
| Two regimes: data on disk or a new download | Implemented | `DOWNLOAD` flag of the end-to-end notebook; `load_db.py` reads the latest snapshot on disk; the app has a demo mode with recorded answers |
| Incremental loading with storage outside GitHub | Partial | PostgreSQL with idempotent upserts, and `build_kb.py` rewrites only changed chunks; but each snapshot downloads the full history again |
| **7. Bonus** | | |
| Code well designed and commented in modules | Implemented | `src/crypto_regime_copilot/` with docstrings; `tests/` with 173 tests |
| Orders through a broker's API | Not implemented | |
| Monitoring of models, results or trades | Partial | The app shows the latest signal and every tool call, and the MLflow UI shows the training runs; no monitoring of trades or results over time |
| Containerization | Partial | PostgreSQL with pgvector in `docker-compose.yml`; the app runs outside Docker |
| Cloud deployment | Not implemented | |

## Pipeline

```
Yahoo Finance ──ingest_data.py──▶ data/raw/yahoo/<snapshot_id>/*.parquet ──load_db.py──▶ PostgreSQL
kb/*/*.md ──build_kb.py──▶ PostgreSQL (kb_chunks)
PostgreSQL (prices) ──train_model.py──▶ MLflow registry (mlruns/)
PostgreSQL + MLflow registry ──▶ agent tools ──▶ LLM ──▶ app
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

The notebook [`notebooks/00_end_to_end.ipynb`](notebooks/00_end_to_end.ipynb) runs every step in order, from the download to the agent, calling only the functions of `src/` and the scripts. Flags at the top choose between a new download or the latest snapshot on disk, and between training again or reading the registered model.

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

`OPENAI_API_KEY` and `LLM_MODEL` (for example `gpt-5.4-mini`) are only needed to ask new questions, in the RAG or with the agent. Without a key, the [app](#app) opens with recorded answers.

> **Note:** the credentials in `.env` are applied only when the database volume is first created. Changing them later requires recreating the volume with `docker compose down -v`, which deletes the stored data.

## Usage

```bash
uv run python scripts/ingest_data.py   # new snapshot in data/raw/yahoo
uv run python scripts/load_db.py       # load the latest snapshot into PostgreSQL
uv run python scripts/build_kb.py      # embed the kb/ notes into PostgreSQL
uv run python scripts/evaluate_retrieval.py   # hit rate and MRR of each search method
uv run python scripts/train_model.py   # log the candidates and save the final model with MLflow
uv run python -m crypto_regime_copilot.app   # open the chat at http://localhost:7860
uv run python scripts/evaluate_agent.py   # ask the evaluation questions to the agent (about US$ 0.10)
uv run python scripts/record_demo.py   # record the answers of the demo mode again (about US$ 0.22)
```

The first run of `build_kb.py` downloads the embedding model (about 90 MB) to the Hugging Face cache in your home folder, outside the repository. PyTorch is installed from its CPU-only index, which avoids the CUDA libraries of the default Linux build.

Or run the whole workflow in one notebook, with the database up: open `notebooks/00_end_to_end.ipynb` and run all cells (about 30 seconds with the default flags).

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
| `kb_chunks` | `chunk_id` | One chunk per note section: text, metadata, 384-dimension embedding and a generated `tsvector` for text search. `indicator_version` references `indicator_versions` and is `NULL` for planned indicators, model features and concept notes |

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
kb/indicators/   one note per indicator: implemented (v1, stored), model_feature (not stored) or planned
kb/concepts/     conventions (closed UTC days, warm-up NULLs, versions), annualization, momentum rules, and the regime model: its data, its limitations and its strategy
kb/eval/         questions for the evaluation of the retrieval and of the agent
```

Each indicator note has YAML front matter (indicator, status, version, window, unit) and the same four sections: *What it measures*, *How it is computed in this project*, *How to read it in crypto* and *Pitfalls*. Tests check that the front matter matches the code and that every computed indicator has a note.

**Chunks.** Each `##` section of a note is one chunk, with the id `<note>:<section slug>`, for example `drawdown_30d:pitfalls`. The ids do not depend on the order of the sections, so inserting a section does not change the others. The 68 current chunks have at most 200 tokens, below the 256-token limit of the model.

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

**Evaluation.** `kb/eval/retrieval_questions.csv` holds 24 questions, each mapped to the chunk that should answer it, plus one question outside the knowledge base, which is excluded from the metrics. `evaluate()` takes any function from a question to a ranked list of chunk ids, so every method is measured in the same way. Results with `k = 5`:

<!-- source: scripts/evaluate_retrieval.py, run on 2026-12-13 -->
| Method | Hit rate@5 | MRR |
|---|---|---|
| Vector | 1.000 | 0.845 |
| Text | 0.958 | 0.802 |
| Hybrid | 1.000 | 0.868 |

Vector and hybrid search always find the expected chunk in the top 5; text search misses one. Vector search usually finds the right note but sometimes ranks a sibling section first. Text search does better when the question repeats words of the chunk or of its section title. Hybrid search improves five questions and worsens two.

**Decision:** vector search is the default, because the hybrid search runs two queries for a gain too small to trust with 24 questions, and the chunk is in the top 5 either way. The other two methods stay in the code so that the comparison can be repeated as the knowledge base grows.

## Retrieval-augmented answers

`RAGPgVector` (`src/crypto_regime_copilot/rag/`) answers a question about one asset with two sources in the same prompt:
- **What the indicators mean:** the 5 chunks closest to the question, from `vector_search`. Indicators without a stored value are not filtered out: their chunks are labeled, for example `model_feature - computed for the regime model, not stored: no value available`, so the LLM can explain them without giving a value.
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
- never give a value for a planned indicator or a model feature;
- take every number from the indicator values, with its date, and never estimate or calculate new ones;
- treat the values as valid only for their date, and never replace a missing value with another indicator;
- end with a note that the answer is not investment advice.

An answer for BTC on 2026-12-12, from section 4 of the end-to-end notebook:

> For BTC on **2026-12-12**, the **30-day drawdown** is **-30.25%** and the **30-day volatility** is **4.40% (daily, not annualized)**. A drawdown that deep means BTC is well below its recent 30-day high, and with this level of volatility it fits a stressed market profile rather than a calm one [drawdown_30d:how-to-read-it-in-crypto] [volatility_30d:how-to-read-it-in-crypto].

With `gpt-5.4-mini`, the four questions of `notebooks/stages/05_rag.ipynb` used between 1,121 and 1,207 input tokens and cost between US$ 0.0016 and US$ 0.0020 each (run on 2026-12-13).

The pipeline is fixed: every question retrieves both sources, even a purely conceptual one, and the asset is passed explicitly. Deciding what to retrieve is the job of the [agent](#agent).

## Regime model and backtest

Two separate things are built here:
- **The model** answers "will the next 7 days be an *up* week?". Its output is P(up), a number between 0 and 1.
- **The strategy** answers "what do I do with my money, given that answer?". It decides when to hold the asset and when to stay in cash.

They are measured apart, because a strategy can make money with a weak model. The notebook `notebooks/stages/06_model_backtest.ipynb` tells the full story with plots.

**In short:** the model has a small edge on BTC and almost none on ETH. In the test period, the strategy ended with a profit while buying every week without selling lost money, but a simple momentum rule did better on ETH.

All the numbers of this section come from the data up to 2026-12-12, regenerated on 2026-12-13 with `notebooks/stages/06_model_backtest.ipynb` and the end-to-end notebook.

### Target and split

**Target.** The return of the next 7 days is cut into three regimes: down, neutral and up. The two cut-offs split the train days of each asset into three equal parts, and are then frozen. An "up" week is a gain above 3.5% for BTC and above 5.5% for ETH.

**Split.** Fixed dates, shared by both assets and never shuffled. Each period is a different market.
- **Train** (2018-07-19 to 2022-12-24): full bull and bear markets.
- **Validation** (2023): mostly a recovery.
- **Test** (2024-01-01 to 2026-12-05): an uptrend followed by a downtrend. The last 7 days, whose next week is not known yet, have no label and are only predicted.

**Days left out.** The 7 days before each boundary are removed, because their outcome happens inside the next period. The first 199 days of each asset are dropped, because the 200-day moving average does not exist yet.

### Features (v2)

All features look only at the past. They are computed in memory and are not stored in the database. In the vocabulary of the course, the columns of the dataset form four sets (printed in section 5 of `notebooks/00_end_to_end.ipynb`):

- **`TO_PREDICT`** (2): `return_future_7d` and `regime_future_7d`, the regime cut from it. The binary model learns `regime_future_7d == "up"`.
- **`NUMERIC`** (34): the 18 base features, the 4 rule flags and the 12 window features of the table below (`FINAL_FEATURES` in `models/classifiers.py`).
- **`DUMMIES`** (2 sets): `weekday` and `month`, one-hot encoded inside the model pipeline into 19 columns. With them, the model reads 53 inputs.
- **`OTHER`** (5): `date`, `close`, `volume`, `asset` and `split`, which are not inputs.

<!-- source: features/model.py, models/rules.py, models/classifiers.py; counts printed by notebooks/00_end_to_end.ipynb on 2026-12-13 -->
| Feature | Description |
|---|---|
| `growth_1d`, `growth_7d`, `growth_30d`, `growth_90d`, `growth_180d` | close divided by the close that many days before |
| `volatility_7d`, `volatility_30d`, `volatility_90d` | standard deviation of the daily returns |
| `volatility_ratio_7d_30d` | recent volatility compared with the monthly one |
| `drawdown_30d` | distance from the 30-day high |
| `max_drawdown_90d` | worst fall from a peak inside the last 90 days |
| `close_to_sma50`, `close_to_sma200` | distance from the 50-day and 200-day moving averages |
| `rsi_14` | relative strength index: recent gains compared with recent losses |
| `volume_zscore_30d`, `ln_volume_change_7d` | how unusual the volume is, and its change in a week |
| `other_growth_7d`, `is_eth` | growth of the other asset on the same day, and which asset it is |
| `win14_*`, `win30_*` (12 features) | shape of the last 14 and 30 days: `skew`, `kurt`, `autocorr1`, `up_fraction` (days that closed up), `trend_slope` and `trend_r2` (how steep and how straight the trend is) |
| `pred1` to `pred4` | the manual rules below, as 0 or 1 |
| `weekday`, `month` | calendar, one-hot encoded |

### Market states

Before predicting, two unsupervised methods describe the train days, without seeing the target:
- **PCA** shows that the days differ mainly in trend, and then in volatility.
- **KMeans** on these two directions finds two states: **bull** (an uptrend) and **non-bull** (a downtrend or a sideways market).

In the train, an "up" week came more often after a bull day. In the 2023 validation, the two states were followed by "up" weeks equally often. The states make trend and momentum good candidates to test. They are not an input of the models.

### Models

The candidates go from simple rules to a more flexible model:
- **Manual rules.** The price is above its level 30 days ago (pred1), the same and BTC too (pred2), the price is above its 200-day moving average (pred3), and the RSI is above 60, a threshold chosen on the train (pred4).
- **Multiclass logistic regression.** Predicts down, neutral or up.
- **Binary logistic regression.** Predicts "up" against the rest, with all the features.
- **Random forest.** Same target and features as the binary model.

**Metric.** Models are compared by the AUC: how often an "up" day gets a higher score than another day. 0.5 is a coin flip and 1 is perfect. The F1 of "up" is not enough, because buying every day, with no model, gets the best value.

**Tuning.** More freedom improves the train but, after a point, hurts the validation. The effect is much stronger in the random forest, which memorizes the train:

![AUC of each setting on the train and on the validation](docs/images/tuning.png)

<!-- source: evaluate_candidates on the validation and the test, run on 2026-12-13 -->
**Result.** The binary logistic regression is the chosen model. On the validation it has the best mean AUC of the two assets (0.57), and also the best precision and macro-F1. In the test, its AUC is 0.56 on BTC and 0.51 on ETH.

### Strategy

1. Every 7 days, 100 dollars enter the portfolio of each asset.
2. At the close of each day, if P(up) is at least 0.5, all the cash buys the asset.
3. If P(up) is below 0.5, everything is sold and waits in cash, together with the new deposits.
4. Each purchase or sale costs 0.1%.

The baseline is DCA (dollar-cost averaging): the same deposits, buying at once and never selling.

<!-- source: evaluate_contributions on the validation and the test, run on 2026-12-13 -->
In the 2023 validation, the model's strategy made a profit, but less than DCA. In the test, it ended 9% above the deposits on BTC and 17% above on ETH, while DCA ended 43% and 49% below. The comparison depends on the last days: BTC fell 23% on December 3 and 4, 2026, when the strategy was in cash, and on those two days the loss of DCA went from 22% to 40% of the deposits. The strategy bought BTC at the close of December 4, and BTC fell another 5% the next day.

![Portfolio value in the test period](docs/images/portfolio_test.png)

CAGR, Sharpe ratio and max drawdown follow the same signals in the test with a single amount from the first day, because new deposits would look like returns. Without new deposits, DCA becomes buy-and-hold.

<!-- source: evaluate_signals on the test (2024-01-01 to 2026-12-05), run on 2026-12-13 -->
| Test | CAGR, BTC | CAGR, ETH | Sharpe, BTC | Sharpe, ETH | Max drawdown, BTC | Max drawdown, ETH |
|---|---|---|---|---|---|---|
| **Binary model** | **+18%** | +7% | **0.70** | 0.36 | **−27%** | −43% |
| pred1 (momentum) | +7% | **+32%** | 0.37 | **0.84** | −36% | **−42%** |
| Buy-and-hold | −1% | −18% | 0.22 | 0.05 | −66% | −73% |

**Reading.**
- In the test, staying in cash during the downtrends protected the deposits. In the 2023 recovery, the strategy earned less than DCA.
- On ETH, the simple momentum rule does better than the model.
- **Luck is not ruled out.** When the model's signal is moved to other dates, 6% of the moved signals on BTC and 6% on ETH do as well as the real one.

### Training and model registry

`scripts/train_model.py` records everything with [MLflow](https://mlflow.org/), in the local folder `mlruns/` (not in git). The notebook `notebooks/stages/07_training_registry.ipynb` shows each step:
- **Candidates.** One run per candidate, with its settings and its metrics on the validation and on the test.
- **Final model.** The binary logistic regression is fitted again on every day whose next 7 days are known, the test included, so that it learns from the latest years. The metrics above therefore describe the method, not this exact model.
- **Registry.** Two versions of `regime_up_7d` are saved, each with its cut-offs, its RSI rule, the date of its last example (`last_example_date`) and the day all its labels were known (`labels_known_until`, 7 days later). The alias `champion` is the final model. The alias `evaluated` is the model exactly as it was tested, fitted only until the end of 2023.

<!-- source: MLflow registry, read by notebooks/00_end_to_end.ipynb on 2026-12-13 -->
| Alias | Version | Last example | Labels known until |
|---|---|---|---|
| `champion` | 8 | 2026-12-05 | 2026-12-12 |
| `evaluated` | 7 | 2023-12-24 | 2023-12-31 |

**Which model answers for a date.** A model can predict day D only if all its labels were known on D (`labels_known_until <= D`), so a past date never gets a model that did not exist yet. The champion is preferred, then the evaluated model. Before 2023-12-31 no model qualifies, and the prediction says so instead of using a model from the future. The same rule applies to the test results: they are shown only from 2026-12-12, the day the last test week was known; before that, the tool says they were not known on that date.

To see the runs in the browser, at http://localhost:5000:

```bash
MLFLOW_DISABLE_TELEMETRY=true uv run mlflow ui --backend-store-uri sqlite:///mlruns/mlflow.db
```

## Agent

```
question ──▶ LLM ──▶ tool call ──▶ contract (Pydantic) ──▶ tool ──▶ result ──▶ LLM ──▶ ... ──▶ answer
```

The RAG above is fixed. The agent (`src/crypto_regime_copilot/agent/`) decides, for each question, which sources to consult, for which asset and for which date. It is a plain loop over the OpenAI Responses API, with no agent framework, and at most 6 tool calls per question. The notebook `notebooks/stages/08_agent.ipynb` shows it step by step.

| Tool | What it returns |
|---|---|
| `search_kb` | The 5 notes closest to a query |
| `get_indicators` | The stored indicators of an asset on a date |
| `get_prediction` | P(up), the signal, the model version used, and the test results of the model against its two baselines |
| `get_historical_analogs` | The 30 past days most similar in return, volatility and drawdown, the share of down, neutral and up weeks after them compared with all days, and a reading: leans up, leans down or mixed |

**Typed contracts.** The LLM can write wrong arguments, so each tool has a Pydantic class that says what is accepted. A broken contract does not stop the program: the error goes back to the LLM as a result, and it can correct itself. Every result has a status: `success`, `no_data`, `invalid_arguments`, `unknown_tool` or `external_error`.

**No look at the future.** Each session has its own analysis date, so a past day can be studied with only what was known then. The limit is applied in code, inside the tools: if the LLM asks for a later date, it receives the data of the analysis date. The model and its test results follow the [availability rule](#training-and-model-registry): a past date gets the model that existed then, or an explicit "not available".

**Conclusions come from code.** Whether the model beat a baseline, the direction of the momentum and the reading of the similar days are decided in the tools and reach the LLM as text. When the LLM had to compare the numbers, it sometimes contradicted itself. The reading of the similar days is symmetric: they *lean up* when the share of up weeks is at least 10 percentage points above that of all days and the share of down weeks is not above it; *lean down* is the mirror; anything else is *mixed*.

**Default asset.** The asset selected in the app goes with the question. A question that names no asset uses it; a question that names the other asset uses that one.

**Numbered citations.** The LLM cites the notes by their `chunk_id`. The code turns each one into `[1]`, `[2]`... in order of appearance and adds a folded *Sources* list to the message, with the note, the section and the start of the chunk, taken from the `search_kb` results of that answer. A citation of a chunk that was not retrieved is removed from the text and counts as a failure in the evaluation. The `chunk_id`s stay in the call log.

**Grounded analysis.** A fixed question that must use the four tools. It has five sections: the LLM writes the first three (current indicators, historical precedent, model), and the code writes the last two. The *Evidence summary* has three sentences, one per source: the momentum, the historical outcomes and the model signal. They are not combined into a forecast. The *Disclaimer* is fixed. If a tool was not called, the analysis is refused.

**Evaluation.** `kb/eval/agent_questions.csv` holds 12 questions, asked to the real agent and checked in code, with no second LLM as a judge. Besides the tools, citations and numbers, the checks cover the analysis date, the [availability rule](#training-and-model-registry) (no model or test result from after the date), the summary cards (every value is a value of a tool, unchanged), the default asset and a "mixed" reading of the similar days. In 2 rounds with `gpt-5.4-mini` on 2026-12-13, 22 of the 24 answers passed every check:

<!-- source: scripts/evaluate_agent.py, two rounds on 2026-12-13 (data/agent_eval/, not in git) -->
| Check | Passed |
|---|---|
| Called the expected tools and no forbidden one | 24 of 24 |
| Cites only notes that were retrieved, each `[n]` with its source | 24 of 24 |
| Every percentage comes from a tool | 24 of 24 |
| No data after the analysis date | 24 of 24 |
| No model or test result that did not exist on the date | 24 of 24 |
| The cards show the values of the tools | 24 of 24 |
| Finished within the budget of calls | 24 of 24 |
| Says what the question requires | 22 of 24 |

Both misses were in the first round. One answer in English ended with the Portuguese closing sentence. The other said that the project does not store the maximum drawdown, but did not say that `max_drawdown_90d` is a feature of the model, as the question requires. The numbered citations were added between the two rounds. A round costs about US$ 0.10: about one cent for a typical question and two cents for a grounded analysis.

### Reproducing the agent

- **Without a key,** `--demo` replays answers of the real agent recorded in `demo/recorded_answers.json`, with their tool calls. Nothing is sent to an LLM.
- **With `OPENAI_API_KEY`,** the app runs live, and `scripts/evaluate_agent.py` checks the tool calls and the numbers of each answer.
- **The text of an LLM is not deterministic.** What can be reproduced are the tool calls and the numbers, not the wording.

## App

```bash
uv run python -m crypto_regime_copilot.app          # http://localhost:7860
uv run python -m crypto_regime_copilot.app --demo   # recorded answers, even with a key
```

- **With `OPENAI_API_KEY`,** the chat talks to the real agent. It needs the database and the registered models (see [Usage](#usage)).
- **Without a key,** the app opens in demo mode, with answers of the real agent recorded in `demo/recorded_answers.json`. It needs neither the database nor the models.

**Controls.** The *Analysis date* sets the day of the session; changing it starts a new conversation. Below it, *Latest available candle* shows the last closed day in the data: daily candles close at 00:00 UTC; today's candle is still open, so the latest available candle is yesterday's. The *Asset* is the default for questions that name none, and the *Language* is the language of the grounded analysis.

**Panel.** The panel on the right shows how the answer was built:
- **Summary cards,** one per source consulted: recent momentum (returns and drawdown), the model signal (P(up), hold or cash, horizon) and the historical outcomes (share of down, neutral and up weeks after the similar days, against all days). Each card says where its numbers come from, for example the model version, and every value is copied from a tool result.
- **Evidence summary** of a grounded analysis, and the tools and notes consulted.
- **Tool calls, tokens and cost,** folded: every call with its arguments and its result.

The tab "Tools explorer" calls a tool without the LLM, to see the contracts at work, and needs the database.

## Limitations

- **Only closed UTC days.** Daily candles close at 00:00 UTC; today's candle is still open, so the latest available candle is yesterday's. Data collected on 2026-12-13 therefore ends on 2026-12-12.
- **Manual collection.** Snapshots are only created when `ingest_data.py` is run.
- **Single source.** All prices come from Yahoo Finance, through [yfinance](https://github.com/ranaroussi/yfinance), with no cross-check against another source.
- **Small, optimistic evaluation.** The questions of both evaluations were written by the author of the notes, knowing their wording. The rules of the agent were also adjusted after reading its answers to them. They are enough to compare methods, not to estimate how well real questions will be answered.
- **No relevance threshold.** Searches always return k chunks, even for questions outside the knowledge base. In the evaluation, the out-of-scope question had a top similarity of 0.40, against at least 0.43 for the others, and 24 questions are too few to set a cut-off.
- **The checks have blind spots.** They find an invented percentage or citation, but not a sentence that explains a correct number badly. Whether a cited note really supports the sentence it follows is not checked either. The answers also change from one run to another.
- **The "mixed" threshold is a choice.** The similar days lean up or down only with a difference of at least 10 percentage points. Another threshold would change some readings.
- **The language can slip.** The rules ask for one language per answer, but an answer in English sometimes ends with the closing sentence in Portuguese.
- **The agent depends on its descriptions.** Which tool is called follows from the text that describes it. Another LLM may need other descriptions, and only OpenAI models were tried.
- **Few independent precedents.** Neighbouring days of the same episode count as separate analogs, so 30 similar days may come from a handful of episodes.
- **The demo is fixed.** Its answers do not follow new data until `record_demo.py` is run again.
- **Weak signal.** Daily prices and volumes say little about the next week, and more flexible models did no better on average. News, macroeconomic and on-chain data are not used.
- **Few markets.** The history starts in 2018, and the test covers about three years. This is too little to trust small differences between strategies.
- **The test is not a clean one.** It was opened more than once during the exploration, before the weekly deposits were designed. Only new data can confirm the results.
- **Simplified trading.** Trades are assumed to happen at the closing price that generates the signal. Taxes and slippage are not included, and the Sharpe ratio subtracts no risk-free rate.
- **Model features are not stored.** The v2 features are computed in memory from the prices, so the assistant can explain them but cannot report their values.

## Next steps

- **Reproducibility of the agent.** Keep the tool calls of each evaluation round as fixtures, so that a change to the tools can be tested against them without the LLM.
- **Daily scheduling.** Run ingestion and load shortly after the UTC day closes, around 00:05 UTC, and then the predictions. This could use cron, or an ingestion service in Docker Compose.
- **App in Docker Compose.** Start the database and the app with a single command, with the demo mode as the default.
- **Specialist agents.** Split the work between agents for the notes, the market and the model, with a router that chooses among them, for example with LangGraph.
- **MCP server.** Offer the same tools to other assistants.
- **LLM judge.** Evaluate the quality of the explanations, which the checks in code cannot see.

## Project structure

```
configs/assets.yaml        assets, start date and interval
kb/                        knowledge base notes and evaluation questions
scripts/                   ingest_data.py, load_db.py, build_kb.py, evaluate_retrieval.py, train_model.py,
                           evaluate_agent.py, record_demo.py
src/crypto_regime_copilot/
├── ingestion/             Yahoo Finance client
├── data/                  OHLCV normalization, validation, partial-day cut
├── features/              indicators (v1, stored) and model features (v2)
├── db/                    engine, schema and load functions
├── kb/                    notes, embeddings, search and evaluation
├── market/                queries on the market tables
├── models/                dataset (target, split), market states, rules, classifiers, evaluation, training, prediction
├── backtest/              strategy, weekly deposits and metrics
├── rag/                   RAG pipeline, context formatting and LLM rules
├── agent/                 tools, loop, LLM rules, similar days, grounded analysis, citations and evaluation
└── app/                   Gradio chat, demo mode, summary cards and the panel of tool calls
demo/                      recorded answers of the demo mode
docs/images/               images used in this README
notebooks/00_end_to_end.ipynb   the whole workflow in one notebook
notebooks/stages/          notebooks for each pipeline stage
notebooks/experiments/     side experiments of each stage
tests/                     pytest suite
docker-compose.yml         PostgreSQL + pgvector
```
