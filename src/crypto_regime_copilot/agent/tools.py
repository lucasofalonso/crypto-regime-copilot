"""
Typed tools of the agent: contracts, handlers and the function that runs a call.

Same structure as a single-file notebook agent: each tool has a Pydantic
contract (what the LLM may send), a handler (what is done) and a description
(when the LLM should use it). TOOLS, the list sent to the API, comes from them.
"""

import json
import logging
from datetime import date
from typing import Any, Literal

import pandas as pd
from mlflow.exceptions import MlflowException
from pydantic import BaseModel, ConfigDict, Field, ValidationError, field_validator
from sqlalchemy.exc import SQLAlchemyError

from crypto_regime_copilot.agent.analogs import LEAN_THRESHOLD, compute_analogs, read_precedent
from crypto_regime_copilot.agent.context import AgentContext, cap_date
from crypto_regime_copilot.features.market import INDICATOR_COLUMNS
from crypto_regime_copilot.kb.search import vector_search
from crypto_regime_copilot.market.queries import get_indicator_history, get_latest_indicators
from crypto_regime_copilot.models.dataset import HORIZON_DAYS, REGIMES, VALIDATION_END
from crypto_regime_copilot.models.predict import predict_latest
from crypto_regime_copilot.models.training import MODEL_NAME
from crypto_regime_copilot.rag.context import STATUS_TEXTS, format_indicator

logger = logging.getLogger(__name__)

Asset = Literal["BTC-USD", "ETH-USD"]

P_UP_CAVEAT = (
    "P(up) ranks days against a 0.5 threshold; it is not a calibrated probability. "
    "Daily prices say little about the next week."
)
ANALOGS_CAVEAT = (
    "Analogs share recent indicator values, not causes. "
    "Few independent episodes: neighbouring days of the same episode are counted separately."
)


# Contracts: what the LLM is allowed to send


class SearchKbArgs(BaseModel):
    model_config = ConfigDict(extra="forbid", strict=True)

    query: str = Field(min_length=1, description="What to look for, in English: the notes are in English.")


class GetIndicatorsArgs(BaseModel):
    model_config = ConfigDict(extra="forbid", strict=True)

    asset: Asset = Field(description="Ticker of the asset.")
    # No default: in OpenAI's strict mode every field is required, so "optional" means null
    as_of: str | None = Field(
        pattern=r"^\d{4}-\d{2}-\d{2}$",
        description="Date as YYYY-MM-DD. Use null for the session date (today).",
    )

    @field_validator("as_of")
    @classmethod
    def check_real_date(cls, value: str | None) -> str | None:
        """The pattern accepts 2025-02-30; the calendar does not."""
        if value is not None:
            date.fromisoformat(value)
        return value


class GetPredictionArgs(GetIndicatorsArgs):
    pass


class HistoricalAnalogsArgs(GetIndicatorsArgs):
    pass


# Handlers: what each tool does. All numbers leave already formatted, so the LLM only copies them


def format_percent(value: float) -> str:
    return f"{value:.2%}"


def no_data(asset: str, as_of: str | None, as_of_used: date, message: str) -> dict[str, Any]:
    return {
        "status": "no_data",
        "asset": asset,
        "as_of_requested": as_of,
        "as_of_used": as_of_used.isoformat(),
        "message": message,
    }


def search_kb(context: AgentContext, query: str) -> dict[str, Any]:
    """Find the 5 notes closest to the query, with the meaning of each status spelled out."""
    chunks = vector_search(context.engine, context.embedder, query, k=5)

    return {
        "status": "success",
        "chunks": [
            {
                "chunk_id": chunk["chunk_id"],
                # For the list of sources under the answer
                "source": chunk["source"],
                "section": chunk["section"],
                "status": STATUS_TEXTS.get(chunk["status"], chunk["status"]),
                "text": chunk["text"],
                "similarity": round(float(chunk["similarity"]), 2),
            }
            for chunk in chunks
        ],
    }


def describe_momentum(return_30d: float | None) -> str:
    """Name the direction of the last 30 days."""
    if return_30d is None:
        return "not available"

    return "positive" if return_30d > 0 else "negative"


def get_indicators(context: AgentContext, asset: str, as_of: str | None) -> dict[str, Any]:
    """Read the stored indicators of the latest closed day up to the allowed date."""
    as_of_used = cap_date(as_of, context.as_of_cap)
    row = get_latest_indicators(context.engine, asset, as_of_used)
    if row is None:
        return no_data(asset, as_of, as_of_used, "No stored values up to this date: the series starts on 2018-01-01.")


    return {
        "status": "success",
        "asset": asset,
        "date": row["date"].isoformat(),
        "indicator_version": row["indicator_version"],
        # The readings are decided in code, here and in the next tools: when the
        # LLM had to deduce them, it read a "hold" signal as "not up"
        "momentum_30d": describe_momentum(row["return_30d"]),
        "as_of_requested": as_of,
        "as_of_used": as_of_used.isoformat(),
        "values": {name: format_indicator(name, row[name]) for name in INDICATOR_COLUMNS},
    }


def compare_strategies(asset: str, baseline: str, model_sharpe: float, baseline_sharpe: float) -> str:
    """Say in words which strategy had the better return for its risk in the test."""
    result = "did better than" if model_sharpe > baseline_sharpe else "did NOT do better than"

    return f"On {asset}, the model {result} {baseline} (Sharpe {model_sharpe:.2f} against {baseline_sharpe:.2f})."


def summarize_evaluation(context: AgentContext, asset: str, as_of: date) -> dict[str, Any]:
    """
    Collect the test results of the model and its two baselines from MLflow.

    The results are given only if they were known on as_of: the label of the
    last test day needs the 7 days after it. In an earlier session they would
    be results from the future, so no number is given at all.

    The verdicts compare the numbers here, in code, and arrive as sentences.
    With only the numbers, the LLM contradicted itself when comparing them and
    left out the baseline that beat the model.
    """
    champion = context.models.champion_metadata
    test_end = champion["last_example_date"]
    if as_of < date.fromisoformat(champion["labels_known_until"]):
        return {
            "status": "not_available_on_date",
            "message": f"The test results end on {test_end}; they were not known on {as_of}.",
        }

    suffix = asset.split("-")[0].lower()
    metrics = context.candidate_metrics
    # The baseline that always buys is buy-and-hold when a single amount is invested
    names = {"model": "logreg_binary", "buy_and_hold": "always_buy", "momentum_rule_pred1": "pred1_manual_momentum_30d"}
    sharpe = {label: metrics[name][f"test_sharpe_{suffix}"] for label, name in names.items()}

    return {
        "status": "available",
        "test_period": f"{(VALIDATION_END + pd.Timedelta(days=1)).date()} to {test_end}",
        "test_auc": {
            label: f"{metrics[name][f'test_auc_{suffix}']:.2f}" for label, name in names.items() if label != "buy_and_hold"
        },
        "strategies": {
            label: {
                "cagr": format_percent(metrics[name][f"test_cagr_{suffix}"]),
                "sharpe": f"{sharpe[label]:.2f}",
                "max_drawdown": format_percent(metrics[name][f"test_max_drawdown_{suffix}"]),
            }
            for label, name in names.items()
        },
        "verdicts": [
            compare_strategies(asset, "buy-and-hold", sharpe["model"], sharpe["buy_and_hold"]),
            compare_strategies(asset, "the momentum rule pred1", sharpe["model"], sharpe["momentum_rule_pred1"]),
        ],
    }


def get_prediction(context: AgentContext, asset: str, as_of: str | None) -> dict[str, Any]:
    """Predict the week after the allowed date, together with how good the model was, if known then."""
    as_of_used = cap_date(as_of, context.as_of_cap)
    prediction = predict_latest(context.prices, asset, context.models, as_of=pd.Timestamp(as_of_used))
    if prediction is None:
        return no_data(
            asset, as_of, as_of_used, "No prediction: the features need 200 days of history, from 2018-01-01 on."
        )
    if not prediction["available"]:
        return no_data(
            asset,
            as_of,
            as_of_used,
            f"No model trained only on data known on {prediction['date']}: the earliest available model needs "
            f"labels until {prediction['needs_labels_until']}.",
        )

    return {
        "status": "success",
        "asset": asset,
        "date": prediction["date"].isoformat(),
        "as_of_requested": as_of,
        "as_of_used": as_of_used.isoformat(),
        # Three decimals: with two, 0.496 would read 0.50 next to a "cash" signal
        "p_up": f"{prediction['p_up']:.3f}",
        "signal": "hold" if prediction["signal"] else "cash",
        # The caveat about P(up) is part of the meaning: alone in its own field, the LLM sometimes left it out
        "signal_meaning": (
            "The model leans towards an up week." if prediction["signal"]
            else "The model does not lean towards an up week. This is not a forecast of a fall: the week may be neutral."
        ) + " P(up) is not a calibrated probability.",
        "threshold": prediction["threshold"],
        "horizon_days": HORIZON_DAYS,
        "up_cutoff": format_percent(prediction["up_cutoff"]),
        "period": prediction["period"],
        "model": f"models:/{MODEL_NAME}@{prediction['model_alias']} (version {prediction['model_version']})",
        "model_alias": prediction["model_alias"],
        "model_version": prediction["model_version"],
        # Shown so that anyone can check that the model existed on the analysis date
        "model_labels_known_until": prediction["labels_known_until"],
        "evaluation": summarize_evaluation(context, asset, as_of_used),
        "caveat": P_UP_CAVEAT,
    }


def get_historical_analogs(context: AgentContext, asset: str, as_of: str | None) -> dict[str, Any]:
    """Describe what followed the past days most similar to the allowed date."""
    as_of_used = cap_date(as_of, context.as_of_cap)
    closes = context.prices[context.prices["asset"] == asset].set_index("date")["close"]
    cutoffs = tuple(context.models.champion_metadata["tertiles"][asset])
    result = compute_analogs(
        get_indicator_history(context.engine, asset, as_of_used), closes, pd.Timestamp(as_of_used), cutoffs
    )
    if result is None:
        return no_data(asset, as_of, as_of_used, "Not enough history before this date to look for similar days.")

    analogs, base_rate = result["analogs"], result["base_rate"]
    weeks = {
        f"{regime}_weeks": {
            "analogs": format_percent(analogs[regime]),
            "base_rate": format_percent(base_rate[regime]),
            "difference": f"{100 * (analogs[regime] - base_rate[regime]):+.2f} percentage points",
        }
        for regime in REGIMES
    }

    return {
        "status": "success",
        "asset": asset,
        "date": result["date"].date().isoformat(),
        "as_of_requested": as_of,
        "as_of_used": as_of_used.isoformat(),
        "profile": {name: format_indicator(name, value) for name, value in result["profile"].items()},
        "n_analogs": len(result["analog_dates"]),
        "first_analog": result["analog_dates"][0].date().isoformat(),
        "last_analog": result["analog_dates"][-1].date().isoformat(),
        # The analogs against the base rate: the share of weeks after every candidate day
        "next_7_days": weeks,
        "median_7d_return": {
            "analogs": format_percent(analogs["median_return"]),
            "base_rate": format_percent(base_rate["median_return"]),
        },
        "precedent_reading": read_precedent(analogs, base_rate),
        "reading_rule": (
            f"leans up: up weeks at least {LEAN_THRESHOLD:.0%} points above the base rate and down weeks not above it; "
            "leans down: the mirror; otherwise mixed. The threshold is a choice, not validated."
        ),
        "week_definition": f"down: 7-day return below {format_percent(cutoffs[0])}; up: above {format_percent(cutoffs[1])}",
        "caveat": ANALOGS_CAVEAT,
    }


# Registry. The descriptions are prompts: they say when to use a tool and when not to

TOOL_REGISTRY = {
    "search_kb": {
        "args_model": SearchKbArgs,
        "handler": search_kb,
        "description": (
            "Search the project's notes, which explain the indicators, the data conventions, the regime model, its "
            "limitations and the backtested strategy. Use it for any question about what something means, how it is "
            "computed or how to interpret it. It never gives current values: use get_indicators for them."
        ),
    },
    "get_indicators": {
        "args_model": GetIndicatorsArgs,
        "handler": get_indicators,
        "description": (
            "Read the stored indicator values of BTC or ETH on a date: returns over 1, 7 and 30 days, 30-day "
            "volatility, 30-day drawdown and volume z-score. Use it for how an asset is doing. It does not explain "
            "the indicators (use search_kb) and says nothing about the future (use get_prediction)."
        ),
    },
    "get_prediction": {
        "args_model": GetPredictionArgs,
        "handler": get_prediction,
        "description": (
            "Get what the regime model expects for the next 7 days of BTC or ETH, and how good the model was in the "
            "test against buy-and-hold and the momentum rule. It is the only source about the model's expectation and "
            "quality: use it for questions about the future, about the signal, or about whether the model is good. "
            "Do not use it for current indicator values."
        ),
    },
    "get_historical_analogs": {
        "args_model": HistoricalAnalogsArgs,
        "handler": get_historical_analogs,
        "description": (
            "Find the 30 past days most similar to a date, by 30-day return, volatility and drawdown, and what "
            "happened in the 7 days after them, next to the base rate of all days. Use it in analyses and for "
            "questions such as 'has something like this happened before?'. It is a precedent, not a forecast."
        ),
    },
}

TOOLS = [
    {
        "type": "function",
        "name": name,
        "description": spec["description"],
        "parameters": spec["args_model"].model_json_schema(),
        "strict": True,
    }
    for name, spec in TOOL_REGISTRY.items()
]


def execute_tool(name: str, arguments: str, context: AgentContext) -> dict[str, Any]:
    """
    Validate the arguments and run the handler, turning every failure into a result.

    Args:
        name: Name of the tool.
        arguments: Arguments as a JSON string, as the LLM sends them.
        context: Session shared by the tools.

    Returns:
        The handler's result, or a dictionary with the status unknown_tool,
        invalid_arguments or external_error. The LLM reads it and can correct
        itself or explain what failed.
    """
    # The notebook raised an error here. An invented tool name is a mistake of
    # the LLM like any other, so it goes back as an observation
    if name not in TOOL_REGISTRY:
        return {"status": "unknown_tool", "tool": name, "available_tools": list(TOOL_REGISTRY)}

    spec = TOOL_REGISTRY[name]
    try:
        args = spec["args_model"].model_validate_json(arguments)
    except ValidationError as error:
        return {
            "status": "invalid_arguments",
            "errors": [{"field": list(item["loc"]), "message": item["msg"]} for item in error.errors()],
        }

    try:
        return spec["handler"](context, **args.model_dump())
    except SQLAlchemyError:
        # The detail goes to the log: the error text may hold the connection settings
        logger.exception("Database error in %s", name)
        return {"status": "external_error", "tool": name, "message": "The database could not be read."}
    except MlflowException:
        logger.exception("MLflow error in %s", name)
        return {
            "status": "external_error",
            "tool": name,
            "message": "The registered model could not be read: run scripts/train_model.py.",
        }


def make_call(call: Any, context: AgentContext) -> dict[str, str]:
    """
    Run a function_call of the LLM and build the observation to append to the history.

    Args:
        call: Item of response.output with name, call_id and arguments.
        context: Session shared by the tools.

    Returns:
        The function_call_output expected by the Responses API.
    """
    result = execute_tool(call.name, call.arguments, context)

    return {
        "type": "function_call_output",
        "call_id": call.call_id,
        "output": json.dumps(result, ensure_ascii=False, default=str),
    }
