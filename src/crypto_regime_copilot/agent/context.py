from dataclasses import dataclass
from datetime import date

import pandas as pd
from sqlalchemy import Engine

from crypto_regime_copilot.db.engine import get_engine
from crypto_regime_copilot.kb.embeddings import Embedder, get_embedder
from crypto_regime_copilot.models.dataset import load_prices
from crypto_regime_copilot.models.predict import RegisteredModels, load_registered_models
from crypto_regime_copilot.models.training import load_candidate_metrics, set_up_tracking


@dataclass
class AgentContext:
    """
    What the tools need and the LLM never sees as an argument.

    It is created once per session: loading the models and the embedder takes
    seconds, and as_of_cap must be the same for every tool call.
    """

    engine: Engine
    embedder: Embedder
    models: RegisteredModels
    candidate_metrics: dict[str, dict[str, float]]
    prices: pd.DataFrame
    as_of_cap: date


def cap_date(as_of: str | None, as_of_cap: date) -> date:
    """
    Limit a requested date to the "today" of the session.

    This is code and not a rule in the prompt because the LLM could ignore a
    rule and bring the future into the answer.

    Args:
        as_of: Date asked by the LLM, as "YYYY-MM-DD". None means today.
        as_of_cap: The session's "today".

    Returns:
        The earliest of the two dates.
    """
    return as_of_cap if as_of is None else min(date.fromisoformat(as_of), as_of_cap)


def build_agent_context(as_of_cap: date | None = None, base: AgentContext | None = None) -> AgentContext:
    """
    Prepare a session: database, models, prices and the date limit.

    The prices after the limit are thrown away here, so no tool can reach them.

    Args:
        as_of_cap: The session's "today". None means the last day with data.
        base: Earlier context whose engine, embedder and models are reused,
            for example when the interface changes only the date.

    Returns:
        The context shared by the tools, the evaluation and the interface.

    Raises:
        mlflow.exceptions.MlflowException: If no model was registered yet:
            run scripts/train_model.py.
    """
    if base is None:
        set_up_tracking()
        engine, embedder = get_engine(), get_embedder()
        models, candidate_metrics = load_registered_models(), load_candidate_metrics()
    else:
        engine, embedder = base.engine, base.embedder
        models, candidate_metrics = base.models, base.candidate_metrics

    prices = load_prices(engine)
    last_date = prices["date"].max().date()
    as_of_cap = min(as_of_cap or last_date, last_date)

    return AgentContext(
        engine=engine,
        embedder=embedder,
        models=models,
        candidate_metrics=candidate_metrics,
        prices=prices[prices["date"] <= pd.Timestamp(as_of_cap)],
        as_of_cap=as_of_cap,
    )
