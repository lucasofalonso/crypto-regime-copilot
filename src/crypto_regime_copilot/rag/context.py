from typing import Any

from crypto_regime_copilot.features.market import INDICATOR_COLUMNS

# Indicators stored as fractions, shown as percentages
PERCENT_INDICATORS = {"return_1d", "return_7d", "return_30d", "volatility_30d", "drawdown_30d"}

# Without this note, a daily volatility could be compared with annual figures such as the VIX
INDICATOR_NOTES = {"volatility_30d": " (daily, not annualized)"}

# Statuses without a stored value, spelled out: a sentence is harder for the LLM to ignore than a field
STATUS_TEXTS = {
    "planned": "planned - not computed yet by this project",
    "model_feature": "model_feature - computed for the regime model, not stored: no value available",
}

WARM_UP_TEXT = "not available (window warm-up)"
NO_VALUES_TEXT = "No indicator values for this asset and date."


def format_indicator(name: str, value: float | None) -> str:
    """
    Format an indicator value, so that the LLM copies numbers instead of computing them.

    Args:
        name: Indicator column.
        value: Stored value. None (NULL) while the window is not full.

    Returns:
        A percentage with 2 decimals for fractions, 2 decimals otherwise,
        or a warm-up text for None.
    """
    if value is None:
        return WARM_UP_TEXT
    text = f"{value:.2%}" if name in PERCENT_INDICATORS else f"{value:.2f}"
    return text + INDICATOR_NOTES.get(name, "")


def format_chunk(chunk: dict[str, Any]) -> str:
    """
    Format a retrieved chunk under a header with its citable chunk_id and status.

    Statuses without a stored value are spelled out (STATUS_TEXTS). Concept
    notes have no status and get only the id.
    """
    if chunk["status"] is None:
        header = f"[{chunk['chunk_id']}]"
    else:
        header = f"[{chunk['chunk_id']}] (status: {STATUS_TEXTS.get(chunk['status'], chunk['status'])})"
    return f"{header}\n{chunk['text']}"


def format_indicator_values(values: dict[str, Any] | None) -> str:
    """
    Format a row of indicator values under a header with its asset, date and version.

    Args:
        values: Row from get_latest_indicators, or None if there is no row.
    """
    if values is None:
        return f"## Indicator values\n{NO_VALUES_TEXT}"
    header = (
        f"## Indicator values ({values['asset']}, {values['date']}, "
        f"indicator_version {values['indicator_version']})"
    )
    lines = [f"{name}: {format_indicator(name, values[name])}" for name in INDICATOR_COLUMNS]
    return "\n".join([header, *lines])


def build_context(search_results: list[dict[str, Any]], indicator_values: dict[str, Any] | None) -> str:
    """
    Join the two sources of the context: what the indicators mean and what they are worth.

    Args:
        search_results: Chunks from the knowledge base, best first.
        indicator_values: Row from get_latest_indicators, or None.

    Returns:
        A "Knowledge base" section with the chunks and an "Indicator values" section.
    """
    chunks = "\n\n".join(format_chunk(chunk) for chunk in search_results)
    return f"## Knowledge base\n\n{chunks}\n\n{format_indicator_values(indicator_values)}"
