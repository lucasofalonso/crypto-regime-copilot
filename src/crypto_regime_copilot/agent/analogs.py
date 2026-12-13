"""
Historical analogs: past days that looked like a given day, and what came next.

Pure functions, without database or model, so that the rule that matters most
(never use a price after the day being analyzed) can be tested directly.
"""

import numpy as np
import pandas as pd

from crypto_regime_copilot.models.dataset import HORIZON_DAYS, REGIMES


# What a day looks like: direction, size of the oscillations and distance from
# the recent high. The three are stored indicators explained in the knowledge base.
PROFILE_COLUMNS = ["return_30d", "volatility_30d", "drawdown_30d"]

N_ANALOGS = 30

# Smallest difference from the base rate, in share of weeks, that counts as a
# lean. A choice made to keep small differences from reading as a direction:
# it was not validated on data.
LEAN_THRESHOLD = 0.10


def standardize_profiles(profiles: pd.DataFrame) -> pd.DataFrame:
    """
    Put the profile columns on the same scale, so that none dominates the distance.

    Args:
        profiles: Rows up to the analyzed day only. Using the whole series
            would bring the mean and the spread of the future into the past.

    Returns:
        The same rows, each column with mean 0 and standard deviation 1.
    """
    return (profiles - profiles.mean()) / profiles.std()


def find_analogs(profiles: pd.DataFrame, candidates: pd.Index, k: int = N_ANALOGS) -> pd.Index:
    """
    Find the candidate days with the profile closest to that of the last day.

    Args:
        profiles: Profile of each day, the last row being the analyzed day.
        candidates: Days that can be chosen.
        k: Number of analogs.

    Returns:
        Dates of the k nearest candidates by Euclidean distance.
    """
    scaled = standardize_profiles(profiles)
    distance = np.sqrt(((scaled.loc[candidates] - scaled.iloc[-1]) ** 2).sum(axis=1))

    return distance.nsmallest(k).index


def summarize_outcomes(future_returns: pd.Series, cutoffs: tuple[float, float]) -> dict[str, float]:
    """
    Describe what happened in the 7 days after a set of days.

    Args:
        future_returns: 7-day return that followed each day.
        cutoffs: Lower and upper cut-off of the down, neutral and up weeks.

    Returns:
        Share of down, neutral and up weeks, and the median return.
    """
    regimes = pd.cut(future_returns, bins=[-np.inf, *cutoffs, np.inf], labels=REGIMES)
    shares = regimes.value_counts(normalize=True)

    return {**{regime: float(shares[regime]) for regime in REGIMES}, "median_return": float(future_returns.median())}


def read_precedent(analogs: dict[str, float], base_rate: dict[str, float], threshold: float = LEAN_THRESHOLD) -> str:
    """
    Read what followed the analogs, compared with what followed any day.

    The rule is symmetric. Up weeks above the base rate are not enough to call
    a lean: the down weeks must not grow too, or the analogs only had fewer
    neutral weeks. The threshold is a choice, not something validated.

    Args:
        analogs: Shares of down, neutral and up weeks after the analogs.
        base_rate: The same shares after every candidate day.
        threshold: Smallest difference from the base rate that counts.

    Returns:
        "leans up", "leans down" or "mixed".
    """
    up = analogs["up"] - base_rate["up"]
    down = analogs["down"] - base_rate["down"]
    if up >= threshold and down <= 0:
        return "leans up"
    if down >= threshold and up <= 0:
        return "leans down"

    return "mixed"


def compute_analogs(
    indicators: pd.DataFrame,
    closes: pd.Series,
    as_of: pd.Timestamp,
    cutoffs: tuple[float, float],
    k: int = N_ANALOGS,
) -> dict | None:
    """
    Compare what followed the days similar to as_of with what followed any day.

    Only days whose next 7 days had already ended on as_of can be analogs:
    the outcome of a later day was not known yet.

    Args:
        indicators: Stored indicators of one asset, indexed by date.
        closes: Daily closes of the same asset, indexed by date.
        as_of: Day to analyze. Rows after it are ignored.
        cutoffs: Lower and upper cut-off of the asset's weekly return.
        k: Number of analogs.

    Returns:
        The day analyzed and its profile, the dates of the analogs, their
        outcomes and the base_rate: the same summary over every candidate day.
        None without enough history for k analogs.
    """
    profiles = indicators.loc[:as_of, PROFILE_COLUMNS].dropna()
    closes = closes.loc[:as_of]
    # The closes stop at as_of, so the last 7 days have no outcome and drop out
    future_returns = (closes.shift(-HORIZON_DAYS) / closes - 1).dropna()
    candidates = profiles.index.intersection(future_returns.index)
    if len(candidates) < k:
        return None

    analogs = find_analogs(profiles, candidates, k)

    return {
        "date": profiles.index[-1],
        "profile": profiles.iloc[-1].to_dict(),
        "analog_dates": analogs.sort_values(),
        "analogs": summarize_outcomes(future_returns[analogs], cutoffs),
        "base_rate": summarize_outcomes(future_returns[candidates], cutoffs),
        "n_candidates": len(candidates),
    }
