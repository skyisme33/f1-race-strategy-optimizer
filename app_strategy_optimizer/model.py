"""
Model logic for the Pit Stop Strategy Optimizer application.

Provides tire status classification thresholds, a classifier function,
and a pit window derivation function backed by historical degradation data.
"""

import pandas as pd

from data_loader import find_degradation_inflection

# Degradation thresholds (seconds above stint baseline)
DEGRADATION_THRESHOLDS = {
    "PIT_RECOMMENDED": 1.5,
    "MONITOR_CLOSELY": 0.8,
}


def classify_tire_status(tire_degradation: float) -> str:
    """Classify tire condition based on degradation above stint baseline.

    Parameters
    ----------
    tire_degradation:
        Lap time delta in seconds relative to the first lap of the current stint.

    Returns
    -------
    str
        ``"PIT RECOMMENDED"`` if degradation >= 1.5 s,
        ``"MONITOR CLOSELY"`` if 0.8 s <= degradation < 1.5 s,
        ``"STRATEGY OPTIMAL"`` if degradation < 0.8 s.
    """
    if tire_degradation >= DEGRADATION_THRESHOLDS["PIT_RECOMMENDED"]:
        return "PIT RECOMMENDED"
    if tire_degradation >= DEGRADATION_THRESHOLDS["MONITOR_CLOSELY"]:
        return "MONITOR CLOSELY"
    return "STRATEGY OPTIMAL"


def get_pit_window(df: pd.DataFrame, compound: str, circuit: str) -> tuple[int, int]:
    """Derive the optimal pit window lap range from historical degradation data.

    Filters *df* to rows matching *circuit* (``GP`` column), then delegates
    to :func:`~app_strategy_optimizer.data_loader.find_degradation_inflection`
    to locate the degradation inflection point for *compound*.

    Parameters
    ----------
    df:
        Master dataset DataFrame containing at minimum ``GP``, ``compound``,
        ``lap``, and ``tire_degradation`` columns.
    compound:
        Tire compound string, e.g. ``"SOFT"``, ``"MEDIUM"``, ``"HARD"``.
    circuit:
        Grand Prix event name used to filter the dataset, e.g.
        ``"Bahrain Grand Prix"``.

    Returns
    -------
    tuple[int, int]
        ``(start_lap, end_lap)`` representing the recommended pit window,
        where ``start_lap <= end_lap`` and both are positive integers.
    """
    circuit_df = df[df["GP"] == circuit]
    return find_degradation_inflection(circuit_df, compound)
