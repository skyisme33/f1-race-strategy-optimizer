"""
Data loading and filtering utilities for the Pit Stop Strategy Optimizer application.

Loads the master F1 dataset and provides helper functions to filter by
driver/circuit/compound, compute per-lap degradation curves, and detect
the degradation inflection point used to derive the optimal pit window.
"""

import logging
import os

import pandas as pd

logger = logging.getLogger(__name__)

# Degradation thresholds (seconds above stint baseline)
_PIT_RECOMMENDED = 1.5
_END_LAP_THRESHOLD = 2.0
_DEFAULT_PIT_WINDOW = (15, 25)


def load_dataset(path: str = "../f1_master_dataset.csv") -> pd.DataFrame | None:
    """Load master dataset from *path*.

    Returns a :class:`pandas.DataFrame` on success, or ``None`` if the file
    does not exist at the given path.
    """
    if not os.path.exists(path):
        return None
    return pd.read_csv(path)


def filter_driver_circuit_compound(
    df: pd.DataFrame, driver: str, circuit: str, compound: str
) -> pd.DataFrame:
    """Return rows matching *driver*, *circuit*, and *compound*.

    Filters the dataframe to rows where ``driver == driver``,
    ``GP == circuit``, and ``compound == compound``, returning a new
    :class:`pandas.DataFrame` with the index reset.
    """
    mask = (
        (df["driver"] == driver)
        & (df["GP"] == circuit)
        & (df["compound"] == compound)
    )
    return df[mask].reset_index(drop=True)


def compute_degradation_curve(df: pd.DataFrame) -> pd.DataFrame:
    """Return per-lap degradation aggregated across all historical stints.

    Groups the input dataframe by ``lap`` and computes the mean
    ``tire_degradation`` per lap number.

    Returns a :class:`pandas.DataFrame` with columns ``lap`` and
    ``tire_degradation``, sorted by ``lap`` ascending.
    """
    if df.empty:
        return pd.DataFrame(columns=["lap", "tire_degradation"])

    curve = (
        df.groupby("lap", as_index=False)["tire_degradation"]
        .mean()
        .sort_values("lap")
        .reset_index(drop=True)
    )
    return curve[["lap", "tire_degradation"]]


def find_degradation_inflection(
    df: pd.DataFrame, compound: str
) -> tuple[int, int]:
    """Return ``(pit_window_start_lap, pit_window_end_lap)`` based on degradation inflection.

    Algorithm:
    1. Filter *df* to rows where ``compound == compound``.
    2. Compute the mean degradation curve (via :func:`compute_degradation_curve`).
    3. ``start_lap``: first lap where mean ``tire_degradation`` exceeds
       ``_PIT_RECOMMENDED`` (1.5 s).
    4. ``end_lap``: first lap where mean ``tire_degradation`` exceeds 2.0 s,
       or ``start_lap + 5`` if that threshold is never reached.
    5. If no inflection is found at all (``start_lap`` cannot be determined),
       log a warning and return the default window ``(15, 25)``.

    Guarantees: ``start_lap <= end_lap`` and both values are positive integers.
    """
    compound_df = df[df["compound"] == compound]

    if compound_df.empty:
        logger.warning(
            "No data for compound '%s'; using default pit window %s.",
            compound,
            _DEFAULT_PIT_WINDOW,
        )
        return _DEFAULT_PIT_WINDOW

    curve = compute_degradation_curve(compound_df)

    if curve.empty:
        logger.warning(
            "Empty degradation curve for compound '%s'; using default pit window %s.",
            compound,
            _DEFAULT_PIT_WINDOW,
        )
        return _DEFAULT_PIT_WINDOW

    # Find start_lap: first lap where degradation exceeds PIT_RECOMMENDED (1.5)
    start_candidates = curve[curve["tire_degradation"] > _PIT_RECOMMENDED]
    if start_candidates.empty:
        logger.warning(
            "Degradation inflection not found for compound '%s'; "
            "using default pit window %s.",
            compound,
            _DEFAULT_PIT_WINDOW,
        )
        return _DEFAULT_PIT_WINDOW

    start_lap = int(start_candidates.iloc[0]["lap"])

    # Find end_lap: first lap where degradation exceeds 2.0
    end_candidates = curve[curve["tire_degradation"] > _END_LAP_THRESHOLD]
    if end_candidates.empty:
        end_lap = start_lap + 5
    else:
        end_lap = int(end_candidates.iloc[0]["lap"])

    # Enforce invariants: start_lap <= end_lap, both positive
    start_lap = max(1, start_lap)
    end_lap = max(start_lap, end_lap)

    return (start_lap, end_lap)
