"""
Data loading and filtering utilities for the Race Outcome Simulator application.

Loads the master F1 dataset and provides helper functions to extract
historical pit stop strategies per driver/circuit and compute model residuals
for Monte Carlo noise sampling.
"""

import logging
import os

import numpy as np
import pandas as pd

logger = logging.getLogger(__name__)


def load_dataset(path: str = "../f1_master_dataset.csv") -> pd.DataFrame | None:
    """Load master dataset from *path*.

    Returns a :class:`pandas.DataFrame` on success, or ``None`` if the file
    does not exist at the given path.
    """
    if not os.path.exists(path):
        return None
    return pd.read_csv(path)


def get_historical_strategy(
    df: pd.DataFrame, circuit: str
) -> dict[str, list[dict]]:
    """Return per-driver historical stint/compound patterns for *circuit*.

    Analyzes all historical races at the given circuit and extracts the
    stint structure (compound and lap count) for each driver.

    Parameters
    ----------
    df:
        Master dataset DataFrame containing columns ``driver``, ``GP``,
        ``stint``, ``compound``, and ``lap``.
    circuit:
        Grand Prix event name (e.g. ``"Bahrain Grand Prix"``).

    Returns
    -------
    dict[str, list[dict]]
        A dictionary mapping each driver abbreviation to a list of stint
        dictionaries. Each stint dictionary contains:

        - ``"stint"``: int — stint number (1-based)
        - ``"compound"``: str — tire compound (SOFT/MEDIUM/HARD)
        - ``"laps"``: int — number of laps completed in that stint

        Example::

            {
                "VER": [
                    {"stint": 1, "compound": "SOFT", "laps": 20},
                    {"stint": 2, "compound": "HARD", "laps": 35},
                ],
                "HAM": [
                    {"stint": 1, "compound": "MEDIUM", "laps": 25},
                    {"stint": 2, "compound": "HARD", "laps": 30},
                ],
            }

        If a driver has no data for the circuit, they will not appear in
        the returned dictionary.
    """
    circuit_df = df[df["GP"] == circuit].copy()

    if circuit_df.empty:
        logger.warning(
            "No historical data for circuit '%s'; returning empty strategy map.",
            circuit,
        )
        return {}

    # Group by driver and stint to compute stint patterns
    # We'll take the most recent race for each driver at this circuit
    # (highest year value) to get their typical strategy
    
    # First, get the most recent year for each driver at this circuit
    recent_year = circuit_df.groupby("driver")["year"].max().reset_index()
    recent_year.columns = ["driver", "max_year"]
    
    # Merge to filter only the most recent race per driver
    circuit_df = circuit_df.merge(recent_year, on="driver")
    circuit_df = circuit_df[circuit_df["year"] == circuit_df["max_year"]]
    
    strategy_map: dict[str, list[dict]] = {}
    
    for driver in circuit_df["driver"].unique():
        driver_df = circuit_df[circuit_df["driver"] == driver]
        
        # Group by stint to get compound and lap count per stint
        stint_groups = (
            driver_df.groupby(["stint", "compound"])
            .agg({"lap": "count"})
            .reset_index()
        )
        stint_groups.columns = ["stint", "compound", "laps"]
        
        # Convert to list of dicts
        stints = []
        for _, row in stint_groups.iterrows():
            stints.append({
                "stint": int(row["stint"]),
                "compound": str(row["compound"]),
                "laps": int(row["laps"]),
            })
        
        # Sort by stint number
        stints.sort(key=lambda x: x["stint"])
        
        if stints:
            strategy_map[driver] = stints
    
    return strategy_map


def get_model_residuals(
    df: pd.DataFrame, model, encoders: dict
) -> np.ndarray:
    """Return array of prediction residuals for Monte Carlo noise sampling.

    Computes the difference between actual lap times and model predictions
    across the entire dataset. These residuals are used to add realistic
    noise to simulated lap times in Monte Carlo simulations.

    Parameters
    ----------
    df:
        Master dataset DataFrame containing all required feature columns
        and the target ``lap_time`` column.
    model:
        Fitted :class:`~sklearn.ensemble.RandomForestRegressor` or
        equivalent regression model with a ``predict`` method.
    encoders:
        Encoder map returned by the model training function, mapping
        categorical column names (``"driver"``, ``"team"``, ``"GP"``,
        ``"compound"``) to fitted :class:`~sklearn.preprocessing.LabelEncoder`
        instances.

    Returns
    -------
    np.ndarray
        1D array of residuals (actual - predicted) in seconds. The array
        length equals the number of rows in *df* that have all required
        features present.

    Notes
    -----
    Rows with missing values in required feature columns are excluded from
    the residual calculation. If the dataset is empty or all rows are
    excluded, returns an empty array.
    """
    # Required columns for prediction
    required_cols = [
        "driver", "team", "GP", "lap", "compound",
        "stint", "track_temp", "tire_degradation", "lap_time"
    ]
    
    # Check if dataframe is empty or missing required columns
    if df.empty or not all(col in df.columns for col in required_cols):
        logger.warning(
            "DataFrame is empty or missing required columns; returning empty array."
        )
        return np.array([])
    
    # Filter to rows with all required columns present
    df_clean = df.dropna(subset=required_cols).copy()
    
    if df_clean.empty:
        logger.warning(
            "No valid rows for residual calculation; returning empty array."
        )
        return np.array([])
    
    # Encode categorical features
    categorical_cols = ["driver", "team", "GP", "compound"]
    for col in categorical_cols:
        le = encoders[col]
        # Handle unknown categories by mapping to 0
        df_clean[f"{col}_enc"] = df_clean[col].apply(
            lambda x: le.transform([str(x)])[0]
            if str(x) in le.classes_
            else 0
        )
    
    # Build feature matrix
    feature_cols = [
        "driver_enc", "team_enc", "GP_enc", "lap",
        "compound_enc", "stint", "track_temp", "tire_degradation"
    ]
    
    X = df_clean[feature_cols]
    y_actual = df_clean["lap_time"].values
    
    # Predict
    y_pred = model.predict(X)
    
    # Compute residuals (actual - predicted)
    residuals = y_actual - y_pred
    
    return residuals
