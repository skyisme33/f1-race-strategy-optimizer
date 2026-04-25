"""
Lap Time Predictor — ML model training and inference.

Implements:
  - FEATURES / TARGET constants
  - encode_categoricals(df)
  - train_model(df)
  - predict_lap_time(model, encoders, ...)

Validates: Requirements 2.1, 2.3, 2.4
"""

import logging

import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestRegressor
from sklearn.model_selection import cross_val_score
from sklearn.preprocessing import LabelEncoder

logger = logging.getLogger(__name__)

# ---------------------------------------------------------------------------
# Feature / target contract
# ---------------------------------------------------------------------------

FEATURES = [
    "driver_enc",
    "team_enc",
    "GP_enc",
    "lap",
    "compound_enc",
    "stint",
    "track_temp",
    "tire_degradation",
]
TARGET = "lap_time"

# Categorical columns and their corresponding encoded column names
_CATEGORICAL_COLS = {
    "driver": "driver_enc",
    "team": "team_enc",
    "GP": "GP_enc",
    "compound": "compound_enc",
}


# ---------------------------------------------------------------------------
# Encoding
# ---------------------------------------------------------------------------


def encode_categoricals(df: pd.DataFrame) -> tuple[pd.DataFrame, dict]:
    """Label-encode driver, team, GP, compound.

    Adds columns ``driver_enc``, ``team_enc``, ``GP_enc``, ``compound_enc``
    to a copy of *df* and returns ``(encoded_df, encoder_map)``.

    Parameters
    ----------
    df:
        DataFrame containing at minimum the columns ``driver``, ``team``,
        ``GP``, and ``compound``.

    Returns
    -------
    tuple[pd.DataFrame, dict]
        A copy of *df* with the four ``*_enc`` columns appended, and a
        dictionary mapping each original column name to its fitted
        :class:`~sklearn.preprocessing.LabelEncoder`.
    """
    df = df.copy()
    encoders: dict[str, LabelEncoder] = {}

    for col, enc_col in _CATEGORICAL_COLS.items():
        le = LabelEncoder()
        df[enc_col] = le.fit_transform(df[col].astype(str))
        encoders[col] = le

    return df, encoders


# ---------------------------------------------------------------------------
# Training
# ---------------------------------------------------------------------------


def train_model(
    df: pd.DataFrame,
) -> tuple[RandomForestRegressor, float, dict]:
    """Train a RandomForestRegressor on *df*.

    Encodes categorical columns, fits the model, and evaluates it with
    5-fold cross-validation.

    Parameters
    ----------
    df:
        Master dataset DataFrame.  Must contain all columns in
        :data:`FEATURES` (after encoding) and :data:`TARGET`.

    Returns
    -------
    tuple[RandomForestRegressor, float, dict]
        ``(model, cv_r2_score, encoder_map)`` where *cv_r2_score* is the
        mean R² across 5 folds.
    """
    df_enc, encoders = encode_categoricals(df)

    X = df_enc[FEATURES]
    y = df_enc[TARGET]

    model = RandomForestRegressor(n_estimators=100, random_state=42)

    cv_scores = cross_val_score(model, X, y, cv=5, scoring="r2")
    cv_r2 = float(np.mean(cv_scores))

    model.fit(X, y)

    return model, cv_r2, encoders


# ---------------------------------------------------------------------------
# Inference
# ---------------------------------------------------------------------------


def predict_lap_time(
    model: RandomForestRegressor,
    encoders: dict,
    driver: str,
    team: str,
    circuit: str,
    lap: int,
    compound: str,
    stint: int,
    track_temp: float,
    tire_degradation: float,
) -> float:
    """Return the predicted lap time in seconds, rounded to 2 decimal places.

    Unknown categories (e.g. a driver not seen during training) fall back to
    an encoded value of ``0`` with a logged warning.

    Parameters
    ----------
    model:
        Fitted :class:`~sklearn.ensemble.RandomForestRegressor`.
    encoders:
        Encoder map returned by :func:`encode_categoricals` or
        :func:`train_model`.
    driver:
        Driver abbreviation (e.g. ``"VER"``).
    team:
        Constructor name (e.g. ``"Red Bull Racing"``).
    circuit:
        Grand Prix event name (e.g. ``"Bahrain Grand Prix"``).
    lap:
        Lap number within the race.
    compound:
        Tire compound: ``"SOFT"``, ``"MEDIUM"``, or ``"HARD"``.
    stint:
        Stint number (resets at each pit stop).
    track_temp:
        Track surface temperature in °C.
    tire_degradation:
        Lap time delta vs. stint lap 1 in seconds.

    Returns
    -------
    float
        Predicted lap time rounded to 2 decimal places.
    """
    categorical_inputs = {
        "driver": driver,
        "team": team,
        "GP": circuit,
        "compound": compound,
    }

    encoded: dict[str, int] = {}
    for col, value in categorical_inputs.items():
        le: LabelEncoder = encoders[col]
        try:
            encoded_value = int(le.transform([str(value)])[0])
        except ValueError:
            logger.warning(
                "Unknown category '%s' for feature '%s'; falling back to encoding 0.",
                value,
                col,
            )
            encoded_value = 0
        encoded[col] = encoded_value

    feature_row = pd.DataFrame(
        [
            {
                "driver_enc": encoded["driver"],
                "team_enc": encoded["team"],
                "GP_enc": encoded["GP"],
                "lap": lap,
                "compound_enc": encoded["compound"],
                "stint": stint,
                "track_temp": track_temp,
                "tire_degradation": tire_degradation,
            }
        ]
    )

    prediction = model.predict(feature_row[FEATURES])[0]
    return round(float(prediction), 2)
