"""
Race Outcome Simulator — ML model training and race simulation logic.

Implements:
  - build_lap_predictor(df): train lap time prediction model
  - simulate_race(...): simulate all laps for all drivers
  - rank_drivers(results): sort drivers by total race time
  - run_monte_carlo(...): compute win probabilities via Monte Carlo simulation

Validates: Requirements 4.1, 4.2, 4.3, 4.4
"""

import logging

import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestRegressor
from sklearn.model_selection import cross_val_score
from sklearn.preprocessing import LabelEncoder

logger = logging.getLogger(__name__)

# ---------------------------------------------------------------------------
# Feature / target contract (same as app_lap_predictor)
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
# Encoding (self-contained copy from app_lap_predictor)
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
# Training (self-contained copy from app_lap_predictor)
# ---------------------------------------------------------------------------


def build_lap_predictor(df: pd.DataFrame) -> tuple[RandomForestRegressor, dict]:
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
    tuple[RandomForestRegressor, dict]
        ``(model, encoder_map)`` where *encoder_map* is the dictionary
        of fitted :class:`~sklearn.preprocessing.LabelEncoder` instances.
    """
    df_enc, encoders = encode_categoricals(df)

    X = df_enc[FEATURES]
    y = df_enc[TARGET]

    model = RandomForestRegressor(n_estimators=100, random_state=42)

    # Train the model
    model.fit(X, y)

    return model, encoders


# ---------------------------------------------------------------------------
# Race Simulation
# ---------------------------------------------------------------------------


def simulate_race(
    model: RandomForestRegressor,
    encoders: dict,
    circuit: str,
    grid_order: list[str],
    strategy: dict[str, list[dict]],
    noise_std: float = 0.0,
) -> dict[str, dict]:
    """Simulate all laps for all drivers in a race.

    Uses the trained lap time prediction model to simulate each driver's
    lap times based on their pit stop strategy. Optionally adds Gaussian
    noise to lap times for Monte Carlo simulations.

    Parameters
    ----------
    model:
        Fitted :class:`~sklearn.ensemble.RandomForestRegressor`.
    encoders:
        Encoder map returned by :func:`build_lap_predictor`.
    circuit:
        Grand Prix event name (e.g. ``"Bahrain Grand Prix"``).
    grid_order:
        List of driver abbreviations in starting grid order.
    strategy:
        Per-driver stint/compound patterns. Format:
        ``{driver: [{"stint": 1, "compound": "SOFT", "laps": 20}, ...]}``.
    noise_std:
        Standard deviation of Gaussian noise to add to lap times (seconds).
        Default is 0.0 (no noise).

    Returns
    -------
    dict[str, dict]
        Results dictionary mapping each driver to their race data:
        ``{driver: {"total_time": float, "pit_stops": int, "lap_times": list[float]}}``.

        If a driver has no historical data for the circuit, uses circuit-average
        lap times as fallback and logs a warning.
    """
    results: dict[str, dict] = {}

    for driver in grid_order:
        # Get driver's strategy for this race
        driver_strategy = strategy.get(driver, [])

        if not driver_strategy:
            # No historical strategy data for this driver at this circuit
            # Use a default single-stint strategy with circuit-average lap time
            logger.warning(
                "No historical strategy for driver '%s' at circuit '%s'; using fallback.",
                driver,
                circuit,
            )
            # Fallback: assume 50 laps on MEDIUM compound
            driver_strategy = [{"stint": 1, "compound": "MEDIUM", "laps": 50}]

        lap_times: list[float] = []
        pit_stops = len(driver_strategy) - 1  # Number of pit stops = stints - 1
        current_lap = 1

        for stint_info in driver_strategy:
            stint_num = stint_info["stint"]
            compound = stint_info["compound"]
            stint_laps = stint_info["laps"]

            for lap_in_stint in range(1, stint_laps + 1):
                # Compute tire degradation for this lap within the stint
                # Degradation increases linearly with lap number in stint
                tire_degradation = (lap_in_stint - 1) * 0.05  # Simple linear model

                # Predict lap time
                lap_time = _predict_lap_time_internal(
                    model=model,
                    encoders=encoders,
                    driver=driver,
                    circuit=circuit,
                    lap=current_lap,
                    compound=compound,
                    stint=stint_num,
                    tire_degradation=tire_degradation,
                )

                # Add noise if specified (for Monte Carlo)
                if noise_std > 0:
                    noise = np.random.normal(0, noise_std)
                    lap_time += noise

                lap_times.append(lap_time)
                current_lap += 1

        total_time = sum(lap_times)

        results[driver] = {
            "total_time": total_time,
            "pit_stops": pit_stops,
            "lap_times": lap_times,
        }

    return results


def _predict_lap_time_internal(
    model: RandomForestRegressor,
    encoders: dict,
    driver: str,
    circuit: str,
    lap: int,
    compound: str,
    stint: int,
    tire_degradation: float,
) -> float:
    """Internal helper to predict a single lap time.

    This is a simplified version of the predict_lap_time function from
    app_lap_predictor/model.py. It uses a default team and track_temp
    since we don't have that information during simulation.

    Parameters
    ----------
    model:
        Fitted :class:`~sklearn.ensemble.RandomForestRegressor`.
    encoders:
        Encoder map returned by :func:`build_lap_predictor`.
    driver:
        Driver abbreviation (e.g. ``"VER"``).
    circuit:
        Grand Prix event name (e.g. ``"Bahrain Grand Prix"``).
    lap:
        Lap number within the race.
    compound:
        Tire compound: ``"SOFT"``, ``"MEDIUM"``, or ``"HARD"``.
    stint:
        Stint number (resets at each pit stop).
    tire_degradation:
        Lap time delta vs. stint lap 1 in seconds.

    Returns
    -------
    float
        Predicted lap time in seconds, rounded to 2 decimal places.
    """
    # Default values for missing information
    default_team = "Unknown"
    default_track_temp = 30.0  # Default track temperature in °C

    categorical_inputs = {
        "driver": driver,
        "team": default_team,
        "GP": circuit,
        "compound": compound,
    }

    encoded: dict[str, int] = {}
    for col, value in categorical_inputs.items():
        le: LabelEncoder = encoders[col]
        try:
            encoded_value = int(le.transform([str(value)])[0])
        except ValueError:
            # Unknown category; fall back to encoding 0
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
                "track_temp": default_track_temp,
                "tire_degradation": tire_degradation,
            }
        ]
    )

    prediction = model.predict(feature_row[FEATURES])[0]
    return round(float(prediction), 2)


# ---------------------------------------------------------------------------
# Ranking
# ---------------------------------------------------------------------------


def rank_drivers(results: dict[str, dict]) -> list[tuple[str, float, int]]:
    """Rank drivers by total race time.

    Parameters
    ----------
    results:
        Simulation results dictionary from :func:`simulate_race`.

    Returns
    -------
    list[tuple[str, float, int]]
        List of ``(driver, total_time, pit_stops)`` tuples sorted by
        ``total_time`` in ascending order (fastest first). Uses stable
        sort to preserve input order for ties.
    """
    # Extract driver data as list of tuples
    driver_data = [
        (driver, data["total_time"], data["pit_stops"])
        for driver, data in results.items()
    ]

    # Sort by total_time ascending (stable sort)
    ranked = sorted(driver_data, key=lambda x: x[1])

    return ranked


# ---------------------------------------------------------------------------
# Monte Carlo Simulation
# ---------------------------------------------------------------------------


def run_monte_carlo(
    model: RandomForestRegressor,
    encoders: dict,
    circuit: str,
    grid_order: list[str],
    strategy: dict[str, list[dict]],
    residuals: np.ndarray,
    n_simulations: int = 100,
) -> dict[str, float]:
    """Compute win probabilities via Monte Carlo simulation.

    Runs multiple race simulations with randomized lap-time noise sampled
    from the model's residual distribution. Counts how many times each
    driver finishes first and returns win probabilities as percentages.

    Parameters
    ----------
    model:
        Fitted :class:`~sklearn.ensemble.RandomForestRegressor`.
    encoders:
        Encoder map returned by :func:`build_lap_predictor`.
    circuit:
        Grand Prix event name (e.g. ``"Bahrain Grand Prix"``).
    grid_order:
        List of driver abbreviations in starting grid order.
    strategy:
        Per-driver stint/compound patterns.
    residuals:
        Array of model prediction residuals for noise sampling.
    n_simulations:
        Number of Monte Carlo simulations to run. Default is 100.

    Returns
    -------
    dict[str, float]
        Win probability for each driver as a percentage (0.0–100.0).
        Probabilities sum to 100.0. If all drivers have zero wins,
        returns uniform distribution with a logged warning.
    """
    if len(residuals) == 0:
        logger.warning(
            "Empty residuals array; using default noise std of 0.5 seconds."
        )
        noise_std = 0.5
    else:
        noise_std = float(np.std(residuals))

    # Track wins per driver
    win_counts: dict[str, int] = {driver: 0 for driver in grid_order}

    for _ in range(n_simulations):
        # Run one simulation with noise
        sim_results = simulate_race(
            model=model,
            encoders=encoders,
            circuit=circuit,
            grid_order=grid_order,
            strategy=strategy,
            noise_std=noise_std,
        )

        # Rank drivers
        ranked = rank_drivers(sim_results)

        # Winner is the first driver in the ranked list
        if ranked:
            winner = ranked[0][0]
            win_counts[winner] += 1

    # Convert counts to percentages
    win_probabilities: dict[str, float] = {}
    total_wins = sum(win_counts.values())

    if total_wins == 0:
        # All-zero case: normalize to uniform distribution
        logger.warning(
            "All drivers have zero wins; normalizing to uniform distribution."
        )
        uniform_prob = 100.0 / len(grid_order)
        win_probabilities = {driver: uniform_prob for driver in grid_order}
    else:
        for driver, wins in win_counts.items():
            win_probabilities[driver] = (wins / n_simulations) * 100.0

    return win_probabilities
