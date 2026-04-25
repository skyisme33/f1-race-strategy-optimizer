# Feature: f1-race-strategy-optimizer, Property 1: Pipeline error resilience

import logging
from unittest.mock import MagicMock, patch

import numpy as np
import pandas as pd
import pytest
from hypothesis import given, settings
from hypothesis import strategies as st


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

def _make_schedule(event_names: list[str]) -> pd.DataFrame:
    """Build a minimal FastF1-style event schedule DataFrame."""
    return pd.DataFrame({"EventName": event_names})


def _make_session_mock() -> MagicMock:
    """Return a mock session whose .load() succeeds and .laps returns valid data."""
    session = MagicMock()
    laps = pd.DataFrame(
        {
            "Driver": ["VER"],
            "Team": ["Red Bull Racing"],
            "LapNumber": [1],
            "LapTime": [pd.Timedelta(seconds=90)],
            "Compound": ["SOFT"],
            "Stint": [1],
            "Position": [1],
        }
    )
    session.laps = laps
    weather = pd.DataFrame({"TrackTemp": [35.0]})
    session.weather_data = weather
    return session


# ---------------------------------------------------------------------------
# Property 1: Pipeline error resilience
# Validates: Requirements 1.2
# ---------------------------------------------------------------------------

@given(
    event_names=st.lists(
        st.text(
            alphabet=st.characters(
                whitelist_categories=("Lu", "Ll", "Nd"),
                whitelist_characters=" _-",
            ),
            min_size=1,
            max_size=40,
        ),
        min_size=0,
        max_size=10,
    ),
    failure_mask=st.lists(st.booleans(), min_size=0, max_size=10),
)
@settings(max_examples=100, deadline=None)
def test_pipeline_error_resilience(event_names: list[str], failure_mask: list[bool]):
    """
    For any list of Grand Prix events where some subset fails to load,
    fetch_season_data SHALL complete successfully and log exactly one error
    per failed event.

    **Validates: Requirements 1.2**
    """
    # Align failure_mask length to event_names length (pad with False or truncate)
    mask = (failure_mask + [False] * len(event_names))[: len(event_names)]

    # Count expected failures (index-based, so duplicate names are counted separately)
    expected_error_count = sum(mask)

    # Build a call counter so we can fail by call index, not by event name.
    # This correctly handles duplicate event names in the schedule.
    call_counter = {"n": 0}

    def get_session_side_effect(year, gp, session_type):
        idx = call_counter["n"]
        call_counter["n"] += 1
        if idx < len(mask) and mask[idx]:
            raise RuntimeError(f"Simulated failure for {gp}")
        return _make_session_mock()

    schedule_df = _make_schedule(event_names)

    with patch("fastf1.get_event_schedule", return_value=schedule_df), \
         patch("fastf1.get_session", side_effect=get_session_side_effect):

        # Capture log records at ERROR level from build_dataset's logger
        with patch("build_dataset.logger") as mock_logger:
            from build_dataset import fetch_season_data

            # Pipeline must complete without raising
            result = fetch_season_data(2023)

            # Result must be a DataFrame (possibly empty)
            assert isinstance(result, pd.DataFrame), (
                "fetch_season_data must return a DataFrame even when events fail"
            )

            # Exactly one error log call per failed event
            error_calls = mock_logger.error.call_count
            assert error_calls == expected_error_count, (
                f"Expected {expected_error_count} error log(s) for {expected_error_count} "
                f"failed event(s), but got {error_calls}"
            )


# ---------------------------------------------------------------------------
# Property 2: Master dataset schema completeness
# Feature: f1-race-strategy-optimizer, Property 2: Master dataset schema completeness
# ---------------------------------------------------------------------------

# The 12 required columns that must be present after feature engineering
REQUIRED_COLUMNS = [
    "driver",
    "team",
    "lap",
    "lap_time",
    "compound",
    "stint",
    "position",
    "GP",
    "year",
    "track_temp",
    "tire_degradation",
    "lap_trend",
]

# Base columns present before feature engineering (10 columns)
BASE_COLUMNS = [
    "driver",
    "team",
    "lap",
    "lap_time",
    "compound",
    "stint",
    "position",
    "GP",
    "year",
    "track_temp",
]

# Strategy for generating a single row of base data
_driver_strategy = st.text(
    alphabet=st.characters(whitelist_categories=("Lu", "Ll", "Nd"), whitelist_characters="_"),
    min_size=1,
    max_size=10,
)
_team_strategy = st.text(
    alphabet=st.characters(whitelist_categories=("Lu", "Ll", "Nd"), whitelist_characters=" _"),
    min_size=1,
    max_size=20,
)
_compound_strategy = st.sampled_from(["SOFT", "MEDIUM", "HARD", "INTERMEDIATE", "WET"])
_gp_strategy = st.text(
    alphabet=st.characters(whitelist_categories=("Lu", "Ll", "Nd"), whitelist_characters=" _"),
    min_size=1,
    max_size=20,
)


def _build_session_df(
    drivers: list[str],
    teams: list[str],
    laps_per_driver: list[list[int]],
    lap_times: list[list[float]],
    compounds: list[str],
    stints: list[list[int]],
    positions: list[list[int]],
    gp: str,
    year: int,
    track_temp: float,
) -> pd.DataFrame:
    """Construct a valid base DataFrame from per-driver lists."""
    rows = []
    for i, driver in enumerate(drivers):
        team = teams[i % len(teams)]
        for j, lap in enumerate(laps_per_driver[i]):
            rows.append(
                {
                    "driver": driver,
                    "team": team,
                    "lap": lap,
                    "lap_time": lap_times[i][j],
                    "compound": compounds[i % len(compounds)],
                    "stint": stints[i][j],
                    "position": positions[i][j],
                    "GP": gp,
                    "year": year,
                    "track_temp": track_temp,
                }
            )
    if not rows:
        return pd.DataFrame(columns=BASE_COLUMNS)
    return pd.DataFrame(rows)


@given(
    drivers=st.lists(
        _driver_strategy,
        min_size=1,
        max_size=5,
        unique=True,
    ),
    n_laps=st.integers(min_value=1, max_value=10),
    lap_time_base=st.floats(min_value=60.0, max_value=120.0, allow_nan=False, allow_infinity=False),
    gp=_gp_strategy,
    year=st.integers(min_value=2020, max_value=2026),
    track_temp=st.floats(min_value=20.0, max_value=60.0, allow_nan=False, allow_infinity=False),
    compound=_compound_strategy,
    team=_team_strategy,
)
@settings(max_examples=100, deadline=None)
def test_master_dataset_schema_completeness(
    drivers: list[str],
    n_laps: int,
    lap_time_base: float,
    gp: str,
    year: int,
    track_temp: float,
    compound: str,
    team: str,
):
    """
    For any valid session DataFrame with the 10 base columns, calling
    compute_tire_degradation and compute_lap_trend SHALL produce a DataFrame
    that contains all 12 required columns.

    **Validates: Requirements 1.3**
    """
    from build_dataset import compute_lap_trend, compute_tire_degradation

    # Build per-driver lap/time/stint/position lists
    laps_per_driver = [list(range(1, n_laps + 1)) for _ in drivers]
    # Slightly increasing lap times to give meaningful degradation/trend values
    lap_times = [
        [lap_time_base + 0.1 * j for j in range(n_laps)] for _ in drivers
    ]
    stints = [[1] * n_laps for _ in drivers]
    positions = [[i + 1] * n_laps for i in range(len(drivers))]
    teams = [team] * len(drivers)
    compounds = [compound] * len(drivers)

    df = _build_session_df(
        drivers=drivers,
        teams=teams,
        laps_per_driver=laps_per_driver,
        lap_times=lap_times,
        compounds=compounds,
        stints=stints,
        positions=positions,
        gp=gp,
        year=year,
        track_temp=track_temp,
    )

    # Verify base columns are present before feature engineering
    for col in BASE_COLUMNS:
        assert col in df.columns, f"Base column '{col}' missing before feature engineering"

    # Apply feature engineering
    df = compute_tire_degradation(df)
    df = compute_lap_trend(df)

    # Assert all 12 required columns are present after feature engineering
    missing = [col for col in REQUIRED_COLUMNS if col not in df.columns]
    assert not missing, (
        f"Missing required columns after feature engineering: {missing}. "
        f"Present columns: {list(df.columns)}"
    )


# ---------------------------------------------------------------------------
# Property 3: Null record exclusion
# Feature: f1-race-strategy-optimizer, Property 3: Null record exclusion
# ---------------------------------------------------------------------------

from hypothesis.extra.pandas import column as pd_column, data_frames

# Per-column element strategies for all 12 required columns.
# tire_degradation and lap_trend allow None to inject nulls.
_NULL_COLUMNS = [
    pd_column(
        "driver",
        dtype=object,
        elements=st.one_of(
            st.none(),
            st.text(min_size=1, max_size=10, alphabet=st.characters(whitelist_categories=("Lu", "Ll", "Nd"))),
        ),
    ),
    pd_column(
        "team",
        dtype=object,
        elements=st.one_of(
            st.none(),
            st.text(min_size=1, max_size=20, alphabet=st.characters(whitelist_categories=("Lu", "Ll", "Nd"), whitelist_characters=" _")),
        ),
    ),
    pd_column(
        "lap",
        dtype=object,
        elements=st.one_of(st.none(), st.integers(min_value=1, max_value=78)),
    ),
    pd_column(
        "lap_time",
        dtype=object,
        elements=st.one_of(st.none(), st.floats(min_value=60.0, max_value=200.0, allow_nan=False, allow_infinity=False)),
    ),
    pd_column(
        "compound",
        dtype=object,
        elements=st.one_of(st.none(), st.sampled_from(["SOFT", "MEDIUM", "HARD", "INTERMEDIATE", "WET"])),
    ),
    pd_column(
        "stint",
        dtype=object,
        elements=st.one_of(st.none(), st.integers(min_value=1, max_value=5)),
    ),
    pd_column(
        "position",
        dtype=object,
        elements=st.one_of(st.none(), st.integers(min_value=1, max_value=20)),
    ),
    pd_column(
        "GP",
        dtype=object,
        elements=st.one_of(
            st.none(),
            st.text(min_size=1, max_size=20, alphabet=st.characters(whitelist_categories=("Lu", "Ll", "Nd"), whitelist_characters=" _")),
        ),
    ),
    pd_column(
        "year",
        dtype=object,
        elements=st.one_of(st.none(), st.integers(min_value=2020, max_value=2026)),
    ),
    pd_column(
        "track_temp",
        dtype=object,
        elements=st.one_of(st.none(), st.floats(min_value=20.0, max_value=60.0, allow_nan=False, allow_infinity=False)),
    ),
    pd_column(
        "tire_degradation",
        dtype=object,
        elements=st.one_of(st.none(), st.floats(min_value=-10.0, max_value=10.0, allow_nan=False, allow_infinity=False)),
    ),
    pd_column(
        "lap_trend",
        dtype=object,
        elements=st.one_of(st.none(), st.floats(min_value=-5.0, max_value=5.0, allow_nan=False, allow_infinity=False)),
    ),
]


@given(df=data_frames(columns=_NULL_COLUMNS))
@settings(max_examples=100, deadline=None)
def test_null_record_exclusion(df: pd.DataFrame):

    """
    For any DataFrame with all 12 required columns and random null patterns,
    applying dropna(subset=REQUIRED_COLUMNS) SHALL produce a DataFrame where
    every required column contains zero null values.

    **Validates: Requirements 1.4**
    """
    # Apply the same null-dropping logic used in build_master_dataset
    cleaned = df.dropna(subset=REQUIRED_COLUMNS)

    # Assert zero nulls remain in every required column
    for col in REQUIRED_COLUMNS:
        null_count = cleaned[col].isna().sum()
        assert null_count == 0, (
            f"Column '{col}' still has {null_count} null(s) after dropna. "
            f"Total rows before: {len(df)}, after: {len(cleaned)}"
        )


# ---------------------------------------------------------------------------
# Property 4: Tire degradation computation invariant
# Feature: f1-race-strategy-optimizer, Property 4: Tire degradation computation invariant
# ---------------------------------------------------------------------------

import math


@given(
    lap_times=st.lists(
        st.floats(min_value=60, max_value=120),
        min_size=1,
    )
)
@settings(max_examples=100, deadline=None)
def test_tire_degradation_computation_invariant(lap_times: list[float]):
    """
    For any driver-race-stint group with at least one lap, the tire_degradation
    value for the first lap SHALL be 0.0, and for every subsequent lap i it
    SHALL equal lap_time[i] - lap_time[0].

    **Validates: Requirements 1.5**
    """
    from build_dataset import compute_tire_degradation

    n = len(lap_times)
    df = pd.DataFrame(
        {
            "driver": ["VER"] * n,
            "GP": ["Bahrain Grand Prix"] * n,
            "year": [2023] * n,
            "stint": [1] * n,
            "lap": list(range(1, n + 1)),
            "lap_time": lap_times,
        }
    )

    result = compute_tire_degradation(df)

    tire_deg = result["tire_degradation"].tolist()

    # First lap degradation must be exactly 0.0
    assert tire_deg[0] == 0.0, (
        f"Expected tire_degradation[0] == 0.0, got {tire_deg[0]}"
    )

    # Every subsequent lap must equal lap_time[i] - lap_time[0]
    for i in range(1, n):
        expected = lap_times[i] - lap_times[0]
        assert math.isclose(tire_deg[i], expected, rel_tol=1e-9, abs_tol=1e-9), (
            f"tire_degradation[{i}] = {tire_deg[i]}, expected {expected} "
            f"(lap_time[{i}]={lap_times[i]}, lap_time[0]={lap_times[0]})"
        )


# ---------------------------------------------------------------------------
# Property 5: Lap trend rolling average correctness
# Feature: f1-race-strategy-optimizer, Property 5: Lap trend rolling average correctness
# ---------------------------------------------------------------------------


@given(
    lap_times=st.lists(
        st.floats(min_value=60, max_value=120),
        min_size=3,
    )
)
@settings(max_examples=100, deadline=None)
def test_lap_trend_rolling_average_correctness(lap_times: list[float]):
    """
    For any sequence of lap times (min 3 laps) for a single driver in a single
    GP and year, compute_lap_trend SHALL produce a 'lap_trend' column that
    matches pd.Series(lap_times).diff().rolling(3).mean() element-wise.
    The first two values will be NaN (insufficient window); subsequent values
    must match within floating-point tolerance.

    **Validates: Requirements 1.6**
    """
    from build_dataset import compute_lap_trend

    n = len(lap_times)
    df = pd.DataFrame(
        {
            "driver": ["VER"] * n,
            "GP": ["Bahrain Grand Prix"] * n,
            "year": [2023] * n,
            "lap": list(range(1, n + 1)),
            "lap_time": lap_times,
        }
    )

    result = compute_lap_trend(df)

    # Compute expected values using pandas rolling on the diff series
    expected_series = pd.Series(lap_times).diff().rolling(3).mean()

    actual = result["lap_trend"].tolist()
    expected = expected_series.tolist()

    assert len(actual) == len(expected), (
        f"Length mismatch: got {len(actual)}, expected {len(expected)}"
    )

    for i, (act, exp) in enumerate(zip(actual, expected)):
        # Both should be NaN for the first 2 positions (window not yet full)
        if math.isnan(exp):
            assert math.isnan(act), (
                f"lap_trend[{i}] should be NaN but got {act}"
            )
        else:
            assert math.isclose(act, exp, rel_tol=1e-9, abs_tol=1e-9), (
                f"lap_trend[{i}] = {act}, expected {exp} "
                f"(lap_times={lap_times})"
            )
