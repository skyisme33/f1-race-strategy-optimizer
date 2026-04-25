# Feature: f1-race-strategy-optimizer, Property 7: Tire status classification correctness
# Validates: Requirements 3.2, 3.3, 3.4

import pandas as pd
import pytest
from hypothesis import given, settings
from hypothesis import strategies as st

from app_strategy_optimizer.data_loader import find_degradation_inflection
from app_strategy_optimizer.model import classify_tire_status, DEGRADATION_THRESHOLDS


# ---------------------------------------------------------------------------
# Property 7: Tire status classification correctness
# Validates: Requirements 3.2, 3.3, 3.4
# ---------------------------------------------------------------------------

@given(
    tire_degradation=st.floats(min_value=0, max_value=5, allow_nan=False, allow_infinity=False),
)
@settings(max_examples=100)
def test_tire_status_classification_correctness(tire_degradation):
    """Property 7: classify_tire_status returns correct status for all threshold regions.
    
    For any tire degradation value d:
    - If d >= 1.5, classify_tire_status(d) SHALL return "PIT RECOMMENDED"
    - If 0.8 <= d < 1.5, classify_tire_status(d) SHALL return "MONITOR CLOSELY"
    - If d < 0.8, classify_tire_status(d) SHALL return "STRATEGY OPTIMAL"
    """
    result = classify_tire_status(tire_degradation)
    
    # Verify result is one of the three valid status strings
    valid_statuses = {"PIT RECOMMENDED", "MONITOR CLOSELY", "STRATEGY OPTIMAL"}
    assert result in valid_statuses, f"Invalid status returned: {result!r}"
    
    # Verify correct classification based on thresholds
    if tire_degradation >= DEGRADATION_THRESHOLDS["PIT_RECOMMENDED"]:
        assert result == "PIT RECOMMENDED", (
            f"For degradation {tire_degradation:.4f} >= {DEGRADATION_THRESHOLDS['PIT_RECOMMENDED']}, "
            f"expected 'PIT RECOMMENDED' but got {result!r}"
        )
    elif tire_degradation >= DEGRADATION_THRESHOLDS["MONITOR_CLOSELY"]:
        assert result == "MONITOR CLOSELY", (
            f"For degradation {tire_degradation:.4f} in range "
            f"[{DEGRADATION_THRESHOLDS['MONITOR_CLOSELY']}, {DEGRADATION_THRESHOLDS['PIT_RECOMMENDED']}), "
            f"expected 'MONITOR CLOSELY' but got {result!r}"
        )
    else:
        assert result == "STRATEGY OPTIMAL", (
            f"For degradation {tire_degradation:.4f} < {DEGRADATION_THRESHOLDS['MONITOR_CLOSELY']}, "
            f"expected 'STRATEGY OPTIMAL' but got {result!r}"
        )


# ---------------------------------------------------------------------------
# Property 8: Pit window ordering invariant
# Validates: Requirements 3.6
# ---------------------------------------------------------------------------

@given(
    num_laps=st.integers(min_value=10, max_value=70),
    degradation_values=st.lists(
        st.floats(min_value=0.0, max_value=5.0, allow_nan=False, allow_infinity=False),
        min_size=10,
        max_size=70
    ),
    compound=st.sampled_from(["SOFT", "MEDIUM", "HARD"])
)
@settings(max_examples=100)
def test_pit_window_ordering_invariant(num_laps, degradation_values, compound):
    """Property 8: find_degradation_inflection returns valid pit window with ordering invariant.
    
    For any valid degradation curve and compound, find_degradation_inflection SHALL return
    a pit window (start_lap, end_lap) where:
    - start_lap <= end_lap
    - Both values are positive integers
    - Both values are within valid race lap count (1-70)
    """
    # Truncate or pad degradation values to match num_laps
    if len(degradation_values) > num_laps:
        degradation_values = degradation_values[:num_laps]
    elif len(degradation_values) < num_laps:
        # Pad with zeros if needed
        degradation_values = degradation_values + [0.0] * (num_laps - len(degradation_values))
    
    # Create a synthetic dataframe with degradation curve
    df = pd.DataFrame({
        "lap": list(range(1, num_laps + 1)),
        "tire_degradation": degradation_values,
        "compound": [compound] * num_laps,
        "driver": ["TEST"] * num_laps,
        "GP": ["Test Circuit"] * num_laps,
        "year": [2023] * num_laps,
        "stint": [1] * num_laps
    })
    
    # Call the function under test
    start_lap, end_lap = find_degradation_inflection(df, compound)
    
    # Verify both are integers
    assert isinstance(start_lap, int), f"start_lap must be an integer, got {type(start_lap)}"
    assert isinstance(end_lap, int), f"end_lap must be an integer, got {type(end_lap)}"
    
    # Verify both are positive
    assert start_lap >= 1, f"start_lap must be positive, got {start_lap}"
    assert end_lap >= 1, f"end_lap must be positive, got {end_lap}"
    
    # Verify ordering invariant: start_lap <= end_lap
    assert start_lap <= end_lap, (
        f"Pit window ordering violated: start_lap ({start_lap}) > end_lap ({end_lap})"
    )
    
    # Verify both are within valid race lap count (1-70)
    assert 1 <= start_lap <= 70, f"start_lap must be in range [1, 70], got {start_lap}"
    assert 1 <= end_lap <= 70, f"end_lap must be in range [1, 70], got {end_lap}"



# ---------------------------------------------------------------------------
# Unit Tests for classify_tire_status at boundary values
# Validates: Requirements 3.2, 3.3, 3.4
# ---------------------------------------------------------------------------

class TestClassifyTireStatusBoundaries:
    """Tests for classify_tire_status at boundary values."""

    def test_classify_tire_status_at_0_0(self):
        """WHEN degradation is 0.0, THEN return 'STRATEGY OPTIMAL'."""
        result = classify_tire_status(0.0)
        assert result == "STRATEGY OPTIMAL"

    def test_classify_tire_status_at_0_8(self):
        """WHEN degradation is 0.8 (boundary), THEN return 'MONITOR CLOSELY'."""
        result = classify_tire_status(0.8)
        assert result == "MONITOR CLOSELY"

    def test_classify_tire_status_at_1_5(self):
        """WHEN degradation is 1.5 (boundary), THEN return 'PIT RECOMMENDED'."""
        result = classify_tire_status(1.5)
        assert result == "PIT RECOMMENDED"

    def test_classify_tire_status_at_2_0(self):
        """WHEN degradation is 2.0, THEN return 'PIT RECOMMENDED'."""
        result = classify_tire_status(2.0)
        assert result == "PIT RECOMMENDED"

    def test_classify_tire_status_just_below_0_8(self):
        """WHEN degradation is just below 0.8, THEN return 'STRATEGY OPTIMAL'."""
        result = classify_tire_status(0.79)
        assert result == "STRATEGY OPTIMAL"

    def test_classify_tire_status_just_above_0_8(self):
        """WHEN degradation is just above 0.8, THEN return 'MONITOR CLOSELY'."""
        result = classify_tire_status(0.81)
        assert result == "MONITOR CLOSELY"

    def test_classify_tire_status_just_below_1_5(self):
        """WHEN degradation is just below 1.5, THEN return 'MONITOR CLOSELY'."""
        result = classify_tire_status(1.49)
        assert result == "MONITOR CLOSELY"

    def test_classify_tire_status_just_above_1_5(self):
        """WHEN degradation is just above 1.5, THEN return 'PIT RECOMMENDED'."""
        result = classify_tire_status(1.51)
        assert result == "PIT RECOMMENDED"


# ---------------------------------------------------------------------------
# Unit Tests for get_pit_window
# Validates: Requirements 3.6
# ---------------------------------------------------------------------------

class TestGetPitWindow:
    """Tests for get_pit_window function."""

    def test_get_pit_window_returns_tuple(self, minimal_dataset):
        """WHEN getting pit window, THEN return a tuple."""
        from app_strategy_optimizer.model import get_pit_window

        result = get_pit_window(minimal_dataset, "SOFT", "Bahrain Grand Prix")

        assert isinstance(result, tuple)
        assert len(result) == 2

    def test_get_pit_window_returns_integers(self, minimal_dataset):
        """WHEN getting pit window, THEN return integers."""
        from app_strategy_optimizer.model import get_pit_window

        start, end = get_pit_window(minimal_dataset, "SOFT", "Bahrain Grand Prix")

        assert isinstance(start, int)
        assert isinstance(end, int)

    def test_get_pit_window_start_less_than_or_equal_end(self, minimal_dataset):
        """WHEN getting pit window, THEN start_lap <= end_lap."""
        from app_strategy_optimizer.model import get_pit_window

        start, end = get_pit_window(minimal_dataset, "SOFT", "Bahrain Grand Prix")

        assert start <= end

    def test_get_pit_window_returns_default_when_no_inflection(self):
        """WHEN no inflection found, THEN return default (15, 25)."""
        from app_strategy_optimizer.model import get_pit_window

        # Create a dataset with very low degradation (no inflection)
        df = pd.DataFrame({
            "driver": ["VER"] * 10,
            "GP": ["Bahrain Grand Prix"] * 10,
            "year": [2023] * 10,
            "stint": [1] * 10,
            "compound": ["SOFT"] * 10,
            "lap": list(range(1, 11)),
            "tire_degradation": [0.0] * 10,  # No degradation
        })

        start, end = get_pit_window(df, "SOFT", "Bahrain Grand Prix")

        # Should return default window
        assert (start, end) == (15, 25)

    def test_get_pit_window_both_positive(self, minimal_dataset):
        """WHEN getting pit window, THEN both values are positive."""
        from app_strategy_optimizer.model import get_pit_window

        start, end = get_pit_window(minimal_dataset, "SOFT", "Bahrain Grand Prix")

        assert start >= 1
        assert end >= 1

    def test_get_pit_window_within_race_lap_count(self, minimal_dataset):
        """WHEN getting pit window, THEN both values are within valid race lap count."""
        from app_strategy_optimizer.model import get_pit_window

        start, end = get_pit_window(minimal_dataset, "SOFT", "Bahrain Grand Prix")

        # Valid race lap count is 1-70
        assert 1 <= start <= 70
        assert 1 <= end <= 70
