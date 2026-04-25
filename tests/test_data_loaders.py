"""
Unit tests for all three data_loader.py modules.

Tests the data loading, filtering, and strategy extraction functions
across app_lap_predictor, app_strategy_optimizer, and app_race_simulator.

Validates: Requirements 2.2, 3.1, 4.1
"""

import os
import tempfile

import pandas as pd
import pytest


# ---------------------------------------------------------------------------
# Test app_lap_predictor/data_loader.py
# ---------------------------------------------------------------------------

class TestLapPredictorDataLoader:
    """Tests for app_lap_predictor/data_loader.py"""

    def test_load_dataset_returns_none_when_file_absent(self):
        """WHEN file does not exist, THEN return None."""
        from app_lap_predictor.data_loader import load_dataset

        result = load_dataset("/nonexistent/path/to/file.csv")
        assert result is None

    def test_load_dataset_returns_dataframe_when_file_exists(self, tmp_path):
        """WHEN file exists, THEN return DataFrame."""
        from app_lap_predictor.data_loader import load_dataset

        csv_path = tmp_path / "test.csv"
        df = pd.DataFrame({
            "driver": ["VER", "HAM"],
            "team": ["Red Bull Racing", "Mercedes"],
            "lap": [1, 2],
            "lap_time": [90.0, 91.0],
            "compound": ["SOFT", "MEDIUM"],
            "stint": [1, 1],
            "position": [1, 2],
            "GP": ["Bahrain Grand Prix", "Bahrain Grand Prix"],
            "year": [2023, 2023],
            "track_temp": [30.0, 30.0],
            "tire_degradation": [0.0, 0.1],
            "lap_trend": [0.0, 0.05],
        })
        df.to_csv(csv_path, index=False)

        result = load_dataset(str(csv_path))
        assert result is not None
        assert isinstance(result, pd.DataFrame)
        assert len(result) == 2

    def test_filter_driver_circuit_returns_matching_rows(self, minimal_dataset):
        """WHEN filtering by driver and circuit, THEN return only matching rows."""
        from app_lap_predictor.data_loader import filter_driver_circuit

        driver = "VER"
        circuit = "Bahrain Grand Prix"

        result = filter_driver_circuit(minimal_dataset, driver, circuit)

        # All rows should match the driver and circuit
        assert all(result["driver"] == driver)
        assert all(result["GP"] == circuit)

    def test_filter_driver_circuit_returns_empty_when_no_match(self, minimal_dataset):
        """WHEN no rows match, THEN return empty DataFrame."""
        from app_lap_predictor.data_loader import filter_driver_circuit

        result = filter_driver_circuit(minimal_dataset, "NONEXISTENT", "NONEXISTENT")

        assert isinstance(result, pd.DataFrame)
        assert len(result) == 0

    def test_filter_driver_circuit_resets_index(self, minimal_dataset):
        """WHEN filtering, THEN reset index to 0-based."""
        from app_lap_predictor.data_loader import filter_driver_circuit

        result = filter_driver_circuit(minimal_dataset, "VER", "Bahrain Grand Prix")

        # Index should start at 0
        assert result.index[0] == 0
        assert list(result.index) == list(range(len(result)))


# ---------------------------------------------------------------------------
# Test app_strategy_optimizer/data_loader.py
# ---------------------------------------------------------------------------

class TestStrategyOptimizerDataLoader:
    """Tests for app_strategy_optimizer/data_loader.py"""

    def test_load_dataset_returns_none_when_file_absent(self):
        """WHEN file does not exist, THEN return None."""
        from app_strategy_optimizer.data_loader import load_dataset

        result = load_dataset("/nonexistent/path/to/file.csv")
        assert result is None

    def test_load_dataset_returns_dataframe_when_file_exists(self, tmp_path):
        """WHEN file exists, THEN return DataFrame."""
        from app_strategy_optimizer.data_loader import load_dataset

        csv_path = tmp_path / "test.csv"
        df = pd.DataFrame({
            "driver": ["VER"],
            "team": ["Red Bull Racing"],
            "lap": [1],
            "lap_time": [90.0],
            "compound": ["SOFT"],
            "stint": [1],
            "position": [1],
            "GP": ["Bahrain Grand Prix"],
            "year": [2023],
            "track_temp": [30.0],
            "tire_degradation": [0.0],
            "lap_trend": [0.0],
        })
        df.to_csv(csv_path, index=False)

        result = load_dataset(str(csv_path))
        assert result is not None
        assert isinstance(result, pd.DataFrame)
        assert len(result) == 1

    def test_filter_driver_circuit_compound_returns_matching_rows(self, minimal_dataset):
        """WHEN filtering by driver, circuit, and compound, THEN return only matching rows."""
        from app_strategy_optimizer.data_loader import filter_driver_circuit_compound

        driver = "VER"
        circuit = "Bahrain Grand Prix"
        compound = "SOFT"

        result = filter_driver_circuit_compound(minimal_dataset, driver, circuit, compound)

        # All rows should match the driver, circuit, and compound
        assert all(result["driver"] == driver)
        assert all(result["GP"] == circuit)
        assert all(result["compound"] == compound)

    def test_filter_driver_circuit_compound_returns_empty_when_no_match(self, minimal_dataset):
        """WHEN no rows match, THEN return empty DataFrame."""
        from app_strategy_optimizer.data_loader import filter_driver_circuit_compound

        result = filter_driver_circuit_compound(
            minimal_dataset, "NONEXISTENT", "NONEXISTENT", "NONEXISTENT"
        )

        assert isinstance(result, pd.DataFrame)
        assert len(result) == 0


# ---------------------------------------------------------------------------
# Test app_race_simulator/data_loader.py
# ---------------------------------------------------------------------------

class TestRaceSimulatorDataLoader:
    """Tests for app_race_simulator/data_loader.py"""

    def test_load_dataset_returns_none_when_file_absent(self):
        """WHEN file does not exist, THEN return None."""
        from app_race_simulator.data_loader import load_dataset

        result = load_dataset("/nonexistent/path/to/file.csv")
        assert result is None

    def test_load_dataset_returns_dataframe_when_file_exists(self, tmp_path):
        """WHEN file exists, THEN return DataFrame."""
        from app_race_simulator.data_loader import load_dataset

        csv_path = tmp_path / "test.csv"
        df = pd.DataFrame({
            "driver": ["VER", "HAM"],
            "team": ["Red Bull Racing", "Mercedes"],
            "lap": [1, 1],
            "lap_time": [90.0, 91.0],
            "compound": ["SOFT", "MEDIUM"],
            "stint": [1, 1],
            "position": [1, 2],
            "GP": ["Bahrain Grand Prix", "Bahrain Grand Prix"],
            "year": [2023, 2023],
            "track_temp": [30.0, 30.0],
            "tire_degradation": [0.0, 0.0],
            "lap_trend": [0.0, 0.0],
        })
        df.to_csv(csv_path, index=False)

        result = load_dataset(str(csv_path))
        assert result is not None
        assert isinstance(result, pd.DataFrame)
        assert len(result) == 2

    def test_get_historical_strategy_returns_empty_dict_when_no_data(self):
        """WHEN circuit has no data, THEN return empty dict."""
        from app_race_simulator.data_loader import get_historical_strategy

        df = pd.DataFrame({
            "driver": ["VER"],
            "GP": ["Bahrain Grand Prix"],
            "year": [2023],
            "stint": [1],
            "compound": ["SOFT"],
            "lap": [1],
        })

        result = get_historical_strategy(df, "Monaco Grand Prix")
        assert result == {}

    def test_get_historical_strategy_returns_correct_structure(self):
        """WHEN circuit has data, THEN return correct strategy dict structure."""
        from app_race_simulator.data_loader import get_historical_strategy

        df = pd.DataFrame({
            "driver": ["VER", "VER", "VER", "HAM", "HAM"],
            "GP": ["Bahrain Grand Prix"] * 5,
            "year": [2023] * 5,
            "stint": [1, 1, 2, 1, 1],
            "compound": ["SOFT", "SOFT", "HARD", "MEDIUM", "MEDIUM"],
            "lap": [1, 2, 1, 1, 2],
        })

        result = get_historical_strategy(df, "Bahrain Grand Prix")

        # Check structure: should have drivers as keys
        assert "VER" in result
        assert "HAM" in result

        # Check VER has 2 stints
        assert len(result["VER"]) == 2

        # Check each stint has required keys
        for stint in result["VER"]:
            assert "stint" in stint
            assert "compound" in stint
            assert "laps" in stint

        # Check VER stint 1
        stint1 = next(s for s in result["VER"] if s["stint"] == 1)
        assert stint1["compound"] == "SOFT"
        assert stint1["laps"] == 2

        # Check VER stint 2
        stint2 = next(s for s in result["VER"] if s["stint"] == 2)
        assert stint2["compound"] == "HARD"
        assert stint2["laps"] == 1

    def test_get_historical_strategy_uses_most_recent_year(self):
        """WHEN driver has multiple years, THEN use most recent year."""
        from app_race_simulator.data_loader import get_historical_strategy

        df = pd.DataFrame({
            "driver": ["VER", "VER", "VER", "VER"],
            "GP": ["Bahrain Grand Prix"] * 4,
            "year": [2023, 2023, 2024, 2024],
            "stint": [1, 2, 1, 2],
            "compound": ["SOFT", "HARD", "MEDIUM", "HARD"],
            "lap": [1, 1, 1, 1],
        })

        result = get_historical_strategy(df, "Bahrain Grand Prix")

        # Should only have 2024 data (MEDIUM + HARD)
        assert len(result["VER"]) == 2
        compounds = [s["compound"] for s in result["VER"]]
        assert "MEDIUM" in compounds
        assert "HARD" in compounds
        assert "SOFT" not in compounds

    def test_get_historical_strategy_stints_sorted_by_stint_number(self):
        """WHEN stints are out of order, THEN return sorted by stint."""
        from app_race_simulator.data_loader import get_historical_strategy

        df = pd.DataFrame({
            "driver": ["VER"] * 3,
            "GP": ["Bahrain Grand Prix"] * 3,
            "year": [2023] * 3,
            "stint": [2, 1, 3],
            "compound": ["HARD", "SOFT", "MEDIUM"],
            "lap": [1, 1, 1],
        })

        result = get_historical_strategy(df, "Bahrain Grand Prix")

        stint_numbers = [s["stint"] for s in result["VER"]]
        assert stint_numbers == [1, 2, 3]
