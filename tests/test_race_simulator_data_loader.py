"""
Unit tests for app_race_simulator/data_loader.py

Tests the data loading, historical strategy extraction, and residual
computation functions for the Race Outcome Simulator.
"""

import numpy as np
import pandas as pd
import pytest
from sklearn.ensemble import RandomForestRegressor
from sklearn.preprocessing import LabelEncoder


# Import the functions to test
import sys
sys.path.insert(0, "app_race_simulator")
from data_loader import (
    load_dataset,
    get_historical_strategy,
    get_model_residuals,
)


class TestLoadDataset:
    """Tests for load_dataset function."""

    def test_load_dataset_returns_none_when_file_absent(self, tmp_path):
        """WHEN file does not exist, THEN return None."""
        nonexistent_path = tmp_path / "nonexistent.csv"
        result = load_dataset(str(nonexistent_path))
        assert result is None

    def test_load_dataset_returns_dataframe_when_file_exists(self, tmp_path):
        """WHEN file exists, THEN return DataFrame."""
        csv_path = tmp_path / "test.csv"
        df = pd.DataFrame({"driver": ["VER", "HAM"], "lap": [1, 2]})
        df.to_csv(csv_path, index=False)
        
        result = load_dataset(str(csv_path))
        assert result is not None
        assert isinstance(result, pd.DataFrame)
        assert len(result) == 2


class TestGetHistoricalStrategy:
    """Tests for get_historical_strategy function."""

    def test_returns_empty_dict_when_no_data_for_circuit(self):
        """WHEN circuit has no data, THEN return empty dict."""
        df = pd.DataFrame({
            "driver": ["VER", "HAM"],
            "GP": ["Bahrain Grand Prix", "Bahrain Grand Prix"],
            "year": [2023, 2023],
            "stint": [1, 1],
            "compound": ["SOFT", "MEDIUM"],
            "lap": [1, 1],
        })
        
        result = get_historical_strategy(df, "Monaco Grand Prix")
        assert result == {}

    def test_returns_correct_strategy_structure(self):
        """WHEN circuit has data, THEN return correct strategy dict."""
        df = pd.DataFrame({
            "driver": ["VER", "VER", "VER", "HAM", "HAM"],
            "GP": ["Bahrain Grand Prix"] * 5,
            "year": [2023] * 5,
            "stint": [1, 1, 2, 1, 1],
            "compound": ["SOFT", "SOFT", "HARD", "MEDIUM", "MEDIUM"],
            "lap": [1, 2, 1, 1, 2],
        })
        
        result = get_historical_strategy(df, "Bahrain Grand Prix")
        
        # Check structure
        assert "VER" in result
        assert "HAM" in result
        
        # Check VER has 2 stints
        assert len(result["VER"]) == 2
        
        # Check stint 1 for VER
        stint1 = next(s for s in result["VER"] if s["stint"] == 1)
        assert stint1["compound"] == "SOFT"
        assert stint1["laps"] == 2
        
        # Check stint 2 for VER
        stint2 = next(s for s in result["VER"] if s["stint"] == 2)
        assert stint2["compound"] == "HARD"
        assert stint2["laps"] == 1

    def test_uses_most_recent_year_per_driver(self):
        """WHEN driver has multiple years, THEN use most recent year."""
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

    def test_stints_are_sorted_by_stint_number(self):
        """WHEN stints are out of order, THEN return sorted by stint."""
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


class TestGetModelResiduals:
    """Tests for get_model_residuals function."""

    def test_returns_empty_array_when_dataframe_empty(self):
        """WHEN df is empty, THEN return empty array."""
        df = pd.DataFrame()
        model = RandomForestRegressor()
        encoders = {}
        
        result = get_model_residuals(df, model, encoders)
        assert isinstance(result, np.ndarray)
        assert len(result) == 0

    def test_returns_residuals_with_correct_length(self):
        """WHEN df has valid rows, THEN return residuals array of correct length."""
        # Create minimal dataset
        df = pd.DataFrame({
            "driver": ["VER", "HAM"],
            "team": ["Red Bull Racing", "Mercedes"],
            "GP": ["Bahrain Grand Prix", "Bahrain Grand Prix"],
            "lap": [1, 1],
            "compound": ["SOFT", "MEDIUM"],
            "stint": [1, 1],
            "track_temp": [30.0, 30.0],
            "tire_degradation": [0.0, 0.0],
            "lap_time": [90.0, 91.0],
        })
        
        # Create and train a simple model
        encoders = {}
        for col in ["driver", "team", "GP", "compound"]:
            le = LabelEncoder()
            le.fit(df[col])
            encoders[col] = le
            df[f"{col}_enc"] = le.transform(df[col])
        
        feature_cols = [
            "driver_enc", "team_enc", "GP_enc", "lap",
            "compound_enc", "stint", "track_temp", "tire_degradation"
        ]
        X = df[feature_cols]
        y = df["lap_time"]
        
        model = RandomForestRegressor(n_estimators=10, random_state=42)
        model.fit(X, y)
        
        # Get residuals
        result = get_model_residuals(df, model, encoders)
        
        assert isinstance(result, np.ndarray)
        assert len(result) == 2

    def test_residuals_are_actual_minus_predicted(self):
        """WHEN computing residuals, THEN residuals = actual - predicted."""
        # Create dataset with known values
        df = pd.DataFrame({
            "driver": ["VER"] * 10,
            "team": ["Red Bull Racing"] * 10,
            "GP": ["Bahrain Grand Prix"] * 10,
            "lap": list(range(1, 11)),
            "compound": ["SOFT"] * 10,
            "stint": [1] * 10,
            "track_temp": [30.0] * 10,
            "tire_degradation": [0.0, 0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9],
            "lap_time": [90.0, 90.1, 90.2, 90.3, 90.4, 90.5, 90.6, 90.7, 90.8, 90.9],
        })
        
        # Create encoders and train model
        encoders = {}
        for col in ["driver", "team", "GP", "compound"]:
            le = LabelEncoder()
            le.fit(df[col])
            encoders[col] = le
            df[f"{col}_enc"] = le.transform(df[col])
        
        feature_cols = [
            "driver_enc", "team_enc", "GP_enc", "lap",
            "compound_enc", "stint", "track_temp", "tire_degradation"
        ]
        X = df[feature_cols]
        y = df["lap_time"]
        
        model = RandomForestRegressor(n_estimators=50, random_state=42)
        model.fit(X, y)
        
        # Get residuals
        residuals = get_model_residuals(df, model, encoders)
        
        # Manually compute expected residuals
        y_pred = model.predict(X)
        expected_residuals = y.values - y_pred
        
        # Should match (within floating point tolerance)
        np.testing.assert_array_almost_equal(residuals, expected_residuals)

    def test_handles_missing_values_by_excluding_rows(self):
        """WHEN df has missing values, THEN exclude those rows from residuals."""
        df = pd.DataFrame({
            "driver": ["VER", "HAM", "LEC"],
            "team": ["Red Bull Racing", "Mercedes", "Ferrari"],
            "GP": ["Bahrain Grand Prix"] * 3,
            "lap": [1, 1, 1],
            "compound": ["SOFT", "MEDIUM", None],  # Missing compound
            "stint": [1, 1, 1],
            "track_temp": [30.0, 30.0, 30.0],
            "tire_degradation": [0.0, 0.0, 0.0],
            "lap_time": [90.0, 91.0, 92.0],
        })
        
        # Create encoders (only for non-null values)
        encoders = {}
        for col in ["driver", "team", "GP", "compound"]:
            le = LabelEncoder()
            le.fit(df[col].dropna())
            encoders[col] = le
        
        # Create a dummy model
        model = RandomForestRegressor(n_estimators=10, random_state=42)
        
        # Train on valid rows only
        df_train = df.dropna()
        for col in ["driver", "team", "GP", "compound"]:
            df_train = df_train.copy()
            df_train[f"{col}_enc"] = encoders[col].transform(df_train[col])
        
        feature_cols = [
            "driver_enc", "team_enc", "GP_enc", "lap",
            "compound_enc", "stint", "track_temp", "tire_degradation"
        ]
        X = df_train[feature_cols]
        y = df_train["lap_time"]
        model.fit(X, y)
        
        # Get residuals
        result = get_model_residuals(df, model, encoders)
        
        # Should only have 2 residuals (LEC row excluded due to null compound)
        assert len(result) == 2
