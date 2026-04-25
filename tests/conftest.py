"""
Shared pytest fixtures and configuration for the F1 Race Strategy Optimizer test suite.

Provides:
- Minimal valid f1_master_dataset.csv DataFrame
- Sample encoder map for model testing
- Shared test data generators
"""

import pandas as pd
import pytest
from sklearn.preprocessing import LabelEncoder


@pytest.fixture(scope="session")
def minimal_dataset():
    """Return a minimal valid f1_master_dataset.csv DataFrame for testing.
    
    Contains 100 rows with all required columns and realistic values.
    """
    circuits = ["Bahrain Grand Prix", "Saudi Arabian Grand Prix", "Australian Grand Prix"]
    drivers = ["VER", "HAM", "LEC", "NOR", "SAI"]
    teams = ["Red Bull Racing", "Mercedes", "Ferrari", "McLaren", "Alfa Romeo"]
    compounds = ["SOFT", "MEDIUM", "HARD"]
    
    rows = []
    for circuit_idx, circuit in enumerate(circuits):
        for driver_idx, driver in enumerate(drivers):
            team = teams[driver_idx]
            for lap in range(1, 21):
                for stint in [1, 2]:
                    for compound in compounds:
                        rows.append({
                            "driver": driver,
                            "team": team,
                            "lap": lap,
                            "lap_time": 90.0 + (lap - 1) * 0.1 + (stint - 1) * 0.5,
                            "compound": compound,
                            "stint": stint,
                            "position": (driver_idx % 5) + 1,
                            "GP": circuit,
                            "year": 2023 + circuit_idx,
                            "track_temp": 30.0 + circuit_idx * 5,
                            "tire_degradation": (lap - 1) * 0.05,
                            "lap_trend": (lap - 1) * 0.02,
                        })
    
    return pd.DataFrame(rows)


@pytest.fixture(scope="session")
def sample_encoders(minimal_dataset):
    """Return a sample encoder map for model testing.
    
    Encodes the categorical columns from the minimal dataset.
    """
    encoders = {}
    
    for col in ["driver", "team", "GP", "compound"]:
        le = LabelEncoder()
        le.fit(minimal_dataset[col].unique())
        encoders[col] = le
    
    return encoders


@pytest.fixture
def sample_simulation_results():
    """Return a sample simulation results dictionary for testing rank_drivers."""
    return {
        "VER": {
            "total_time": 5400.0,
            "pit_stops": 2,
            "lap_times": [90.0] * 60,
        },
        "HAM": {
            "total_time": 5410.0,
            "pit_stops": 2,
            "lap_times": [90.1] * 60,
        },
        "LEC": {
            "total_time": 5420.0,
            "pit_stops": 2,
            "lap_times": [90.2] * 60,
        },
    }
