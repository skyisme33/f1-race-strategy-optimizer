# Feature: f1-race-strategy-optimizer, Property 6: Predicted lap time precision

import numpy as np
import pandas as pd
import pytest
from hypothesis import given, settings
from hypothesis import strategies as st
from sklearn.preprocessing import LabelEncoder

from app_lap_predictor.model import (
    predict_lap_time,
    train_model,
    encode_categoricals,
    FEATURES,
)

# ---------------------------------------------------------------------------
# Shared training data fixture
# ---------------------------------------------------------------------------

# Minimal training DataFrame with 10 rows so 5-fold CV has at least 2 rows per fold.
_TRAINING_DRIVERS = ["VER", "HAM", "LEC"]
_TRAINING_TEAMS = ["Red Bull Racing", "Mercedes", "Ferrari"]
_TRAINING_CIRCUITS = ["Bahrain Grand Prix", "Monaco Grand Prix"]
_TRAINING_COMPOUNDS = ["SOFT", "MEDIUM", "HARD"]

_TRAINING_DF = pd.DataFrame(
    {
        "driver": [
            "VER", "VER", "HAM", "HAM", "LEC",
            "LEC", "VER", "HAM", "LEC", "VER",
        ],
        "team": [
            "Red Bull Racing", "Red Bull Racing", "Mercedes", "Mercedes", "Ferrari",
            "Ferrari", "Red Bull Racing", "Mercedes", "Ferrari", "Red Bull Racing",
        ],
        "GP": [
            "Bahrain Grand Prix", "Bahrain Grand Prix",
            "Bahrain Grand Prix", "Monaco Grand Prix",
            "Monaco Grand Prix", "Monaco Grand Prix",
            "Monaco Grand Prix", "Bahrain Grand Prix",
            "Bahrain Grand Prix", "Monaco Grand Prix",
        ],
        "lap": [1, 2, 1, 1, 1, 2, 3, 2, 2, 4],
        "lap_time": [90.1, 90.5, 91.2, 88.3, 89.7, 90.0, 91.0, 91.5, 90.2, 92.0],
        "compound": [
            "SOFT", "SOFT", "MEDIUM", "HARD", "SOFT",
            "MEDIUM", "HARD", "SOFT", "HARD", "MEDIUM",
        ],
        "stint": [1, 1, 1, 1, 1, 1, 2, 1, 1, 2],
        "track_temp": [35.0, 35.5, 30.0, 28.0, 32.0, 32.5, 33.0, 30.5, 29.0, 34.0],
        "tire_degradation": [0.0, 0.4, 0.0, 0.0, 0.0, 0.3, 0.0, 0.5, 0.2, 0.0],
    }
)


@pytest.fixture(scope="module")
def trained_model_and_encoders():
    """Train the model once and reuse across all tests in this module."""
    model, cv_r2, encoders = train_model(_TRAINING_DF)
    return model, encoders


# ---------------------------------------------------------------------------
# Property 6: Predicted lap time precision
# Validates: Requirements 2.3
# ---------------------------------------------------------------------------

@given(
    driver=st.sampled_from(_TRAINING_DRIVERS),
    team=st.sampled_from(_TRAINING_TEAMS),
    circuit=st.sampled_from(_TRAINING_CIRCUITS),
    lap=st.integers(min_value=1, max_value=70),
    compound=st.sampled_from(_TRAINING_COMPOUNDS),
    stint=st.integers(min_value=1, max_value=5),
    track_temp=st.floats(min_value=15.0, max_value=60.0, allow_nan=False, allow_infinity=False),
    tire_degradation=st.floats(min_value=0.0, max_value=10.0, allow_nan=False, allow_infinity=False),
)
@settings(max_examples=100)
def test_predict_lap_time_precision(
    trained_model_and_encoders,
    driver,
    team,
    circuit,
    lap,
    compound,
    stint,
    track_temp,
    tire_degradation,
):
    """Property 6: predict_lap_time always returns a float rounded to exactly 2 decimal places."""
    model, encoders = trained_model_and_encoders

    result = predict_lap_time(
        model=model,
        encoders=encoders,
        driver=driver,
        team=team,
        circuit=circuit,
        lap=lap,
        compound=compound,
        stint=stint,
        track_temp=track_temp,
        tire_degradation=tire_degradation,
    )

    assert isinstance(result, float), f"Expected float, got {type(result)}"
    assert round(result, 2) == result, (
        f"Predicted lap time {result!r} is not rounded to 2 decimal places"
    )



# ---------------------------------------------------------------------------
# Unit Tests for encode_categoricals
# Validates: Requirements 2.1
# ---------------------------------------------------------------------------

class TestEncodeCategoricals:
    """Tests for encode_categoricals function."""

    def test_encode_categoricals_returns_tuple(self, minimal_dataset):
        """WHEN encoding categoricals, THEN return tuple of (df, dict)."""
        result = encode_categoricals(minimal_dataset)

        assert isinstance(result, tuple)
        assert len(result) == 2

    def test_encode_categoricals_returns_dataframe_and_dict(self, minimal_dataset):
        """WHEN encoding categoricals, THEN return DataFrame and encoder dict."""
        df_enc, encoders = encode_categoricals(minimal_dataset)

        assert isinstance(df_enc, pd.DataFrame)
        assert isinstance(encoders, dict)

    def test_encode_categoricals_adds_encoded_columns(self, minimal_dataset):
        """WHEN encoding categoricals, THEN add *_enc columns to DataFrame."""
        df_enc, encoders = encode_categoricals(minimal_dataset)

        expected_cols = ["driver_enc", "team_enc", "GP_enc", "compound_enc"]
        for col in expected_cols:
            assert col in df_enc.columns

    def test_encode_categoricals_encoder_dict_has_correct_keys(self, minimal_dataset):
        """WHEN encoding categoricals, THEN encoder dict has keys for each categorical."""
        df_enc, encoders = encode_categoricals(minimal_dataset)

        expected_keys = {"driver", "team", "GP", "compound"}
        assert set(encoders.keys()) == expected_keys

    def test_encode_categoricals_encoders_are_label_encoders(self, minimal_dataset):
        """WHEN encoding categoricals, THEN encoders are LabelEncoder instances."""
        df_enc, encoders = encode_categoricals(minimal_dataset)

        for col, encoder in encoders.items():
            assert isinstance(encoder, LabelEncoder)

    def test_encode_categoricals_preserves_original_columns(self, minimal_dataset):
        """WHEN encoding categoricals, THEN preserve original categorical columns."""
        df_enc, encoders = encode_categoricals(minimal_dataset)

        for col in ["driver", "team", "GP", "compound"]:
            assert col in df_enc.columns


# ---------------------------------------------------------------------------
# Unit Tests for train_model
# Validates: Requirements 2.1, 2.3
# ---------------------------------------------------------------------------

class TestTrainModel:
    """Tests for train_model function."""

    def test_train_model_returns_tuple(self, minimal_dataset):
        """WHEN training model, THEN return tuple of (model, r2, encoders)."""
        result = train_model(minimal_dataset)

        assert isinstance(result, tuple)
        assert len(result) == 3

    def test_train_model_r2_is_float(self, minimal_dataset):
        """WHEN training model, THEN R² score is a float."""
        model, cv_r2, encoders = train_model(minimal_dataset)

        assert isinstance(cv_r2, float)

    def test_train_model_r2_in_valid_range(self, minimal_dataset):
        """WHEN training model, THEN R² score is in [-1.0, 1.0]."""
        model, cv_r2, encoders = train_model(minimal_dataset)

        assert -1.0 <= cv_r2 <= 1.0

    def test_train_model_feature_names_match_features_constant(self, minimal_dataset):
        """WHEN training model, THEN feature names match FEATURES constant."""
        model, cv_r2, encoders = train_model(minimal_dataset)

        # The model should have been trained on FEATURES
        assert model.n_features_in_ == len(FEATURES)

    def test_train_model_encoders_dict_has_correct_keys(self, minimal_dataset):
        """WHEN training model, THEN encoders dict has keys for each categorical."""
        model, cv_r2, encoders = train_model(minimal_dataset)

        expected_keys = {"driver", "team", "GP", "compound"}
        assert set(encoders.keys()) == expected_keys


# ---------------------------------------------------------------------------
# Unit Tests for predict_lap_time
# Validates: Requirements 2.3
# ---------------------------------------------------------------------------

class TestPredictLapTime:
    """Tests for predict_lap_time function."""

    def test_predict_lap_time_returns_float(self, trained_model_and_encoders):
        """WHEN predicting lap time, THEN return a float."""
        model, encoders = trained_model_and_encoders

        result = predict_lap_time(
            model=model,
            encoders=encoders,
            driver="VER",
            team="Red Bull Racing",
            circuit="Bahrain Grand Prix",
            lap=1,
            compound="SOFT",
            stint=1,
            track_temp=30.0,
            tire_degradation=0.0,
        )

        assert isinstance(result, float)

    def test_predict_lap_time_is_rounded_to_2_decimals(self, trained_model_and_encoders):
        """WHEN predicting lap time, THEN result is rounded to 2 decimal places."""
        model, encoders = trained_model_and_encoders

        result = predict_lap_time(
            model=model,
            encoders=encoders,
            driver="VER",
            team="Red Bull Racing",
            circuit="Bahrain Grand Prix",
            lap=1,
            compound="SOFT",
            stint=1,
            track_temp=30.0,
            tire_degradation=0.0,
        )

        # Check that rounding to 2 decimals doesn't change the value
        assert round(result, 2) == result

    def test_predict_lap_time_handles_unknown_driver(self, trained_model_and_encoders):
        """WHEN predicting with unknown driver, THEN fall back to encoding 0 without raising."""
        model, encoders = trained_model_and_encoders

        # Should not raise an exception
        result = predict_lap_time(
            model=model,
            encoders=encoders,
            driver="UNKNOWN_DRIVER",
            team="Red Bull Racing",
            circuit="Bahrain Grand Prix",
            lap=1,
            compound="SOFT",
            stint=1,
            track_temp=30.0,
            tire_degradation=0.0,
        )

        assert isinstance(result, float)

    def test_predict_lap_time_handles_unknown_team(self, trained_model_and_encoders):
        """WHEN predicting with unknown team, THEN fall back to encoding 0 without raising."""
        model, encoders = trained_model_and_encoders

        # Should not raise an exception
        result = predict_lap_time(
            model=model,
            encoders=encoders,
            driver="VER",
            team="Unknown Team",
            circuit="Bahrain Grand Prix",
            lap=1,
            compound="SOFT",
            stint=1,
            track_temp=30.0,
            tire_degradation=0.0,
        )

        assert isinstance(result, float)

    def test_predict_lap_time_handles_unknown_circuit(self, trained_model_and_encoders):
        """WHEN predicting with unknown circuit, THEN fall back to encoding 0 without raising."""
        model, encoders = trained_model_and_encoders

        # Should not raise an exception
        result = predict_lap_time(
            model=model,
            encoders=encoders,
            driver="VER",
            team="Red Bull Racing",
            circuit="Unknown Circuit",
            lap=1,
            compound="SOFT",
            stint=1,
            track_temp=30.0,
            tire_degradation=0.0,
        )

        assert isinstance(result, float)

    def test_predict_lap_time_handles_unknown_compound(self, trained_model_and_encoders):
        """WHEN predicting with unknown compound, THEN fall back to encoding 0 without raising."""
        model, encoders = trained_model_and_encoders

        # Should not raise an exception
        result = predict_lap_time(
            model=model,
            encoders=encoders,
            driver="VER",
            team="Red Bull Racing",
            circuit="Bahrain Grand Prix",
            lap=1,
            compound="UNKNOWN_COMPOUND",
            stint=1,
            track_temp=30.0,
            tire_degradation=0.0,
        )

        assert isinstance(result, float)

    def test_predict_lap_time_returns_reasonable_value(self, trained_model_and_encoders):
        """WHEN predicting lap time, THEN return a reasonable value (60-200 seconds)."""
        model, encoders = trained_model_and_encoders

        result = predict_lap_time(
            model=model,
            encoders=encoders,
            driver="VER",
            team="Red Bull Racing",
            circuit="Bahrain Grand Prix",
            lap=1,
            compound="SOFT",
            stint=1,
            track_temp=30.0,
            tire_degradation=0.0,
        )

        # Lap times should be in a reasonable range (60-200 seconds)
        assert 60.0 <= result <= 200.0
