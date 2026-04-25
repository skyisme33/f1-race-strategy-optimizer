# Feature: f1-race-strategy-optimizer, Property 9: Race simulation completeness
# Validates: Requirements 4.1

import pandas as pd
import pytest
from hypothesis import given, settings
from hypothesis import strategies as st

from app_race_simulator.model import simulate_race, build_lap_predictor


# ---------------------------------------------------------------------------
# Fixtures
# ---------------------------------------------------------------------------

@pytest.fixture(scope="module")
def trained_model_and_encoders():
    """Create a trained model and encoders for testing.
    
    This fixture is module-scoped to avoid retraining the model for each test case.
    """
    # Create a minimal training dataset
    circuits = [
        "Bahrain Grand Prix",
        "Saudi Arabian Grand Prix",
        "Australian Grand Prix",
        "Monaco Grand Prix",
        "Spanish Grand Prix",
    ]
    
    training_data = []
    for circuit in circuits:
        for driver_idx in range(5):
            driver = f"DRV{driver_idx:02d}"
            for lap in range(1, 11):
                for stint in [1, 2]:
                    for compound in ["SOFT", "MEDIUM", "HARD"]:
                        training_data.append({
                            "driver": driver,
                            "team": f"Team_{driver}",
                            "GP": circuit,
                            "lap": lap,
                            "compound": compound,
                            "stint": stint,
                            "track_temp": 30.0,
                            "tire_degradation": (lap - 1) * 0.05,
                            "lap_time": 90.0 + (lap - 1) * 0.1,
                        })
    
    df = pd.DataFrame(training_data)
    model, encoders = build_lap_predictor(df)
    return model, encoders


# ---------------------------------------------------------------------------
# Property 9: Race simulation completeness
# Validates: Requirements 4.1
# ---------------------------------------------------------------------------

@given(
    num_drivers=st.integers(min_value=2, max_value=20),
    circuit=st.sampled_from([
        "Bahrain Grand Prix",
        "Saudi Arabian Grand Prix",
        "Australian Grand Prix",
        "Monaco Grand Prix",
        "Spanish Grand Prix",
        "British Grand Prix",
        "Italian Grand Prix",
        "Singapore Grand Prix",
        "Japanese Grand Prix",
        "United States Grand Prix",
    ]),
)
@settings(max_examples=100, deadline=None)
def test_race_simulation_completeness(trained_model_and_encoders, num_drivers, circuit):
    """Property 9: simulate_race returns exactly n entries matching the input grid.
    
    For any valid circuit and starting grid of n drivers, simulate_race SHALL return
    a results dictionary containing exactly n entries — one per driver in the input
    grid — with no drivers added or dropped.
    """
    # Unpack the trained model and encoders
    model, encoders = trained_model_and_encoders
    
    # Generate random driver names
    driver_names = [f"DRV{i:02d}" for i in range(num_drivers)]
    
    # Create a simple strategy for all drivers
    # Each driver does a 2-stint race: 25 laps SOFT, 25 laps HARD
    strategy = {}
    for driver in driver_names:
        strategy[driver] = [
            {"stint": 1, "compound": "SOFT", "laps": 25},
            {"stint": 2, "compound": "HARD", "laps": 25},
        ]
    
    # Run the simulation
    results = simulate_race(
        model=model,
        encoders=encoders,
        circuit=circuit,
        grid_order=driver_names,
        strategy=strategy,
        noise_std=0.0,  # No noise for deterministic testing
    )
    
    # Verify the results dictionary has exactly n entries
    assert len(results) == num_drivers, (
        f"Expected {num_drivers} drivers in results, but got {len(results)}"
    )
    
    # Verify all input drivers are present in results
    result_drivers = set(results.keys())
    expected_drivers = set(driver_names)
    
    assert result_drivers == expected_drivers, (
        f"Driver mismatch. Expected: {expected_drivers}, Got: {result_drivers}. "
        f"Missing: {expected_drivers - result_drivers}, "
        f"Extra: {result_drivers - expected_drivers}"
    )
    
    # Verify each driver has the required result structure
    for driver in driver_names:
        assert driver in results, f"Driver {driver} missing from results"
        
        driver_result = results[driver]
        assert isinstance(driver_result, dict), (
            f"Result for {driver} must be a dict, got {type(driver_result)}"
        )
        
        # Check required keys
        required_keys = {"total_time", "pit_stops", "lap_times"}
        assert required_keys.issubset(driver_result.keys()), (
            f"Result for {driver} missing required keys. "
            f"Expected: {required_keys}, Got: {set(driver_result.keys())}"
        )
        
        # Verify data types
        assert isinstance(driver_result["total_time"], (int, float)), (
            f"total_time for {driver} must be numeric, got {type(driver_result['total_time'])}"
        )
        assert isinstance(driver_result["pit_stops"], int), (
            f"pit_stops for {driver} must be int, got {type(driver_result['pit_stops'])}"
        )
        assert isinstance(driver_result["lap_times"], list), (
            f"lap_times for {driver} must be list, got {type(driver_result['lap_times'])}"
        )


# ---------------------------------------------------------------------------
# Property 10: Finishing position ranking correctness
# Feature: f1-race-strategy-optimizer, Property 10: Finishing position ranking correctness
# Validates: Requirements 4.2
# ---------------------------------------------------------------------------

@given(
    results=st.dictionaries(
        keys=st.text(min_size=1, max_size=10),
        values=st.fixed_dictionaries({
            "total_time": st.floats(min_value=0.0, max_value=1e9, allow_nan=False, allow_infinity=False),
            "pit_stops": st.integers(min_value=0, max_value=10),
            "lap_times": st.lists(
                st.floats(min_value=0.0, max_value=1e6, allow_nan=False, allow_infinity=False),
                min_size=0,
                max_size=100,
            ),
        }),
        min_size=1,
        max_size=20,
    )
)
@settings(max_examples=100)
def test_finishing_position_ranking_correctness(results):
    """Property 10: rank_drivers output is sorted strictly ascending by total_time
    and length equals number of input drivers.

    For any simulation result dict, rank_drivers SHALL return a list whose length
    equals the number of input drivers and whose entries are sorted in ascending
    order of total_time (fastest driver first).
    """
    from app_race_simulator.model import rank_drivers

    ranked = rank_drivers(results)

    # Output length must equal number of input drivers
    assert len(ranked) == len(results), (
        f"Expected {len(results)} entries in ranked output, got {len(ranked)}"
    )

    # Output must be sorted ascending by total_time
    total_times = [entry[1] for entry in ranked]
    assert total_times == sorted(total_times), (
        f"Ranked output is not sorted ascending by total_time: {total_times}"
    )


# ---------------------------------------------------------------------------
# Property 11: Monte Carlo probability conservation
# Feature: f1-race-strategy-optimizer, Property 11: Monte Carlo probability conservation
# Validates: Requirements 4.4
# ---------------------------------------------------------------------------

import numpy as np
from app_race_simulator.model import run_monte_carlo


@given(
    num_drivers=st.integers(min_value=2, max_value=10),
    circuit=st.sampled_from([
        "Bahrain Grand Prix",
        "Saudi Arabian Grand Prix",
        "Australian Grand Prix",
        "Monaco Grand Prix",
        "Spanish Grand Prix",
    ]),
    noise_scale=st.floats(min_value=0.1, max_value=2.0),
)
@settings(max_examples=20, deadline=None)
def test_monte_carlo_probability_conservation(
    trained_model_and_encoders, num_drivers, circuit, noise_scale
):
    """Property 11: Monte Carlo win probabilities sum to 100.0 and each is in [0.0, 100.0].

    For any valid circuit, grid, and strategy configuration, run_monte_carlo SHALL
    return win probabilities that:
      - Sum to exactly 100.0 (±0.01)
      - Each individual probability is in the range [0.0, 100.0]

    Validates: Requirements 4.4
    """
    model, encoders = trained_model_and_encoders

    # Build a grid of drivers
    driver_names = [f"DRV{i:02d}" for i in range(num_drivers)]

    # Simple 2-stint strategy for all drivers (small lap counts to keep test fast)
    strategy = {
        driver: [
            {"stint": 1, "compound": "SOFT", "laps": 5},
            {"stint": 2, "compound": "HARD", "laps": 5},
        ]
        for driver in driver_names
    }

    # Create residuals array for noise sampling
    rng = np.random.default_rng(42)
    residuals = rng.normal(0, noise_scale, size=200)

    # Run Monte Carlo with a small n_simulations to keep the test fast
    win_probs = run_monte_carlo(
        model=model,
        encoders=encoders,
        circuit=circuit,
        grid_order=driver_names,
        strategy=strategy,
        residuals=residuals,
        n_simulations=20,
    )

    # Assert all drivers are present in the output
    assert set(win_probs.keys()) == set(driver_names), (
        f"Expected drivers {set(driver_names)}, got {set(win_probs.keys())}"
    )

    # Assert each individual probability is in [0.0, 100.0]
    for driver, prob in win_probs.items():
        assert 0.0 <= prob <= 100.0, (
            f"Win probability for {driver} is {prob}, which is outside [0.0, 100.0]"
        )

    # Assert probabilities sum to 100.0 (±0.01)
    total = sum(win_probs.values())
    assert abs(total - 100.0) <= 0.01, (
        f"Win probabilities sum to {total}, expected 100.0 (±0.01). "
        f"Individual probabilities: {win_probs}"
    )



# ---------------------------------------------------------------------------
# Unit Tests for simulate_race
# Validates: Requirements 4.1
# ---------------------------------------------------------------------------

class TestSimulateRace:
    """Tests for simulate_race function."""

    def test_simulate_race_output_keys_match_grid_order(self, trained_model_and_encoders):
        """WHEN simulating race, THEN output keys match input grid_order."""
        model, encoders = trained_model_and_encoders

        grid_order = ["DRV00", "DRV01", "DRV02"]
        strategy = {
            driver: [
                {"stint": 1, "compound": "SOFT", "laps": 25},
                {"stint": 2, "compound": "HARD", "laps": 25},
            ]
            for driver in grid_order
        }

        results = simulate_race(
            model=model,
            encoders=encoders,
            circuit="Bahrain Grand Prix",
            grid_order=grid_order,
            strategy=strategy,
            noise_std=0.0,
        )

        assert set(results.keys()) == set(grid_order)

    def test_simulate_race_returns_dict_with_required_keys(self, trained_model_and_encoders):
        """WHEN simulating race, THEN each driver result has required keys."""
        model, encoders = trained_model_and_encoders

        grid_order = ["DRV00", "DRV01"]
        strategy = {
            driver: [
                {"stint": 1, "compound": "SOFT", "laps": 25},
                {"stint": 2, "compound": "HARD", "laps": 25},
            ]
            for driver in grid_order
        }

        results = simulate_race(
            model=model,
            encoders=encoders,
            circuit="Bahrain Grand Prix",
            grid_order=grid_order,
            strategy=strategy,
            noise_std=0.0,
        )

        required_keys = {"total_time", "pit_stops", "lap_times"}
        for driver in grid_order:
            assert required_keys.issubset(results[driver].keys())

    def test_simulate_race_total_time_is_numeric(self, trained_model_and_encoders):
        """WHEN simulating race, THEN total_time is numeric."""
        model, encoders = trained_model_and_encoders

        grid_order = ["DRV00"]
        strategy = {
            "DRV00": [
                {"stint": 1, "compound": "SOFT", "laps": 25},
                {"stint": 2, "compound": "HARD", "laps": 25},
            ]
        }

        results = simulate_race(
            model=model,
            encoders=encoders,
            circuit="Bahrain Grand Prix",
            grid_order=grid_order,
            strategy=strategy,
            noise_std=0.0,
        )

        assert isinstance(results["DRV00"]["total_time"], (int, float))

    def test_simulate_race_pit_stops_is_integer(self, trained_model_and_encoders):
        """WHEN simulating race, THEN pit_stops is an integer."""
        model, encoders = trained_model_and_encoders

        grid_order = ["DRV00"]
        strategy = {
            "DRV00": [
                {"stint": 1, "compound": "SOFT", "laps": 25},
                {"stint": 2, "compound": "HARD", "laps": 25},
            ]
        }

        results = simulate_race(
            model=model,
            encoders=encoders,
            circuit="Bahrain Grand Prix",
            grid_order=grid_order,
            strategy=strategy,
            noise_std=0.0,
        )

        assert isinstance(results["DRV00"]["pit_stops"], int)

    def test_simulate_race_lap_times_is_list(self, trained_model_and_encoders):
        """WHEN simulating race, THEN lap_times is a list."""
        model, encoders = trained_model_and_encoders

        grid_order = ["DRV00"]
        strategy = {
            "DRV00": [
                {"stint": 1, "compound": "SOFT", "laps": 25},
                {"stint": 2, "compound": "HARD", "laps": 25},
            ]
        }

        results = simulate_race(
            model=model,
            encoders=encoders,
            circuit="Bahrain Grand Prix",
            grid_order=grid_order,
            strategy=strategy,
            noise_std=0.0,
        )

        assert isinstance(results["DRV00"]["lap_times"], list)


# ---------------------------------------------------------------------------
# Unit Tests for rank_drivers
# Validates: Requirements 4.2
# ---------------------------------------------------------------------------

class TestRankDrivers:
    """Tests for rank_drivers function."""

    def test_rank_drivers_returns_list(self, sample_simulation_results):
        """WHEN ranking drivers, THEN return a list."""
        from app_race_simulator.model import rank_drivers

        result = rank_drivers(sample_simulation_results)

        assert isinstance(result, list)

    def test_rank_drivers_output_length_matches_input(self, sample_simulation_results):
        """WHEN ranking drivers, THEN output length equals number of input drivers."""
        from app_race_simulator.model import rank_drivers

        result = rank_drivers(sample_simulation_results)

        assert len(result) == len(sample_simulation_results)

    def test_rank_drivers_sorted_ascending_by_total_time(self, sample_simulation_results):
        """WHEN ranking drivers, THEN output is sorted ascending by total_time."""
        from app_race_simulator.model import rank_drivers

        result = rank_drivers(sample_simulation_results)

        total_times = [entry[1] for entry in result]
        assert total_times == sorted(total_times)

    def test_rank_drivers_returns_tuples(self, sample_simulation_results):
        """WHEN ranking drivers, THEN each entry is a tuple."""
        from app_race_simulator.model import rank_drivers

        result = rank_drivers(sample_simulation_results)

        for entry in result:
            assert isinstance(entry, tuple)
            assert len(entry) == 3

    def test_rank_drivers_tuple_structure(self, sample_simulation_results):
        """WHEN ranking drivers, THEN each tuple is (driver, total_time, pit_stops)."""
        from app_race_simulator.model import rank_drivers

        result = rank_drivers(sample_simulation_results)

        for driver, total_time, pit_stops in result:
            assert isinstance(driver, str)
            assert isinstance(total_time, (int, float))
            assert isinstance(pit_stops, int)

    def test_rank_drivers_first_entry_is_fastest(self, sample_simulation_results):
        """WHEN ranking drivers, THEN first entry is the fastest driver."""
        from app_race_simulator.model import rank_drivers

        result = rank_drivers(sample_simulation_results)

        # VER has the lowest total_time (5400.0)
        assert result[0][0] == "VER"
        assert result[0][1] == 5400.0


# ---------------------------------------------------------------------------
# Unit Tests for run_monte_carlo
# Validates: Requirements 4.4
# ---------------------------------------------------------------------------

class TestRunMonteCarlo:
    """Tests for run_monte_carlo function."""

    def test_run_monte_carlo_returns_dict(self, trained_model_and_encoders):
        """WHEN running Monte Carlo, THEN return a dict."""
        model, encoders = trained_model_and_encoders

        grid_order = ["DRV00", "DRV01"]
        strategy = {
            driver: [
                {"stint": 1, "compound": "SOFT", "laps": 5},
                {"stint": 2, "compound": "HARD", "laps": 5},
            ]
            for driver in grid_order
        }

        residuals = np.random.normal(0, 0.5, size=100)

        result = run_monte_carlo(
            model=model,
            encoders=encoders,
            circuit="Bahrain Grand Prix",
            grid_order=grid_order,
            strategy=strategy,
            residuals=residuals,
            n_simulations=10,
        )

        assert isinstance(result, dict)

    def test_run_monte_carlo_keys_match_grid_order(self, trained_model_and_encoders):
        """WHEN running Monte Carlo, THEN output keys match grid_order."""
        model, encoders = trained_model_and_encoders

        grid_order = ["DRV00", "DRV01", "DRV02"]
        strategy = {
            driver: [
                {"stint": 1, "compound": "SOFT", "laps": 5},
                {"stint": 2, "compound": "HARD", "laps": 5},
            ]
            for driver in grid_order
        }

        residuals = np.random.normal(0, 0.5, size=100)

        result = run_monte_carlo(
            model=model,
            encoders=encoders,
            circuit="Bahrain Grand Prix",
            grid_order=grid_order,
            strategy=strategy,
            residuals=residuals,
            n_simulations=10,
        )

        assert set(result.keys()) == set(grid_order)

    def test_run_monte_carlo_probabilities_in_valid_range(self, trained_model_and_encoders):
        """WHEN running Monte Carlo, THEN each probability is in [0.0, 100.0]."""
        model, encoders = trained_model_and_encoders

        grid_order = ["DRV00", "DRV01"]
        strategy = {
            driver: [
                {"stint": 1, "compound": "SOFT", "laps": 5},
                {"stint": 2, "compound": "HARD", "laps": 5},
            ]
            for driver in grid_order
        }

        residuals = np.random.normal(0, 0.5, size=100)

        result = run_monte_carlo(
            model=model,
            encoders=encoders,
            circuit="Bahrain Grand Prix",
            grid_order=grid_order,
            strategy=strategy,
            residuals=residuals,
            n_simulations=10,
        )

        for driver, prob in result.items():
            assert 0.0 <= prob <= 100.0

    def test_run_monte_carlo_probabilities_sum_to_100(self, trained_model_and_encoders):
        """WHEN running Monte Carlo, THEN probabilities sum to 100.0 (±0.01)."""
        model, encoders = trained_model_and_encoders

        grid_order = ["DRV00", "DRV01"]
        strategy = {
            driver: [
                {"stint": 1, "compound": "SOFT", "laps": 5},
                {"stint": 2, "compound": "HARD", "laps": 5},
            ]
            for driver in grid_order
        }

        residuals = np.random.normal(0, 0.5, size=100)

        result = run_monte_carlo(
            model=model,
            encoders=encoders,
            circuit="Bahrain Grand Prix",
            grid_order=grid_order,
            strategy=strategy,
            residuals=residuals,
            n_simulations=10,
        )

        total = sum(result.values())
        assert abs(total - 100.0) <= 0.01
