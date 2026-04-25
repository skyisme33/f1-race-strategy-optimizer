# Implementation Plan: F1 Race Strategy Optimizer

## Overview

Refactor the existing prototype into a modular three-app architecture. Each Streamlit application (`app_lap_predictor/`, `app_strategy_optimizer/`, `app_race_simulator/`) is self-contained with its own ML logic, data loader, and UI. A shared `assets/style.css` and a common `f1_master_dataset.csv` tie the apps together. All apps are containerized and orchestrated via `docker-compose.yml`.

Implementation proceeds in this order: data pipeline → shared infrastructure → Lap Predictor → Strategy Optimizer → Race Simulator → Docker/Compose → README → tests.

## Tasks

- [x] 1. Refactor the data pipeline (`build_dataset.py`)
  - [x] 1.1 Add `track_temp` extraction, column renaming, and feature engineering to `build_dataset.py`
    - Rename raw FastF1 columns to the lowercase contract: `driver`, `team`, `lap`, `lap_time`, `compound`, `stint`, `position`, `GP`, `year`, `track_temp`
    - Extract `track_temp` from `session.weather_data` (mean value per session); fill with `NaN` if absent
    - Implement `compute_tire_degradation(df)`: group by `['driver', 'GP', 'year', 'stint']`, compute lap-time delta vs. stint lap 1
    - Implement `compute_lap_trend(df)`: group by `['driver', 'GP', 'year']`, apply `rolling(3).mean()` to lap-time delta series
    - Drop rows with nulls in any required column after feature engineering
    - Log `ERROR: Skipping {GP} {year}: {exception}` on per-event failure; continue processing
    - Save output as `f1_master_dataset.csv` at repo root (overwrite if exists)
    - _Requirements: 1.1, 1.2, 1.3, 1.4, 1.5, 1.6, 1.7, 1.8_

  - [x] 1.2 Write property test for pipeline error resilience
    - **Property 1: Pipeline error resilience**
    - **Validates: Requirements 1.2**
    - Use `st.lists(st.text())` for event name lists and random failure masks; mock `fastf1.get_session` to raise on selected events; assert pipeline completes and logs exactly one error per failed event

  - [x] 1.3 Write property test for master dataset schema completeness
    - **Property 2: Master dataset schema completeness**
    - **Validates: Requirements 1.3**
    - Generate random session DataFrames with `st.data_frames()`; assert all 12 required columns are present in output

  - [x] 1.4 Write property test for null record exclusion
    - **Property 3: Null record exclusion**
    - **Validates: Requirements 1.4**
    - Generate DataFrames with random null patterns using `st.data_frames()`; assert zero nulls in required columns after cleaning

  - [x] 1.5 Write property test for tire degradation computation invariant
    - **Property 4: Tire degradation computation invariant**
    - **Validates: Requirements 1.5**
    - Use `st.lists(st.floats(min_value=60, max_value=120), min_size=1)` for lap times; assert `tire_degradation[0] == 0.0` and `tire_degradation[i] == lap_time[i] - lap_time[0]` for all `i`

  - [x] 1.6 Write property test for lap trend rolling average correctness
    - **Property 5: Lap trend rolling average correctness**
    - **Validates: Requirements 1.6**
    - Use `st.lists(st.floats(min_value=60, max_value=120), min_size=3)` for lap time sequences; assert `lap_trend[i]` matches `pandas.Series.rolling(3).mean()` applied to the delta series

- [x] 2. Checkpoint — data pipeline
  - Ensure `build_dataset.py` runs without errors on cached 2023 data and produces `f1_master_dataset.csv` with all required columns. Ask the user if questions arise.

- [x] 3. Build the Lap Time Predictor app (`app_lap_predictor/`)
  - [x] 3.1 Create `app_lap_predictor/data_loader.py`
    - Implement `load_dataset(path)`: return `pd.DataFrame` or `None` if file absent
    - Implement `get_drivers(df)`, `get_circuits(df)`, `filter_driver_circuit(df, driver, circuit)`
    - _Requirements: 2.1, 2.2_

  - [x] 3.2 Create `app_lap_predictor/model.py`
    - Define `FEATURES` and `TARGET` constants matching the design contract
    - Implement `encode_categoricals(df)`: label-encode `driver`, `team`, `GP`, `compound`; return encoded df and encoder map
    - Implement `train_model(df)`: fit `RandomForestRegressor`, run 5-fold CV, return `(model, cv_r2, encoders)`
    - Implement `predict_lap_time(model, encoders, ...)`: return float rounded to 2 decimal places; fall back to encoding `0` for unknown categories with a logged warning
    - _Requirements: 2.1, 2.3, 2.4_

  - [x] 3.3 Write property test for predicted lap time precision
    - **Property 6: Predicted lap time precision**
    - **Validates: Requirements 2.3**
    - Generate random valid feature combinations; assert `round(result, 2) == result` for all outputs of `predict_lap_time`

  - [x] 3.4 Create `app_lap_predictor/app.py`
    - Load CSS from `../assets/style.css`; display `st.error` and halt if dataset absent
    - Sidebar controls: driver, circuit, lap (1–70), compound, track temp slider
    - Tab 1 — Prediction: KPI cards for predicted time, R² score, tire status; team-based color theming
    - Tab 2 — Telemetry: Plotly line chart (`plotly_dark`) of historical average lap times for selected driver + circuit
    - Recompute prediction reactively on any input change
    - _Requirements: 2.2, 2.3, 2.4, 2.5, 2.6, 2.7, 2.8, 8.1, 8.2, 8.3, 8.4, 8.5_

  - [x] 3.5 Create `app_lap_predictor/requirements.txt`
    - Pin: `streamlit`, `pandas`, `scikit-learn`, `fastf1`, `plotly`, `numpy`
    - _Requirements: 5.2_

- [x] 4. Build the Pit Stop Strategy Optimizer app (`app_strategy_optimizer/`)
  - [x] 4.1 Create `app_strategy_optimizer/data_loader.py`
    - Implement `load_dataset(path)`: return `pd.DataFrame` or `None` if absent
    - Implement `filter_driver_circuit_compound(df, driver, circuit, compound)`
    - Implement `compute_degradation_curve(df)`: aggregate per-lap degradation across all historical stints
    - Implement `find_degradation_inflection(df, compound)`: return `(start_lap, end_lap)`; default to `(15, 25)` with logged warning if inflection not found
    - _Requirements: 3.1, 3.5, 3.6_

  - [x] 4.2 Create `app_strategy_optimizer/model.py`
    - Define `DEGRADATION_THRESHOLDS` dict (`PIT_RECOMMENDED: 1.5`, `MONITOR_CLOSELY: 0.8`)
    - Implement `classify_tire_status(tire_degradation)`: return `"PIT RECOMMENDED"`, `"MONITOR CLOSELY"`, or `"STRATEGY OPTIMAL"`
    - Implement `get_pit_window(df, compound, circuit)`: derive optimal pit window from historical degradation inflection
    - _Requirements: 3.2, 3.3, 3.4, 3.6_

  - [x] 4.3 Write property test for tire status classification correctness
    - **Property 7: Tire status classification correctness**
    - **Validates: Requirements 3.2, 3.3, 3.4**
    - Use `st.floats(min_value=0, max_value=5)` for degradation values; assert correct status string for all three threshold regions

  - [x] 4.4 Write property test for pit window ordering invariant
    - **Property 8: Pit window ordering invariant**
    - **Validates: Requirements 3.6**
    - Generate random degradation curves; assert `start_lap <= end_lap` and both values are positive integers within a valid race lap count

  - [x] 4.5 Create `app_strategy_optimizer/app.py`
    - Load CSS from `../assets/style.css`; display `st.warning` if no data for selected combination
    - Sidebar controls: driver, circuit, compound
    - Tab 1 — Strategy Panel: tire status alert (color-coded), pit window lap range display
    - Tab 2 — Degradation Chart: Plotly multi-line chart (`plotly_dark`) of degradation curves per compound in distinct colors
    - _Requirements: 3.1, 3.2, 3.3, 3.4, 3.5, 3.6, 3.7, 3.8, 8.1, 8.2, 8.3, 8.4, 8.5_

  - [x] 4.6 Create `app_strategy_optimizer/requirements.txt`
    - Pin: `streamlit`, `pandas`, `scikit-learn`, `fastf1`, `plotly`, `numpy`
    - _Requirements: 5.2_

- [x] 5. Build the Race Outcome Simulator app (`app_race_simulator/`)
  - [x] 5.1 Create `app_race_simulator/data_loader.py`
    - Implement `load_dataset(path)`: return `pd.DataFrame` or `None` if absent
    - Implement `get_historical_strategy(df, circuit)`: return `{driver: [{"stint": N, "compound": X, "laps": N}, ...]}` per-driver stint patterns
    - Implement `get_model_residuals(df, model, encoders)`: return array of prediction residuals for Monte Carlo noise sampling
    - _Requirements: 4.1, 4.4_

  - [x] 5.2 Create `app_race_simulator/model.py`
    - Implement `build_lap_predictor(df)`: same training logic as `app_lap_predictor/model.py` (self-contained copy)
    - Implement `simulate_race(model, encoders, circuit, grid_order, strategy, noise_std)`: simulate all laps for all drivers; return `{driver: {"total_time": float, "pit_stops": int, "lap_times": list[float]}}`; use circuit-average lap times as fallback for drivers with no historical data (log warning)
    - Implement `rank_drivers(results)`: return list of `(driver, total_time, pit_stops)` sorted ascending by `total_time` (stable sort)
    - Implement `run_monte_carlo(model, encoders, circuit, grid_order, strategy, residuals, n_simulations=100)`: run 100 simulations with randomized noise; return `{driver: win_probability_percentage}`; normalize to uniform if all-zero (log warning)
    - _Requirements: 4.1, 4.2, 4.3, 4.4_

  - [x] 5.3 Write property test for race simulation completeness
    - **Property 9: Race simulation completeness**
    - **Validates: Requirements 4.1**
    - Generate random grids of 2–20 drivers and random circuits; assert `simulate_race` returns exactly `n` entries matching the input grid

  - [x] 5.4 Write property test for finishing position ranking correctness
    - **Property 10: Finishing position ranking correctness**
    - **Validates: Requirements 4.2**
    - Generate random simulation result dicts; assert `rank_drivers` output is sorted strictly ascending by `total_time` and length equals number of input drivers

  - [x] 5.5 Write property test for Monte Carlo probability conservation
    - **Property 11: Monte Carlo probability conservation**
    - **Validates: Requirements 4.4**
    - Generate random valid circuit/grid/strategy configs; assert sum of all win probabilities equals 100.0 (±0.01) and each probability is in [0.0, 100.0]

  - [x] 5.6 Create `app_race_simulator/app.py`
    - Load CSS from `../assets/style.css`; display `st.error` and halt if dataset absent
    - Sidebar controls: circuit selector, grid order input (multiselect or text input)
    - Tab 1 — Simulation Results: "Run Simulation" button, `st.progress` bar during Monte Carlo, results table (position / driver / total time / pit stops), winner probability bar chart (Plotly dark)
    - Tab 2 — Race Positions: Plotly line chart of lap-by-lap position changes for all drivers
    - _Requirements: 4.1, 4.2, 4.3, 4.4, 4.5, 4.6, 4.7, 4.8, 8.1, 8.2, 8.3, 8.4, 8.5_

  - [x] 5.7 Create `app_race_simulator/requirements.txt`
    - Pin: `streamlit`, `pandas`, `scikit-learn`, `fastf1`, `plotly`, `numpy`
    - _Requirements: 5.2_

- [x] 6. Checkpoint — all three apps
  - Ensure all three apps import cleanly and `data_loader.py` functions return correct types when given a valid `f1_master_dataset.csv`. Ensure all tests pass. Ask the user if questions arise.

- [x] 7. Update shared UI stylesheet (`assets/style.css`)
  - Remove duplicate CSS blocks present in the current file (duplicate `@keyframes moveLines` and `.stApp::before/after` blocks)
  - Verify all required classes are present: `.kpi-card`, `.kpi-title`, `.kpi-value`, `.redbull`, `.ferrari`, `.mercedes`, `.mclaren`, `.section-title`, sidebar and button styles, scrollbar styles
  - _Requirements: 8.1, 8.2, 8.3_

- [ ] 8. Create Docker configuration
  - [x] 8.1 Create `app_lap_predictor/Dockerfile`
    - Base image: `python:3.11-slim`
    - Copy only `app.py`, `model.py`, `data_loader.py`, `requirements.txt`
    - `RUN pip install --no-cache-dir -r requirements.txt`
    - `EXPOSE 8501`
    - `CMD ["streamlit", "run", "app.py", "--server.port=8501", "--server.address=0.0.0.0"]`
    - _Requirements: 6.1, 6.2, 6.3, 6.4_

  - [x] 8.2 Create `app_strategy_optimizer/Dockerfile`
    - Base image: `python:3.11-slim`; expose port 8502; CMD with `--server.port=8502`
    - _Requirements: 6.1, 6.2, 6.3, 6.4_

  - [x] 8.3 Create `app_race_simulator/Dockerfile`
    - Base image: `python:3.11-slim`; expose port 8503; CMD with `--server.port=8503`
    - _Requirements: 6.1, 6.2, 6.3, 6.4_

  - [x] 8.4 Create `docker-compose.yml` at repo root
    - Define three services: `lap_predictor` (port 8501), `strategy_optimizer` (port 8502), `race_simulator` (port 8503)
    - Each service binds to `0.0.0.0`
    - Mount `./f1_master_dataset.csv` and `./assets/` as read-only volumes into each container
    - _Requirements: 5.4, 6.5, 6.6, 7.3_

- [x] 9. Create `README.md`
  - Document: project overview, prerequisites, running `build_dataset.py`, local `docker-compose up` usage, EC2 deployment steps (launch instance, install Docker + Compose, clone repo, run pipeline, `docker-compose up -d`), Security Group inbound rules for ports 8501–8503, URL pattern `http://<EC2_PUBLIC_IP>:<PORT>`
  - _Requirements: 5.5, 7.1, 7.2, 7.4_

- [x] 10. Set up test infrastructure and write unit tests
  - [x] 10.1 Create `tests/` directory with `conftest.py` and shared fixtures
    - Add `pytest.ini` or `pyproject.toml` test config at repo root
    - Create `tests/requirements.txt` with pinned: `pytest>=7.4.0`, `hypothesis>=6.100.0`, `pandas>=2.0.0`, `scikit-learn>=1.3.0`, `numpy>=1.24.0`
    - Add shared fixtures: minimal valid `f1_master_dataset.csv` DataFrame, sample encoder map
    - _Requirements: 5.2_

  - [x] 10.2 Create `tests/test_build_dataset.py` with unit tests for the data pipeline
    - Test `compute_tire_degradation`: first lap of each stint has `tire_degradation == 0.0`
    - Test `compute_lap_trend`: output matches manual rolling mean calculation
    - Test `fetch_season_data` with mocked FastF1: verify CSV columns and error logging
    - Test null exclusion: rows with nulls in required columns are dropped
    - _Requirements: 1.2, 1.3, 1.4, 1.5, 1.6_

  - [x] 10.3 Create `tests/test_lap_predictor_model.py` with unit tests for `app_lap_predictor/model.py`
    - Test `encode_categoricals`: returns encoded df and dict of encoders
    - Test `train_model`: R² is a float in `[-1.0, 1.0]`; feature names match `FEATURES`
    - Test `predict_lap_time`: returns float; unknown category falls back to `0` without raising
    - _Requirements: 2.1, 2.3_

  - [x] 10.4 Create `tests/test_strategy_model.py` with unit tests for `app_strategy_optimizer/model.py`
    - Test `classify_tire_status` at boundary values: `0.0`, `0.8`, `1.5`, `2.0`
    - Test `get_pit_window`: returns `(start, end)` with `start <= end`; returns default `(15, 25)` when no inflection found
    - _Requirements: 3.2, 3.3, 3.4, 3.6_

  - [x] 10.5 Create `tests/test_race_simulator_model.py` with unit tests for `app_race_simulator/model.py`
    - Test `simulate_race`: output keys match input `grid_order`
    - Test `rank_drivers`: output is sorted ascending by `total_time`
    - Test `run_monte_carlo`: probabilities sum to 100.0 (±0.01)
    - _Requirements: 4.1, 4.2, 4.4_

  - [x] 10.6 Create `tests/test_data_loaders.py` with unit tests for all three `data_loader.py` modules
    - Test `load_dataset` returns `None` when file is absent
    - Test `filter_driver_circuit` returns only rows matching driver + circuit
    - Test `get_historical_strategy` returns correct dict structure
    - _Requirements: 2.2, 3.1, 4.1_

- [x] 11. Final checkpoint — full system
  - Ensure all tests pass (`pytest tests/`). Verify `docker-compose.yml` parses correctly. Ask the user if questions arise.

## Notes

- Tasks marked with `*` are optional and can be skipped for a faster MVP
- Each task references specific requirements for traceability
- Property tests use `@settings(max_examples=100)` and are annotated with `# Feature: f1-race-strategy-optimizer, Property {N}: {property_text}`
- The three app directories are fully self-contained — no shared Python modules between them
- `f1_master_dataset.csv` and `assets/style.css` are shared via Docker volume mounts, not baked into images
- Unknown categories at inference time fall back to encoding `0` with a logged warning (not an exception)
