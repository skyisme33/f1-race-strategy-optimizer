# Requirements Document

## Introduction

The Race Strategy Optimizer (F1 Intelligence System) is a multi-application platform consisting of three independent but interrelated Streamlit applications: a Lap Time Predictor, a Pit Stop Strategy Optimizer, and a Race Outcome Simulator. The system ingests real Formula 1 telemetry data via the FastF1 API across multiple seasons (2023–2026), builds a unified master dataset, and exposes machine-learning-driven insights through a premium F1-style dark dashboard UI. All three applications are containerized with Docker and deployable on AWS EC2.

The workspace already contains a prototype `app.py` (single-page Streamlit app with dummy logic), a `build_dataset.py` data pipeline, and an `assets/style.css` shared stylesheet. The new system refactors and extends these into the modular three-app architecture described below.

---

## Glossary

- **System**: The Race Strategy Optimizer platform as a whole.
- **Data_Pipeline**: The component responsible for fetching, cleaning, and persisting F1 race data from the FastF1 API into `f1_master_dataset.csv`.
- **Master_Dataset**: The unified CSV file `f1_master_dataset.csv` containing cleaned, feature-engineered lap-level records across all supported seasons and circuits.
- **Lap_Predictor**: The Streamlit application (`app_lap_predictor/`) that predicts lap times using a trained regression model.
- **Strategy_Optimizer**: The Streamlit application (`app_strategy_optimizer/`) that detects tire degradation and recommends pit stop windows.
- **Race_Simulator**: The Streamlit application (`app_race_simulator/`) that simulates a full race lap-by-lap and outputs finishing positions and winner probabilities.
- **FastF1**: The open-source Python library used to access official Formula 1 timing and telemetry data.
- **Compound**: The tire compound type: SOFT, MEDIUM, or HARD.
- **Stint**: A continuous sequence of laps on the same set of tires between pit stops.
- **Tire_Degradation**: The rate of lap-time increase per lap within a stint, used as a feature and a pit-trigger signal.
- **Lap_Trend**: The rolling average lap-time delta over a configurable window of laps.
- **KPI_Card**: A styled UI component displaying a single key metric (e.g., predicted lap time, tire status).
- **Docker_Compose**: The `docker-compose.yml` file at the repository root that orchestrates all three application containers.
- **EC2**: An AWS Elastic Compute Cloud virtual machine instance used to host the containerized applications.

---

## Requirements

### Requirement 1: Data Collection and Master Dataset Construction

**User Story:** As a data engineer, I want to collect real F1 race data across multiple seasons and store it in a unified dataset, so that all three applications have a consistent, high-quality data source.

#### Acceptance Criteria

1. WHEN the Data_Pipeline is executed, THE Data_Pipeline SHALL fetch lap-level race data for all available Grand Prix events in the years 2023, 2024, 2025, and 2026 using the FastF1 API.
2. WHEN fetching data for a Grand Prix event fails, THE Data_Pipeline SHALL log the error with the event name and year, skip that event, and continue processing remaining events.
3. THE Data_Pipeline SHALL produce a Master_Dataset containing at minimum the following columns per lap record: `driver`, `team`, `lap`, `lap_time` (in seconds), `compound`, `stint`, `position`, `GP`, `year`, and `track_temp`.
4. WHEN a lap record contains null values in any required column, THE Data_Pipeline SHALL exclude that record from the Master_Dataset.
5. THE Data_Pipeline SHALL compute and append a `tire_degradation` feature defined as the lap-time delta relative to the first lap of the same stint for each driver per race.
6. THE Data_Pipeline SHALL compute and append a `lap_trend` feature defined as the rolling 3-lap average of lap-time change for each driver per race.
7. WHEN the Master_Dataset is written to disk, THE Data_Pipeline SHALL save it as `f1_master_dataset.csv` at the repository root, overwriting any existing file.
8. THE Data_Pipeline SHALL use the local `cache/` directory to store FastF1 session cache files, preventing redundant API calls on subsequent runs.

---

### Requirement 2: Lap Time Predictor Application

**User Story:** As a race strategist, I want to predict the lap time for a given driver, circuit, lap number, tire compound, and track temperature, so that I can evaluate pace expectations before and during a race.

#### Acceptance Criteria

1. THE Lap_Predictor SHALL train a RandomForestRegressor (or gradient-boosted equivalent) model on the Master_Dataset using the features: `driver`, `team`, `GP`, `lap`, `compound`, `stint`, `track_temp`, and `tire_degradation`.
2. WHEN the Master_Dataset is absent at application startup, THE Lap_Predictor SHALL display an error message instructing the user to run the Data_Pipeline and SHALL NOT attempt to load or train the model.
3. WHEN a user selects a driver, circuit, lap number, tire compound, and track temperature via the sidebar controls, THE Lap_Predictor SHALL display the predicted lap time in seconds rounded to two decimal places within a KPI_Card.
4. THE Lap_Predictor SHALL display the model's cross-validated R² score on the training data within the UI so users can assess prediction confidence.
5. WHEN the user changes any input parameter, THE Lap_Predictor SHALL recompute and display the updated predicted lap time without requiring a page reload.
6. THE Lap_Predictor SHALL render a Plotly line chart showing historical average lap times for the selected driver and circuit across all available laps in the Master_Dataset.
7. THE Lap_Predictor SHALL apply the shared `assets/style.css` stylesheet and display team-based color theming on KPI_Cards matching the selected team.
8. THE Lap_Predictor SHALL expose its Streamlit UI on port 8501.

---

### Requirement 3: Pit Stop Strategy Optimizer Application

**User Story:** As a race engineer, I want to detect tire degradation trends and receive a recommended pit stop window, so that I can make data-driven decisions about when to bring a car in for fresh tires.

#### Acceptance Criteria

1. WHEN a user selects a driver, circuit, and tire compound, THE Strategy_Optimizer SHALL load the relevant lap records from the Master_Dataset and compute the per-lap `tire_degradation` values for that driver-circuit-compound combination.
2. WHEN the computed `tire_degradation` for the current lap exceeds 1.5 seconds above the stint baseline, THE Strategy_Optimizer SHALL display a "PIT RECOMMENDED" alert in the strategy panel.
3. WHEN the computed `tire_degradation` is between 0.8 and 1.5 seconds above the stint baseline, THE Strategy_Optimizer SHALL display a "MONITOR CLOSELY" warning in the strategy panel.
4. WHEN the computed `tire_degradation` is below 0.8 seconds above the stint baseline, THE Strategy_Optimizer SHALL display a "STRATEGY OPTIMAL" status in the strategy panel.
5. THE Strategy_Optimizer SHALL render a Plotly chart showing lap-time degradation curves per compound for the selected driver and circuit, with each compound displayed in a distinct color.
6. THE Strategy_Optimizer SHALL display the estimated optimal pit window as a lap range (e.g., "Lap 18–22") derived from the historical degradation inflection point for the selected compound at the selected circuit.
7. THE Strategy_Optimizer SHALL apply the shared `assets/style.css` stylesheet and team-based color theming.
8. THE Strategy_Optimizer SHALL expose its Streamlit UI on port 8502.

---

### Requirement 4: Race Outcome Simulator Application

**User Story:** As a team analyst, I want to simulate a full race lap-by-lap using predicted lap times for all drivers, so that I can estimate finishing positions and winner probabilities before or during a race.

#### Acceptance Criteria

1. WHEN a user selects a circuit and a starting grid order, THE Race_Simulator SHALL simulate all race laps for each driver using lap times predicted by the same model logic as the Lap_Predictor, incorporating tire compound and stint assumptions derived from historical Master_Dataset patterns for that circuit.
2. THE Race_Simulator SHALL accumulate total race time per driver across all simulated laps and derive finishing positions by ranking drivers from lowest to highest total race time.
3. WHEN the simulation completes, THE Race_Simulator SHALL display a results table showing each driver's finishing position, total race time, and number of pit stops.
4. THE Race_Simulator SHALL compute winner probability for each driver by running the simulation 100 times with randomized lap-time noise (sampled from the model's residual distribution) and reporting the percentage of simulations each driver finishes first.
5. WHEN the simulation is running, THE Race_Simulator SHALL display a progress indicator so the user knows the simulation is in progress.
6. THE Race_Simulator SHALL render a Plotly animated or static chart showing the lap-by-lap position changes for all drivers throughout the simulated race.
7. THE Race_Simulator SHALL apply the shared `assets/style.css` stylesheet and team-based color theming.
8. THE Race_Simulator SHALL expose its Streamlit UI on port 8503.

---

### Requirement 5: Modular Application Architecture

**User Story:** As a developer, I want each application to be self-contained in its own directory with a consistent internal structure, so that each can be developed, tested, and deployed independently.

#### Acceptance Criteria

1. THE System SHALL organize the three applications into the directories `app_lap_predictor/`, `app_strategy_optimizer/`, and `app_race_simulator/` at the repository root.
2. EACH application directory SHALL contain the following files: `app.py` (Streamlit entry point), `model.py` (ML model training and inference logic), `data_loader.py` (Master_Dataset loading and filtering logic), `requirements.txt` (Python dependencies), and `Dockerfile`.
3. THE System SHALL place shared UI assets in `assets/style.css` at the repository root, accessible by all three applications.
4. THE System SHALL include a `docker-compose.yml` at the repository root that defines services for all three applications with correct port mappings (8501, 8502, 8503).
5. THE System SHALL include a `README.md` at the repository root documenting setup instructions, data pipeline execution, local Docker Compose usage, and AWS EC2 deployment steps.

---

### Requirement 6: Containerization

**User Story:** As a DevOps engineer, I want each application packaged as a Docker container with a minimal image, so that the system can be reliably deployed across environments.

#### Acceptance Criteria

1. EACH application's `Dockerfile` SHALL use a Python base image no larger than `python:3.11-slim` to minimize image size.
2. EACH application's `Dockerfile` SHALL copy only the files required for that application and install dependencies from its `requirements.txt` using `pip install --no-cache-dir`.
3. EACH application's `Dockerfile` SHALL expose the correct port: 8501 for Lap_Predictor, 8502 for Strategy_Optimizer, and 8503 for Race_Simulator.
4. EACH application's `Dockerfile` SHALL define a `CMD` that launches the Streamlit app with `--server.port` set to the application's designated port and `--server.address 0.0.0.0`.
5. THE `docker-compose.yml` SHALL mount the `f1_master_dataset.csv` file and the `assets/` directory as read-only volumes into each application container so that data and styles are shared without being baked into images.
6. WHEN `docker-compose up` is executed at the repository root, THE System SHALL start all three application containers and make them accessible on their respective ports without manual intervention.

---

### Requirement 7: AWS EC2 Deployment

**User Story:** As a system administrator, I want clear deployment instructions and a deployment-ready configuration, so that I can run the full system on an AWS EC2 instance accessible over the internet.

#### Acceptance Criteria

1. THE `README.md` SHALL include step-by-step EC2 deployment instructions covering: launching an EC2 instance (Amazon Linux 2 or Ubuntu), installing Docker and Docker Compose, cloning the repository, running the Data_Pipeline to generate the Master_Dataset, and starting all containers with `docker-compose up -d`.
2. THE `README.md` SHALL specify that EC2 Security Group inbound rules must allow TCP traffic on ports 8501, 8502, and 8503 from the user's IP or `0.0.0.0/0`.
3. THE `docker-compose.yml` SHALL bind each service to `0.0.0.0` so containers are reachable via the EC2 instance's public IP address.
4. THE `README.md` SHALL document the URL pattern for accessing each application: `http://<EC2_PUBLIC_IP>:<PORT>`.

---

### Requirement 8: Shared Premium UI Styling

**User Story:** As a product owner, I want all three applications to share a consistent premium F1-style dark dashboard aesthetic, so that the system feels like a cohesive professional product.

#### Acceptance Criteria

1. THE System SHALL apply the dark background color `#0b0f19` and white foreground text as the base theme across all three applications via `assets/style.css`.
2. THE System SHALL render animated vertical telemetry line effects in the background using CSS `@keyframes` animations as defined in `assets/style.css`.
3. THE System SHALL display KPI_Cards with gradient borders (red `#ff2800` to cyan `#00ffc6`), hover lift animations, and team-based value color theming for Red Bull (`#1e5eff`), Ferrari (`#ff2800`), Mercedes (`#00d2be`), and McLaren (`#ff8700`).
4. THE System SHALL use Plotly charts with a dark theme (`plotly_dark` template) for all telemetry and strategy visualizations across all three applications.
5. THE System SHALL organize each application's UI into labeled tabs (minimum two tabs per application) to separate prediction/simulation output from telemetry charts and strategy insights.
