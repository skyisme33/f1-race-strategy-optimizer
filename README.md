# F1 Race Strategy Optimizer

A multi-application platform for Formula 1 race strategy analysis and simulation. Consists of three independent Streamlit applications backed by machine learning models trained on real FastF1 telemetry data.

## Overview

The system provides three integrated applications:

1. **Lap Time Predictor** (port 8501): Predict lap times for a given driver, circuit, lap number, tire compound, and track temperature.
2. **Pit Stop Strategy Optimizer** (port 8502): Analyze tire degradation trends and receive pit stop window recommendations.
3. **Race Outcome Simulator** (port 8503): Simulate full races lap-by-lap and compute winner probabilities via Monte Carlo simulation.

All three applications share a unified master dataset (`f1_master_dataset.csv`) and premium F1-style dark UI styling.

## Prerequisites

- **Python 3.11+**
- **Docker** and **Docker Compose** (for containerized deployment)
- **FastF1 API access** (for data pipeline)

## Quick Start

### 1. Build the Master Dataset

The data pipeline fetches real F1 telemetry data from the FastF1 API and generates a unified master dataset.

```bash
python build_dataset.py
```

This will:
- Fetch race data for 2023–2026 seasons
- Extract lap-level features (driver, team, lap time, tire compound, stint, position, track temperature)
- Compute tire degradation and lap trend features
- Save output as `f1_master_dataset.csv` at the repository root

**Note:** The first run may take several minutes. Subsequent runs use cached data from the `cache/` directory.

### 2. Run Locally (Without Docker)

Install dependencies for each app:

```bash
pip install -r app_lap_predictor/requirements.txt
pip install -r app_strategy_optimizer/requirements.txt
pip install -r app_race_simulator/requirements.txt
```

Run each app in a separate terminal:

```bash
# Terminal 1: Lap Predictor
cd app_lap_predictor
streamlit run app.py --server.port=8501

# Terminal 2: Strategy Optimizer
cd app_strategy_optimizer
streamlit run app.py --server.port=8502

# Terminal 3: Race Simulator
cd app_race_simulator
streamlit run app.py --server.port=8503
```

Access the apps at:
- Lap Predictor: http://localhost:8501
- Strategy Optimizer: http://localhost:8502
- Race Simulator: http://localhost:8503

### 3. Run with Docker Compose

Build and start all three containers:

```bash
docker-compose up --build
```

This will:
- Build Docker images for all three applications
- Mount the shared `f1_master_dataset.csv` and `assets/` directory as read-only volumes
- Start all three services on ports 8501, 8502, and 8503

Access the apps at the same URLs as above.

To stop the services:

```bash
docker-compose down
```

## AWS EC2 Deployment

### Prerequisites

- AWS account with EC2 access
- Security Group configured to allow inbound traffic on ports 8501–8503

### Deployment Steps

1. **Launch an EC2 Instance**

   - AMI: Amazon Linux 2 or Ubuntu 20.04 LTS
   - Instance type: t3.medium or larger (recommended: t3.large for better performance)
   - Storage: 20 GB or more

2. **Connect to the Instance**

   ```bash
   ssh -i your-key.pem ec2-user@<EC2_PUBLIC_IP>
   ```

3. **Install Docker and Docker Compose**

   For Amazon Linux 2:
   ```bash
   sudo yum update -y
   sudo yum install -y docker
   sudo usermod -a -G docker ec2-user
   sudo systemctl start docker
   sudo systemctl enable docker
   
   # Install Docker Compose
   sudo curl -L "https://github.com/docker/compose/releases/latest/download/docker-compose-$(uname -s)-$(uname -m)" -o /usr/local/bin/docker-compose
   sudo chmod +x /usr/local/bin/docker-compose
   ```

   For Ubuntu:
   ```bash
   sudo apt-get update
   sudo apt-get install -y docker.io docker-compose
   sudo usermod -a -G docker ubuntu
   ```

4. **Clone the Repository**

   ```bash
   git clone https://github.com/your-org/f1-race-strategy-optimizer.git
   cd f1-race-strategy-optimizer
   ```

5. **Build the Master Dataset**

   ```bash
   python build_dataset.py
   ```

   This may take 5–10 minutes on the first run.

6. **Start the Services**

   ```bash
   docker-compose up -d
   ```

   Verify services are running:
   ```bash
   docker-compose ps
   ```

7. **Configure Security Group**

   In the AWS Console, add inbound rules to your Security Group:

   | Protocol | Port | Source |
   |----------|------|--------|
   | TCP | 8501 | 0.0.0.0/0 (or your IP) |
   | TCP | 8502 | 0.0.0.0/0 (or your IP) |
   | TCP | 8503 | 0.0.0.0/0 (or your IP) |

8. **Access the Applications**

   Open your browser and navigate to:
   - Lap Predictor: `http://<EC2_PUBLIC_IP>:8501`
   - Strategy Optimizer: `http://<EC2_PUBLIC_IP>:8502`
   - Race Simulator: `http://<EC2_PUBLIC_IP>:8503`

### Stopping the Services

```bash
docker-compose down
```

## Project Structure

```
f1-race-strategy-optimizer/
├── app_lap_predictor/
│   ├── app.py                 # Streamlit UI
│   ├── model.py               # ML model training and inference
│   ├── data_loader.py         # Data loading and filtering
│   ├── requirements.txt        # Python dependencies
│   └── Dockerfile             # Container configuration
├── app_strategy_optimizer/
│   ├── app.py
│   ├── model.py
│   ├── data_loader.py
│   ├── requirements.txt
│   └── Dockerfile
├── app_race_simulator/
│   ├── app.py
│   ├── model.py
│   ├── data_loader.py
│   ├── requirements.txt
│   └── Dockerfile
├── assets/
│   └── style.css              # Shared UI stylesheet
├── cache/                     # FastF1 session cache (auto-generated)
├── tests/                     # Test suite
│   ├── conftest.py
│   ├── test_build_dataset.py
│   ├── test_lap_predictor_model.py
│   ├── test_strategy_model.py
│   ├── test_race_simulator_model.py
│   ├── test_data_loaders.py
│   └── requirements.txt
├── build_dataset.py           # Data pipeline
├── f1_master_dataset.csv      # Generated master dataset
├── docker-compose.yml         # Docker Compose configuration
└── README.md                  # This file
```

## Data Pipeline

The `build_dataset.py` script orchestrates the data collection and feature engineering:

1. **Fetch Sessions**: Retrieves race data for all Grand Prix events in 2023–2026 using the FastF1 API
2. **Extract Features**: Renames columns to a standard contract and extracts track temperature
3. **Feature Engineering**: Computes tire degradation and lap trend features
4. **Clean Data**: Removes rows with missing values in required columns
5. **Save Output**: Writes the master dataset to `f1_master_dataset.csv`

### Master Dataset Schema

| Column | Type | Description |
|--------|------|-------------|
| `driver` | str | Driver abbreviation (e.g., VER) |
| `team` | str | Constructor name |
| `lap` | int | Lap number within the race |
| `lap_time` | float | Lap duration in seconds |
| `compound` | str | SOFT / MEDIUM / HARD |
| `stint` | int | Stint number (resets at pit stop) |
| `position` | int | Track position at end of lap |
| `GP` | str | Grand Prix event name |
| `year` | int | Season year |
| `track_temp` | float | Track surface temperature in °C |
| `tire_degradation` | float | Lap time delta vs. stint lap 1 |
| `lap_trend` | float | Rolling 3-lap average lap-time change |

## Testing

Run the test suite:

```bash
pytest tests/ -v
```

Run specific test modules:

```bash
pytest tests/test_build_dataset.py -v
pytest tests/test_lap_predictor_model.py -v
pytest tests/test_strategy_model.py -v
pytest tests/test_race_simulator_model.py -v
pytest tests/test_data_loaders.py -v
```

The test suite includes:
- **Unit tests** for data loading, model training, and inference
- **Property-based tests** (using Hypothesis) for correctness invariants
- **Integration tests** for the full data pipeline

## Architecture

### Three-App Design

Each application is self-contained with its own:
- ML model training and inference logic
- Data loading and filtering functions
- Streamlit UI

Applications do **not** share Python modules — each has its own copy of necessary functions for independence and deployability.

### Shared Resources

- **Master Dataset** (`f1_master_dataset.csv`): Mounted as read-only volume in Docker
- **UI Stylesheet** (`assets/style.css`): Mounted as read-only volume in Docker
- **FastF1 Cache** (`cache/`): Local directory for session caching (not containerized)

### Technology Stack

- **Data Ingestion**: FastF1 API
- **ML Models**: scikit-learn (RandomForestRegressor)
- **UI Framework**: Streamlit
- **Visualizations**: Plotly (dark theme)
- **Containerization**: Docker, Docker Compose
- **Testing**: pytest, Hypothesis (property-based testing)
- **Python**: 3.11

## Troubleshooting

### Dataset Not Found

**Error**: "Dataset not found. Please run `build_dataset.py` first."

**Solution**: Run the data pipeline from the repository root:
```bash
python build_dataset.py
```

### Port Already in Use

**Error**: "Address already in use" when starting a Streamlit app

**Solution**: Either stop the existing process or use a different port:
```bash
streamlit run app.py --server.port=8504
```

### Docker Build Fails

**Error**: "failed to solve with frontend dockerfile.v0"

**Solution**: Ensure Docker is running and you have sufficient disk space:
```bash
docker system prune -a
docker-compose up --build
```

### Slow Data Pipeline

The first run of `build_dataset.py` may take 10–15 minutes. Subsequent runs use cached data and complete in seconds.

## Contributing

Contributions are welcome. Please ensure:
- All tests pass: `pytest tests/ -v`
- Code follows PEP 8 style guidelines
- New features include unit and property-based tests

## License

[Your License Here]

## Support

For issues or questions, please open an issue on GitHub or contact the development team.
