# 🏎️ F1 Race Strategy Optimizer – Containerized Application

## 🚀 Overview

The F1 Race Strategy Optimizer is a multi-service analytics system designed to simulate and optimize Formula 1 race decisions. The system predicts lap times, recommends pit stop strategies, and simulates race outcomes using real-world data.

This project demonstrates the use of **containerized architecture** using Docker and deployment on AWS EC2.

---

## 🎯 Objectives

* Predict lap times using machine learning
* Analyze tire degradation and optimize pit stop timing
* Simulate full race outcomes using lap-by-lap predictions
* Deploy a scalable system using Docker containers

---

## 🧠 Key Features

* 🔹 Lap Time Prediction using ML model
* 🔹 Pit Stop Strategy Optimization
* 🔹 Race Outcome Simulation (Monte Carlo approach)
* 🔹 Interactive Streamlit dashboards
* 🔹 Multi-container deployment using Docker
* 🔹 Cloud deployment on AWS EC2

---

## 🧩 System Architecture

The system is divided into three independent applications:

1. **Lap Predictor Service**

   * Predicts lap time based on input parameters

2. **Strategy Optimizer Service**

   * Determines optimal pit stop timing

3. **Race Simulator Service**

   * Simulates entire race and predicts final standings

Each service runs in its own Docker container and is orchestrated using Docker Compose.

---

## 🛠️ Technologies Used

* **Python**
* **Streamlit** (UI)
* **Scikit-learn** (Machine Learning)
* **Pandas / NumPy** (Data Processing)
* **Plotly** (Visualization)
* **Docker & Docker Compose**
* **AWS EC2**
* **FastF1 API** (Data source)

---

## 📊 Dataset

* Source: FastF1 API
* Seasons Covered: 2023–2026
* Data Type: Lap-level race data

### Key Features:

* Driver
* Circuit
* Lap Number
* Tire Compound
* Lap Time
* Track Temperature
* Position

---

## 🤖 Machine Learning Model

* Model Used: Random Forest Regressor
* Task: Predict lap time
* Input Features:

  * Driver
  * Circuit
  * Lap
  * Tire
  * Temperature

---

## 🏎️ Applications

### 1️⃣ Lap Time Predictor

Predicts lap time dynamically based on race conditions.

---

### 2️⃣ Strategy Optimizer

Analyzes tire degradation and recommends pit stops.

---

### 3️⃣ Race Simulator

Simulates race lap-by-lap and predicts finishing positions.

---

## 🐳 Containerization

Each application is containerized using Docker.

### Benefits:

* Portability
* Consistency
* Scalability

---

## ⚙️ Docker Usage

```bash
docker-compose up -d
```

---

## ☁️ AWS Deployment

* Hosted on AWS EC2
* Uses default VPC
* Applications exposed via ports:

| Service            | Port |
| ------------------ | ---- |
| Lap Predictor      | 8501 |
| Strategy Optimizer | 8502 |
| Race Simulator     | 8503 |

---

## 🌐 Access URLs

```
http://3.84.187.77:8501
http://3.84.187.77:8502
http:/3.84.187.77:8503
```
---

## 🎯 Future Improvements

* Real-time telemetry integration
* Deep learning models
* Driver performance comparison
* Advanced race analytics

---

## 🏁 Conclusion

This project demonstrates how containerized applications can be used to build scalable, modular, and cloud-deployable systems using real-world data.
