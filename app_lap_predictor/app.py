"""
Lap Time Predictor — Streamlit application entry point.

Loads the master F1 dataset, trains a RandomForestRegressor, and exposes
a two-tab UI:
  - Tab 1 (Prediction): sidebar controls + KPI cards
  - Tab 2 (Telemetry): historical average lap-time chart

Run from the app_lap_predictor/ directory:
    streamlit run app.py --server.port=8501

Requirements: 2.2, 2.3, 2.4, 2.5, 2.6, 2.7, 2.8, 8.1, 8.2, 8.3, 8.4, 8.5
"""

import os

import pandas as pd
import plotly.express as px
import streamlit as st

from data_loader import filter_driver_circuit, get_circuits, get_drivers, load_dataset
from model import predict_lap_time, train_model

# ---------------------------------------------------------------------------
# Page config
# ---------------------------------------------------------------------------

st.set_page_config(
    page_title="F1 Lap Time Predictor",
    page_icon="🏎️",
    layout="wide",
)

# ---------------------------------------------------------------------------
# Load shared CSS (Requirement 8.1, 8.2, 8.3)
# ---------------------------------------------------------------------------

_HERE = os.path.dirname(os.path.abspath(__file__))
CSS_PATH = os.path.join(_HERE, "..", "assets", "style.css")
if os.path.exists(CSS_PATH):
    with open(CSS_PATH) as f:
        st.markdown(f"<style>{f.read()}</style>", unsafe_allow_html=True)

# ---------------------------------------------------------------------------
# Team color map (Requirement 8.3)
# ---------------------------------------------------------------------------

TEAM_COLORS: dict[str, str] = {
    "Red Bull Racing": "#1e5eff",
    "Ferrari": "#ff2800",
    "Mercedes": "#00d2be",
    "McLaren": "#ff8700",
}
DEFAULT_COLOR = "#ffffff"

# Tire status thresholds (mirrors Strategy Optimizer — Requirement 3.2–3.4)
PIT_RECOMMENDED_THRESHOLD = 1.5
MONITOR_CLOSELY_THRESHOLD = 0.8


def classify_tire_status(tire_degradation: float) -> str:
    """Return tire status string based on degradation value."""
    if tire_degradation >= PIT_RECOMMENDED_THRESHOLD:
        return "PIT RECOMMENDED"
    if tire_degradation >= MONITOR_CLOSELY_THRESHOLD:
        return "MONITOR CLOSELY"
    return "STRATEGY OPTIMAL"


# ---------------------------------------------------------------------------
# Load dataset (Requirement 2.2)
# ---------------------------------------------------------------------------

DATASET_PATH = os.path.join(_HERE, "..", "f1_master_dataset.csv")
df = load_dataset(DATASET_PATH)

if df is None:
    st.error(
        "Dataset not found. Please run `build_dataset.py` first to generate "
        "`f1_master_dataset.csv`."
    )
    st.stop()

# ---------------------------------------------------------------------------
# Train model (cached to avoid retraining on every interaction)
# Requirement 2.1, 2.4
# ---------------------------------------------------------------------------


@st.cache_resource
def get_trained_model(dataset_path: str):
    """Load dataset and train model; cached so it only runs once per session."""
    data = load_dataset(dataset_path)
    if data is None:
        return None, None, None
    model, cv_r2, encoders = train_model(data)
    return model, cv_r2, encoders


model, cv_r2, encoders = get_trained_model(DATASET_PATH)

if model is None:
    st.error("Insufficient data to train model.")
    st.stop()

# ---------------------------------------------------------------------------
# Sidebar controls (Requirement 2.3, 2.5)
# ---------------------------------------------------------------------------

drivers = get_drivers(df)
circuits = get_circuits(df)
compounds = ["SOFT", "MEDIUM", "HARD"]

st.sidebar.title("🏎️ Lap Time Predictor")
st.sidebar.markdown("---")

selected_driver = st.sidebar.selectbox("Driver", drivers)
selected_circuit = st.sidebar.selectbox("Circuit", circuits)
selected_lap = st.sidebar.slider("Lap Number", min_value=1, max_value=70, value=20)
selected_compound = st.sidebar.selectbox("Tire Compound", compounds)
selected_track_temp = st.sidebar.slider(
    "Track Temperature (°C)", min_value=15.0, max_value=60.0, value=35.0, step=0.5
)

# Derive team from the most recent record for the selected driver
driver_rows = df[df["driver"] == selected_driver]
if not driver_rows.empty:
    selected_team = driver_rows.iloc[-1]["team"]
else:
    selected_team = "Unknown"

# Derive stint and tire_degradation from filtered data for the prediction
filtered = filter_driver_circuit(df, selected_driver, selected_circuit)
if not filtered.empty:
    avg_stint = int(filtered["stint"].median()) if "stint" in filtered.columns else 1
    avg_tire_deg = (
        float(filtered["tire_degradation"].median())
        if "tire_degradation" in filtered.columns
        else 0.0
    )
else:
    avg_stint = 1
    avg_tire_deg = 0.0

# ---------------------------------------------------------------------------
# Reactive prediction (Requirement 2.3, 2.5)
# ---------------------------------------------------------------------------

predicted_time = predict_lap_time(
    model=model,
    encoders=encoders,
    driver=selected_driver,
    team=selected_team,
    circuit=selected_circuit,
    lap=selected_lap,
    compound=selected_compound,
    stint=avg_stint,
    track_temp=selected_track_temp,
    tire_degradation=avg_tire_deg,
)

tire_status = classify_tire_status(avg_tire_deg)

# Team color for KPI value theming (Requirement 2.7, 8.3)
team_color = TEAM_COLORS.get(selected_team, DEFAULT_COLOR)

# ---------------------------------------------------------------------------
# Main header
# ---------------------------------------------------------------------------

st.title("🏎️ F1 Lap Time Predictor")
st.markdown(
    f"**Driver:** {selected_driver} &nbsp;|&nbsp; "
    f"**Circuit:** {selected_circuit} &nbsp;|&nbsp; "
    f"**Team:** {selected_team}"
)

# ---------------------------------------------------------------------------
# Tabs (Requirement 8.5)
# ---------------------------------------------------------------------------

tab_prediction, tab_telemetry = st.tabs(["🏎️ Prediction", "📊 Telemetry"])

# ── Tab 1: Prediction ──────────────────────────────────────────────────────

with tab_prediction:
    st.markdown('<div class="section-title">Prediction Results</div>', unsafe_allow_html=True)

    col1, col2, col3 = st.columns(3)

    # KPI: Predicted Lap Time (Requirement 2.3, 8.3)
    with col1:
        st.markdown(
            f"""
            <div class="kpi-card">
                <div class="kpi-title">⏱️ Predicted Lap Time</div>
                <div class="kpi-value" style="color: {team_color};">{predicted_time}s</div>
            </div>
            """,
            unsafe_allow_html=True,
        )

    # KPI: R² Score (Requirement 2.4)
    with col2:
        r2_display = f"{cv_r2:.4f}" if cv_r2 is not None else "N/A"
        r2_color = "#00ffc6" if cv_r2 is not None and cv_r2 >= 0.8 else "#ff8700"
        st.markdown(
            f"""
            <div class="kpi-card">
                <div class="kpi-title">📈 Model R² Score</div>
                <div class="kpi-value" style="color: {r2_color};">{r2_display}</div>
            </div>
            """,
            unsafe_allow_html=True,
        )

    # KPI: Tire Status (Requirement 3.2–3.4 thresholds applied here)
    with col3:
        if tire_status == "PIT RECOMMENDED":
            status_color = "#ff2800"
            status_icon = "🔴"
        elif tire_status == "MONITOR CLOSELY":
            status_color = "#ff8700"
            status_icon = "🟡"
        else:
            status_color = "#00ffc6"
            status_icon = "🟢"

        st.markdown(
            f"""
            <div class="kpi-card">
                <div class="kpi-title">{status_icon} Tire Status</div>
                <div class="kpi-value" style="color: {status_color}; font-size: 22px;">{tire_status}</div>
            </div>
            """,
            unsafe_allow_html=True,
        )

    # Spacer after KPI cards
    st.markdown("<br>", unsafe_allow_html=True)

    # Input summary
    st.markdown('<div class="section-title">Input Parameters</div>', unsafe_allow_html=True)
    param_col1, param_col2 = st.columns(2)
    with param_col1:
        st.markdown(f"- **Driver:** {selected_driver}")
        st.markdown(f"- **Team:** {selected_team}")
        st.markdown(f"- **Circuit:** {selected_circuit}")
    with param_col2:
        st.markdown(f"- **Lap:** {selected_lap}")
        st.markdown(f"- **Compound:** {selected_compound}")
        st.markdown(f"- **Track Temp:** {selected_track_temp}°C")

# ── Tab 2: Telemetry ───────────────────────────────────────────────────────

with tab_telemetry:
    st.markdown('<div class="section-title">Historical Lap Times</div>', unsafe_allow_html=True)
    st.markdown(
        f"Average lap time per lap for **{selected_driver}** at **{selected_circuit}**"
    )

    if filtered.empty:
        st.warning(
            f"No historical data found for {selected_driver} at {selected_circuit}. "
            "Try a different driver or circuit combination."
        )
    else:
        # Compute average lap time per lap number (Requirement 2.6)
        avg_lap_times = (
            filtered.groupby("lap")["lap_time"]
            .mean()
            .reset_index()
            .rename(columns={"lap_time": "avg_lap_time"})
        )

        # Plotly line chart with plotly_dark template (Requirement 8.4)
        fig = px.line(
            avg_lap_times,
            x="lap",
            y="avg_lap_time",
            title=f"{selected_driver} — Average Lap Time at {selected_circuit}",
            labels={"lap": "Lap Number", "avg_lap_time": "Avg Lap Time (s)"},
            template="plotly_dark",
            color_discrete_sequence=[team_color],
        )
        fig.update_layout(
            plot_bgcolor="rgba(0,0,0,0)",
            paper_bgcolor="rgba(0,0,0,0)",
            font_color="#ffffff",
            title_font_size=16,
            xaxis=dict(gridcolor="#1f2633"),
            yaxis=dict(gridcolor="#1f2633"),
        )
        fig.update_traces(line=dict(width=2.5))

        st.plotly_chart(fig, use_container_width=True)

        # Summary stats below the chart
        stat_col1, stat_col2, stat_col3 = st.columns(3)
        with stat_col1:
            st.metric("Fastest Lap", f"{filtered['lap_time'].min():.2f}s")
        with stat_col2:
            st.metric("Average Lap", f"{filtered['lap_time'].mean():.2f}s")
        with stat_col3:
            st.metric("Total Laps in Dataset", str(len(filtered)))
