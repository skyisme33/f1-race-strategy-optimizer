import streamlit as st
import pandas as pd
import numpy as np
import os

st.set_page_config(
    page_title="F1 Race Intelligence",
    layout="wide"
)

def load_css():
    css_path = os.path.join("assets", "style.css")
    
    if os.path.exists(css_path):
        with open(css_path) as f:
            st.markdown(f"<style>{f.read()}</style>", unsafe_allow_html=True)
    else:
        st.warning("CSS not found. UI will load without styling.")

load_css()

st.markdown("""
    <h1 style='text-align:center;'>🏎️ Race Strategy Optimizer</h1>
    <p style='text-align:center; color:gray;'>
        F1 Telemetry • Strategy • Intelligence
    </p>
""", unsafe_allow_html=True)

st.sidebar.header("⚙️ Race Controls")

driver = st.sidebar.selectbox("Driver", ["VER", "HAM", "LEC", "NOR"])
team = st.sidebar.selectbox("Team", ["Red Bull", "Ferrari", "Mercedes", "McLaren"])
track = st.sidebar.selectbox("Track", ["Monaco GP", "Monza GP", "Silverstone GP"])

lap = st.sidebar.slider("Lap", 1, 70, 10)
tire = st.sidebar.selectbox("Tire", ["SOFT", "MEDIUM", "HARD"])
stint = st.sidebar.slider("Stint", 1, 5, 1)
track_temp = st.sidebar.slider("Track Temp (°C)", 20, 50, 30)

base_time = 85

degradation = lap * 0.07

tire_factor = {
    "SOFT": -1.5,
    "MEDIUM": 0,
    "HARD": 1.5
}

predicted_time = base_time + degradation + tire_factor[tire] + np.random.uniform(-0.5, 0.5)

# Strategy logic
pit = "YES" if degradation > 3 else "NO"
tire_status = "CRITICAL" if degradation > 4 else "STABLE"

def get_team_class(team):
    mapping = {
        "Red Bull": "redbull",
        "Ferrari": "ferrari",
        "Mercedes": "mercedes",
        "McLaren": "mclaren"
    }
    return mapping.get(team, "")


def kpi_card(title, value, team):
    team_class = get_team_class(team)

    st.markdown(f"""
    <div class="kpi-card">
        <div class="kpi-title">{title}</div>
        <div class="kpi-value {team_class}">{value}</div>
    </div>
    """, unsafe_allow_html=True)

tab1, tab2, tab3 = st.tabs([
    "🏁 Lap Predictor",
    "📊 Telemetry",
    "🧠 Strategy"
])

with tab1:
    st.markdown('<div class="section-title">Lap Prediction</div>', unsafe_allow_html=True)

    col1, col2, col3 = st.columns(3)

    with col1:
        kpi_card("Lap Time", f"{round(predicted_time,2)} sec", team)

    with col2:
        kpi_card("Tire Status", tire_status, team)

    with col3:
        kpi_card("Pit Stop", pit, team)

with tab2:
    st.markdown('<div class="section-title">Telemetry Analysis</div>', unsafe_allow_html=True)

    laps = list(range(1, 21))
    lap_times = [base_time + i * 0.12 for i in laps]

    df = pd.DataFrame({
        "Lap": laps,
        "Lap Time": lap_times
    })

    st.line_chart(df.set_index("Lap"))

with tab3:
    st.markdown('<div class="section-title">Strategy Insights</div>', unsafe_allow_html=True)

    if pit == "YES":
        st.error("🚨 High degradation detected. Pit recommended immediately.")
    else:
        st.success("✅ Strategy optimal. Continue current stint.")

    st.markdown("### 📌 Strategy Notes")
    st.write("- Tire degradation increasing gradually")
    st.write("- Monitor lap pace for pit window")

