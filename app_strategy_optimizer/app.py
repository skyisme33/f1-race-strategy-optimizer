"""
Pit Stop Strategy Optimizer — Streamlit application entry point.

Loads the master F1 dataset, computes tire degradation trends, and exposes
a two-tab UI:
  - Tab 1 (Strategy Panel): tire status alert + pit window recommendation
  - Tab 2 (Degradation Chart): multi-compound degradation curves

Run from the app_strategy_optimizer/ directory:
    streamlit run app.py --server.port=8502

Requirements: 3.1, 3.2, 3.3, 3.4, 3.5, 3.6, 3.7, 3.8, 8.1, 8.2, 8.3, 8.4, 8.5
"""

import os

import pandas as pd
import plotly.graph_objects as go
import streamlit as st

from data_loader import (
    compute_degradation_curve,
    filter_driver_circuit_compound,
    load_dataset,
)
from model import classify_tire_status, get_pit_window

# ---------------------------------------------------------------------------
# Page config
# ---------------------------------------------------------------------------

st.set_page_config(
    page_title="F1 Strategy Optimizer",
    page_icon="🏁",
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

# Compound colors for degradation chart (Requirement 3.5)
COMPOUND_COLORS: dict[str, str] = {
    "SOFT": "#ff2800",      # Red
    "MEDIUM": "#ff8700",    # Orange
    "HARD": "#ffffff",      # White
}

# ---------------------------------------------------------------------------
# Load dataset (Requirement 3.1)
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
# Helper functions
# ---------------------------------------------------------------------------


def get_drivers(data: pd.DataFrame) -> list[str]:
    """Return sorted list of unique drivers."""
    return sorted(data["driver"].unique().tolist())


def get_circuits(data: pd.DataFrame) -> list[str]:
    """Return sorted list of unique circuits."""
    return sorted(data["GP"].unique().tolist())


def get_team_for_driver(data: pd.DataFrame, driver: str) -> str:
    """Return the most recent team for the given driver."""
    driver_rows = data[data["driver"] == driver]
    if not driver_rows.empty:
        return driver_rows.iloc[-1]["team"]
    return "Unknown"


# ---------------------------------------------------------------------------
# Sidebar controls (Requirement 3.1)
# ---------------------------------------------------------------------------

drivers = get_drivers(df)
circuits = get_circuits(df)
compounds = ["SOFT", "MEDIUM", "HARD"]

st.sidebar.title("🏁 Strategy Optimizer")
st.sidebar.markdown("---")

selected_driver = st.sidebar.selectbox("Driver", drivers)
selected_circuit = st.sidebar.selectbox("Circuit", circuits)
selected_compound = st.sidebar.selectbox("Tire Compound", compounds)

# Derive team for color theming
selected_team = get_team_for_driver(df, selected_driver)
team_color = TEAM_COLORS.get(selected_team, DEFAULT_COLOR)

# ---------------------------------------------------------------------------
# Filter data for selected combination (Requirement 3.1)
# ---------------------------------------------------------------------------

filtered = filter_driver_circuit_compound(
    df, selected_driver, selected_circuit, selected_compound
)

# ---------------------------------------------------------------------------
# Main header
# ---------------------------------------------------------------------------

st.title("🏁 F1 Pit Stop Strategy Optimizer")
st.markdown(
    f"**Driver:** {selected_driver} &nbsp;|&nbsp; "
    f"**Circuit:** {selected_circuit} &nbsp;|&nbsp; "
    f"**Team:** {selected_team}"
)

# ---------------------------------------------------------------------------
# Tabs (Requirement 8.5)
# ---------------------------------------------------------------------------

tab_strategy, tab_degradation = st.tabs(["🏁 Strategy Panel", "📉 Degradation Chart"])

# ── Tab 1: Strategy Panel ──────────────────────────────────────────────────

with tab_strategy:
    st.markdown('<div class="section-title">Tire Strategy Analysis</div>', unsafe_allow_html=True)

    # Check if data exists for selected combination (Requirement 3.1)
    if filtered.empty:
        st.warning(
            f"⚠️ No historical data for **{selected_driver}** at **{selected_circuit}** "
            f"on **{selected_compound}** compound. Try a different combination."
        )
    else:
        # Compute current tire degradation (use median from historical data)
        current_degradation = float(filtered["tire_degradation"].median())

        # Classify tire status (Requirement 3.2, 3.3, 3.4)
        tire_status = classify_tire_status(current_degradation)

        # Get pit window (Requirement 3.6)
        pit_window_start, pit_window_end = get_pit_window(
            df, selected_compound, selected_circuit
        )

        # Display tire status alert with color coding
        col1, col2 = st.columns([1, 1])

        with col1:
            # Tire status KPI card
            if tire_status == "PIT RECOMMENDED":
                status_color = "#ff2800"
                status_icon = "🔴"
                status_bg = "rgba(255, 40, 0, 0.1)"
            elif tire_status == "MONITOR CLOSELY":
                status_color = "#ff8700"
                status_icon = "🟡"
                status_bg = "rgba(255, 135, 0, 0.1)"
            else:
                status_color = "#00ffc6"
                status_icon = "🟢"
                status_bg = "rgba(0, 255, 198, 0.1)"

            st.markdown(
                f"""
                <div class="kpi-card" style="background: {status_bg};">
                    <div class="kpi-title">{status_icon} Tire Status</div>
                    <div class="kpi-value" style="color: {status_color}; font-size: 28px;">
                        {tire_status}
                    </div>
                    <div style="margin-top: 10px; font-size: 14px; color: #aaa;">
                        Current Degradation: {current_degradation:.2f}s
                    </div>
                </div>
                """,
                unsafe_allow_html=True,
            )

        with col2:
            # Pit window KPI card (Requirement 3.6)
            st.markdown(
                f"""
                <div class="kpi-card">
                    <div class="kpi-title">🔧 Optimal Pit Window</div>
                    <div class="kpi-value" style="color: {team_color};">
                        Lap {pit_window_start}–{pit_window_end}
                    </div>
                    <div style="margin-top: 10px; font-size: 14px; color: #aaa;">
                        Compound: {selected_compound}
                    </div>
                </div>
                """,
                unsafe_allow_html=True,
            )

        # Spacer
        st.markdown("<br>", unsafe_allow_html=True)

        # Strategy recommendations
        st.markdown('<div class="section-title">Strategy Recommendations</div>', unsafe_allow_html=True)

        if tire_status == "PIT RECOMMENDED":
            st.error(
                f"🔴 **Immediate Action Required:** Tire degradation has exceeded 1.5s. "
                f"Recommend pitting within the next few laps (Lap {pit_window_start}–{pit_window_end})."
            )
        elif tire_status == "MONITOR CLOSELY":
            st.warning(
                f"🟡 **Monitor Situation:** Tire degradation is approaching critical levels (0.8–1.5s). "
                f"Prepare for pit stop in window: Lap {pit_window_start}–{pit_window_end}."
            )
        else:
            st.success(
                f"🟢 **Strategy Optimal:** Tires are performing well. "
                f"Continue monitoring. Planned pit window: Lap {pit_window_start}–{pit_window_end}."
            )

        # Additional metrics
        st.markdown("<br>", unsafe_allow_html=True)
        st.markdown('<div class="section-title">Historical Performance</div>', unsafe_allow_html=True)

        metric_col1, metric_col2, metric_col3 = st.columns(3)
        with metric_col1:
            avg_deg = filtered["tire_degradation"].mean()
            st.metric("Avg Degradation", f"{avg_deg:.2f}s")
        with metric_col2:
            max_deg = filtered["tire_degradation"].max()
            st.metric("Max Degradation", f"{max_deg:.2f}s")
        with metric_col3:
            total_laps = len(filtered)
            st.metric("Historical Laps", str(total_laps))

# ── Tab 2: Degradation Chart ───────────────────────────────────────────────

with tab_degradation:
    st.markdown('<div class="section-title">Tire Degradation Curves</div>', unsafe_allow_html=True)
    st.markdown(
        f"Lap-time degradation per compound for **{selected_driver}** at **{selected_circuit}**"
    )

    # Filter data for selected driver and circuit (all compounds)
    driver_circuit_df = df[
        (df["driver"] == selected_driver) & (df["GP"] == selected_circuit)
    ]

    if driver_circuit_df.empty:
        st.warning(
            f"⚠️ No historical data for **{selected_driver}** at **{selected_circuit}**. "
            "Try a different driver or circuit combination."
        )
    else:
        # Create Plotly figure with plotly_dark template (Requirement 8.4)
        fig = go.Figure()

        # Add a line for each compound (Requirement 3.5)
        for compound in compounds:
            compound_df = driver_circuit_df[driver_circuit_df["compound"] == compound]

            if not compound_df.empty:
                # Compute degradation curve for this compound
                curve = compute_degradation_curve(compound_df)

                if not curve.empty:
                    fig.add_trace(
                        go.Scatter(
                            x=curve["lap"],
                            y=curve["tire_degradation"],
                            mode="lines+markers",
                            name=compound,
                            line=dict(
                                color=COMPOUND_COLORS[compound],
                                width=2.5
                            ),
                            marker=dict(size=6),
                        )
                    )

        # Update layout with dark theme (Requirement 8.4)
        fig.update_layout(
            title=f"{selected_driver} — Tire Degradation at {selected_circuit}",
            xaxis_title="Lap Number",
            yaxis_title="Tire Degradation (seconds)",
            template="plotly_dark",
            plot_bgcolor="rgba(0,0,0,0)",
            paper_bgcolor="rgba(0,0,0,0)",
            font_color="#ffffff",
            title_font_size=16,
            xaxis=dict(gridcolor="#1f2633"),
            yaxis=dict(gridcolor="#1f2633"),
            legend=dict(
                orientation="h",
                yanchor="bottom",
                y=1.02,
                xanchor="right",
                x=1
            ),
            hovermode="x unified",
        )

        # Add horizontal reference lines for thresholds
        fig.add_hline(
            y=1.5,
            line_dash="dash",
            line_color="#ff2800",
            annotation_text="PIT RECOMMENDED (1.5s)",
            annotation_position="right",
            annotation_font_size=10,
            annotation_font_color="#ff2800",
        )
        fig.add_hline(
            y=0.8,
            line_dash="dash",
            line_color="#ff8700",
            annotation_text="MONITOR CLOSELY (0.8s)",
            annotation_position="right",
            annotation_font_size=10,
            annotation_font_color="#ff8700",
        )

        st.plotly_chart(fig, use_container_width=True)

        # Summary below chart
        st.markdown("<br>", unsafe_allow_html=True)
        st.markdown('<div class="section-title">Compound Comparison</div>', unsafe_allow_html=True)

        comparison_data = []
        for compound in compounds:
            compound_df = driver_circuit_df[driver_circuit_df["compound"] == compound]
            if not compound_df.empty:
                avg_deg = compound_df["tire_degradation"].mean()
                max_deg = compound_df["tire_degradation"].max()
                laps = len(compound_df)
                comparison_data.append({
                    "Compound": compound,
                    "Avg Degradation (s)": f"{avg_deg:.2f}",
                    "Max Degradation (s)": f"{max_deg:.2f}",
                    "Laps": laps,
                })

        if comparison_data:
            comparison_df = pd.DataFrame(comparison_data)
            st.dataframe(
                comparison_df,
                use_container_width=True,
                hide_index=True,
            )
        else:
            st.info("No compound data available for comparison.")
