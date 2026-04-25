"""
Race Outcome Simulator — Streamlit application entry point.

Loads the master F1 dataset, trains a lap time prediction model, and exposes
a two-tab UI:
  - Tab 1 (Simulation Results): circuit + grid order inputs, run button,
    progress bar, results table, winner probability bar chart
  - Tab 2 (Race Positions): Plotly line chart of lap-by-lap position changes

Run from the app_race_simulator/ directory:
    streamlit run app.py --server.port=8503

Requirements: 4.1, 4.2, 4.3, 4.4, 4.5, 4.6, 4.7, 4.8, 8.1, 8.2, 8.3, 8.4, 8.5
"""

import os

import numpy as np
import pandas as pd
import plotly.graph_objects as go
import streamlit as st

from data_loader import get_historical_strategy, get_model_residuals, load_dataset
from model import build_lap_predictor, rank_drivers, run_monte_carlo, simulate_race

# ---------------------------------------------------------------------------
# Page config
# ---------------------------------------------------------------------------

st.set_page_config(
    page_title="F1 Race Simulator",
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

# Palette for per-driver lines in the race positions chart
DRIVER_PALETTE = [
    "#ff2800", "#1e5eff", "#00d2be", "#ff8700", "#9b59b6",
    "#2ecc71", "#f39c12", "#e74c3c", "#3498db", "#1abc9c",
    "#e67e22", "#95a5a6", "#d35400", "#27ae60", "#8e44ad",
    "#2980b9", "#c0392b", "#16a085", "#f1c40f", "#7f8c8d",
]

# ---------------------------------------------------------------------------
# Load dataset (Requirement 4.1)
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
# Train model once (cached) (Requirement 4.1)
# ---------------------------------------------------------------------------


@st.cache_resource(show_spinner="Training lap time model…")
def get_model(data: pd.DataFrame):
    """Train and cache the lap time prediction model."""
    return build_lap_predictor(data)


model, encoders = get_model(df)

# ---------------------------------------------------------------------------
# Helper functions
# ---------------------------------------------------------------------------


def get_circuits(data: pd.DataFrame) -> list[str]:
    """Return sorted list of unique circuits."""
    return sorted(data["GP"].unique().tolist())


def get_drivers(data: pd.DataFrame) -> list[str]:
    """Return sorted list of unique drivers."""
    return sorted(data["driver"].unique().tolist())


# ---------------------------------------------------------------------------
# Sidebar controls (Requirement 4.1)
# ---------------------------------------------------------------------------

circuits = get_circuits(df)
all_drivers = get_drivers(df)

st.sidebar.title("🏎️ Race Simulator")
st.sidebar.markdown("---")

selected_circuit = st.sidebar.selectbox("Circuit", circuits)

st.sidebar.markdown("**Starting Grid Order**")
st.sidebar.caption("Select drivers in grid order (P1 first).")

selected_grid = st.sidebar.multiselect(
    "Grid Order",
    options=all_drivers,
    default=all_drivers[:10] if len(all_drivers) >= 10 else all_drivers,
    help="Select drivers in starting grid order. First selected = pole position.",
)

n_simulations = st.sidebar.slider(
    "Monte Carlo Simulations",
    min_value=10,
    max_value=200,
    value=100,
    step=10,
    help="Number of simulations for win probability calculation.",
)

# ---------------------------------------------------------------------------
# Main header
# ---------------------------------------------------------------------------

st.title("🏎️ F1 Race Outcome Simulator")
st.markdown(
    f"**Circuit:** {selected_circuit} &nbsp;|&nbsp; "
    f"**Drivers:** {len(selected_grid)}"
)

# ---------------------------------------------------------------------------
# Tabs (Requirement 8.5)
# ---------------------------------------------------------------------------

tab_results, tab_positions = st.tabs(
    ["🏁 Simulation Results", "📈 Race Positions"]
)

# ── Tab 1: Simulation Results ──────────────────────────────────────────────

with tab_results:
    st.markdown(
        '<div class="section-title">Race Simulation</div>',
        unsafe_allow_html=True,
    )

    if not selected_grid:
        st.warning("⚠️ Please select at least one driver in the sidebar to run a simulation.")
    else:
        # Run Simulation button (Requirement 4.5)
        run_button = st.button("▶ Run Simulation", type="primary")

        if run_button:
            # Fetch historical strategy for the selected circuit
            strategy = get_historical_strategy(df, selected_circuit)

            # Compute model residuals for Monte Carlo noise
            residuals = get_model_residuals(df, model, encoders)

            # ── Monte Carlo with progress bar (Requirement 4.4, 4.5) ──────
            st.markdown(
                '<div class="section-title">Running Monte Carlo Simulation…</div>',
                unsafe_allow_html=True,
            )
            progress_bar = st.progress(0, text="Initialising…")

            win_counts: dict[str, int] = {driver: 0 for driver in selected_grid}
            noise_std = float(np.std(residuals)) if len(residuals) > 0 else 0.5

            for i in range(n_simulations):
                sim_result = simulate_race(
                    model=model,
                    encoders=encoders,
                    circuit=selected_circuit,
                    grid_order=selected_grid,
                    strategy=strategy,
                    noise_std=noise_std,
                )
                ranked_sim = rank_drivers(sim_result)
                if ranked_sim:
                    win_counts[ranked_sim[0][0]] += 1

                # Update progress bar
                pct = int((i + 1) / n_simulations * 100)
                progress_bar.progress(
                    pct,
                    text=f"Simulation {i + 1}/{n_simulations} ({pct}%)",
                )

            progress_bar.progress(100, text="Simulation complete!")

            # ── Deterministic single-race result for the results table ────
            single_result = simulate_race(
                model=model,
                encoders=encoders,
                circuit=selected_circuit,
                grid_order=selected_grid,
                strategy=strategy,
                noise_std=0.0,
            )
            ranked = rank_drivers(single_result)

            # ── Win probabilities ─────────────────────────────────────────
            total_wins = sum(win_counts.values())
            if total_wins == 0:
                uniform = 100.0 / len(selected_grid)
                win_probabilities = {d: uniform for d in selected_grid}
            else:
                win_probabilities = {
                    d: (win_counts[d] / n_simulations) * 100.0
                    for d in selected_grid
                }

            # Store results in session state for Tab 2
            st.session_state["sim_results"] = single_result
            st.session_state["sim_circuit"] = selected_circuit
            st.session_state["sim_grid"] = selected_grid

            # ── Results table (Requirement 4.3) ───────────────────────────
            st.markdown(
                '<div class="section-title">Finishing Order</div>',
                unsafe_allow_html=True,
            )

            table_rows = []
            for pos, (driver, total_time, pit_stops) in enumerate(ranked, start=1):
                minutes = int(total_time // 60)
                seconds = total_time % 60
                table_rows.append(
                    {
                        "Position": pos,
                        "Driver": driver,
                        "Total Time": f"{minutes}:{seconds:06.3f}",
                        "Pit Stops": pit_stops,
                    }
                )

            results_df = pd.DataFrame(table_rows)
            st.dataframe(results_df, use_container_width=True, hide_index=True)

            # ── Winner probability bar chart (Requirement 4.4) ────────────
            st.markdown(
                '<div class="section-title">Winner Probability</div>',
                unsafe_allow_html=True,
            )

            # Sort by probability descending for the chart
            sorted_probs = sorted(
                win_probabilities.items(), key=lambda x: x[1], reverse=True
            )
            prob_drivers = [d for d, _ in sorted_probs]
            prob_values = [p for _, p in sorted_probs]

            # Assign colors per driver
            bar_colors = [
                DRIVER_PALETTE[i % len(DRIVER_PALETTE)]
                for i in range(len(prob_drivers))
            ]

            fig_prob = go.Figure(
                go.Bar(
                    x=prob_drivers,
                    y=prob_values,
                    marker_color=bar_colors,
                    text=[f"{p:.1f}%" for p in prob_values],
                    textposition="outside",
                )
            )
            fig_prob.update_layout(
                title=f"Win Probability — {selected_circuit} ({n_simulations} simulations)",
                xaxis_title="Driver",
                yaxis_title="Win Probability (%)",
                yaxis=dict(range=[0, max(prob_values) * 1.2 + 5], gridcolor="#1f2633"),
                xaxis=dict(gridcolor="#1f2633"),
                template="plotly_dark",
                plot_bgcolor="rgba(0,0,0,0)",
                paper_bgcolor="rgba(0,0,0,0)",
                font_color="#ffffff",
                title_font_size=16,
            )

            st.plotly_chart(fig_prob, use_container_width=True)

        else:
            st.info(
                "Configure the circuit and grid order in the sidebar, then click "
                "**▶ Run Simulation** to start."
            )

# ── Tab 2: Race Positions ──────────────────────────────────────────────────

with tab_positions:
    st.markdown(
        '<div class="section-title">Lap-by-Lap Position Changes</div>',
        unsafe_allow_html=True,
    )

    sim_results = st.session_state.get("sim_results")
    sim_circuit = st.session_state.get("sim_circuit")
    sim_grid = st.session_state.get("sim_grid", [])

    if sim_results is None:
        st.info(
            "Run a simulation in the **🏁 Simulation Results** tab first to see "
            "lap-by-lap position changes."
        )
    else:
        st.markdown(
            f"Lap-by-lap position changes for all drivers at **{sim_circuit}**"
        )

        # Build lap-by-lap position data (Requirement 4.6)
        # For each lap, rank drivers by cumulative time up to that lap
        max_laps = max(
            len(data["lap_times"]) for data in sim_results.values()
        )

        # Compute cumulative times per driver per lap
        cumulative: dict[str, list[float]] = {}
        for driver, data in sim_results.items():
            lap_times = data["lap_times"]
            cum = []
            total = 0.0
            for lt in lap_times:
                total += lt
                cum.append(total)
            cumulative[driver] = cum

        # For each lap, rank drivers by cumulative time → position
        positions_by_lap: dict[str, list[int]] = {d: [] for d in sim_results}

        for lap_idx in range(max_laps):
            # Collect cumulative time for each driver at this lap
            # (use last available lap if driver has fewer laps)
            lap_cum = {}
            for driver, cum in cumulative.items():
                if lap_idx < len(cum):
                    lap_cum[driver] = cum[lap_idx]
                else:
                    lap_cum[driver] = cum[-1] if cum else float("inf")

            # Rank by cumulative time
            ranked_lap = sorted(lap_cum.items(), key=lambda x: x[1])
            for pos, (driver, _) in enumerate(ranked_lap, start=1):
                positions_by_lap[driver].append(pos)

        # Build Plotly figure (Requirement 4.6, 8.4)
        fig_pos = go.Figure()

        lap_numbers = list(range(1, max_laps + 1))

        for idx, driver in enumerate(sim_grid):
            if driver not in positions_by_lap:
                continue
            driver_positions = positions_by_lap[driver]
            color = DRIVER_PALETTE[idx % len(DRIVER_PALETTE)]

            fig_pos.add_trace(
                go.Scatter(
                    x=lap_numbers[: len(driver_positions)],
                    y=driver_positions,
                    mode="lines",
                    name=driver,
                    line=dict(color=color, width=2),
                    hovertemplate=(
                        f"<b>{driver}</b><br>"
                        "Lap: %{x}<br>"
                        "Position: %{y}<extra></extra>"
                    ),
                )
            )

        fig_pos.update_layout(
            title=f"Race Positions — {sim_circuit}",
            xaxis_title="Lap",
            yaxis_title="Position",
            yaxis=dict(
                autorange="reversed",  # P1 at top
                dtick=1,
                gridcolor="#1f2633",
            ),
            xaxis=dict(gridcolor="#1f2633"),
            template="plotly_dark",
            plot_bgcolor="rgba(0,0,0,0)",
            paper_bgcolor="rgba(0,0,0,0)",
            font_color="#ffffff",
            title_font_size=16,
            legend=dict(
                orientation="v",
                x=1.02,
                y=1,
                xanchor="left",
            ),
            hovermode="x unified",
        )

        st.plotly_chart(fig_pos, use_container_width=True)

        # Summary table below chart
        st.markdown(
            '<div class="section-title">Driver Summary</div>',
            unsafe_allow_html=True,
        )

        summary_rows = []
        ranked_final = rank_drivers(sim_results)
        for pos, (driver, total_time, pit_stops) in enumerate(ranked_final, start=1):
            minutes = int(total_time // 60)
            seconds = total_time % 60
            laps_completed = len(sim_results[driver]["lap_times"])
            summary_rows.append(
                {
                    "Position": pos,
                    "Driver": driver,
                    "Laps": laps_completed,
                    "Total Time": f"{minutes}:{seconds:06.3f}",
                    "Pit Stops": pit_stops,
                }
            )

        st.dataframe(
            pd.DataFrame(summary_rows),
            use_container_width=True,
            hide_index=True,
        )
