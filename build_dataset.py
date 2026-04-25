import logging
import os

import fastf1
import numpy as np
import pandas as pd

# Configure logging
logging.basicConfig(
    level=logging.INFO,
    format="%(levelname)s: %(message)s",
)
logger = logging.getLogger(__name__)

# Use local cache directory
CACHE_DIR = "cache"
if not os.path.exists(CACHE_DIR):
    os.makedirs(CACHE_DIR)

fastf1.Cache.enable_cache(CACHE_DIR)

# Years to fetch
YEARS = [2023, 2024, 2025, 2026]

# Output file at repo root
OUTPUT_FILE = "f1_master_dataset.csv"

# Required columns in the final dataset
REQUIRED_COLUMNS = [
    "driver",
    "team",
    "lap",
    "lap_time",
    "compound",
    "stint",
    "position",
    "GP",
    "year",
    "track_temp",
    "tire_degradation",
    "lap_trend",
]


def fetch_season_data(year: int) -> pd.DataFrame:
    """Fetch all race sessions for a given year. Skips failed events with logging."""
    logger.info(f"Fetching data for {year}...")

    schedule = fastf1.get_event_schedule(year)
    season_frames = []

    for _, event in schedule.iterrows():
        gp = event["EventName"]
        try:
            logger.info(f"  Loading {gp} {year}...")

            session = fastf1.get_session(year, gp, "R")
            session.load()

            laps = session.laps

            # Extract track temperature from weather data (mean per session)
            try:
                weather = session.weather_data
                if weather is not None and not weather.empty and "TrackTemp" in weather.columns:
                    track_temp = weather["TrackTemp"].mean()
                else:
                    track_temp = np.nan
            except Exception:
                track_temp = np.nan

            # Select and rename columns to lowercase contract
            df = laps[["Driver", "Team", "LapNumber", "LapTime", "Compound", "Stint", "Position"]].copy()

            # Convert LapTime timedelta to seconds
            df["LapTime"] = df["LapTime"].dt.total_seconds()

            # Rename to lowercase contract
            df = df.rename(
                columns={
                    "Driver": "driver",
                    "Team": "team",
                    "LapNumber": "lap",
                    "LapTime": "lap_time",
                    "Compound": "compound",
                    "Stint": "stint",
                    "Position": "position",
                }
            )

            # Add metadata columns
            df["GP"] = gp
            df["year"] = year
            df["track_temp"] = track_temp

            season_frames.append(df)

        except Exception as e:
            logger.error(f"Skipping {gp} {year}: {e}")
            continue

    if season_frames:
        return pd.concat(season_frames, ignore_index=True)
    else:
        logger.warning(f"No data loaded for year {year}")
        return pd.DataFrame()


def compute_tire_degradation(df: pd.DataFrame) -> pd.DataFrame:
    """
    Adds 'tire_degradation' column: lap_time delta relative to the first lap
    of the same stint for each driver per race.
    Groups by ['driver', 'GP', 'year', 'stint'].
    """
    df = df.copy()

    df["tire_degradation"] = df.groupby(
        ["driver", "GP", "year", "stint"], group_keys=False
    )["lap_time"].transform(lambda x: x - x.iloc[0])

    return df


def compute_lap_trend(df: pd.DataFrame) -> pd.DataFrame:
    """
    Adds 'lap_trend' column: rolling 3-lap average of lap-time change
    for each driver per race.
    Groups by ['driver', 'GP', 'year'].
    """
    df = df.copy()

    def _lap_trend(series: pd.Series) -> pd.Series:
        # Sort by lap number to ensure correct ordering, then compute rolling mean of diff
        sorted_series = series.sort_index()
        delta = sorted_series.diff()
        trend = delta.rolling(3).mean()
        return trend

    df["lap_trend"] = df.groupby(
        ["driver", "GP", "year"], group_keys=False
    )["lap_time"].transform(_lap_trend)

    return df


def build_master_dataset() -> None:
    """Orchestrates full pipeline: fetch → clean → feature engineer → save CSV."""
    all_frames = []

    for year in YEARS:
        df = fetch_season_data(year)
        if not df.empty:
            all_frames.append(df)

    if not all_frames:
        raise IOError("No data was loaded for any year. Cannot write master dataset.")

    combined = pd.concat(all_frames, ignore_index=True)

    # Feature engineering
    combined = compute_tire_degradation(combined)
    combined = compute_lap_trend(combined)

    # Drop rows with nulls in any required column
    combined = combined.dropna(subset=REQUIRED_COLUMNS)

    # Ensure correct column types
    combined["lap"] = combined["lap"].astype(int)
    combined["stint"] = combined["stint"].astype(int)
    combined["position"] = combined["position"].astype(int)
    combined["year"] = combined["year"].astype(int)

    # Keep only the required columns in the specified order
    final_df = combined[REQUIRED_COLUMNS].reset_index(drop=True)

    # Save to repo root (overwrite if exists)
    final_df.to_csv(OUTPUT_FILE, index=False)

    logger.info(f"Dataset saved as {OUTPUT_FILE}")
    logger.info(f"Total rows: {len(final_df)}")
    logger.info(f"Columns: {list(final_df.columns)}")


if __name__ == "__main__":
    build_master_dataset()
