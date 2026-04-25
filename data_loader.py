import pandas as pd
import os

# ==============================
# CONFIG
# ==============================

BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
DATA_PATH = os.path.join(BASE_DIR, "f1_master_dataset.csv")


# ==============================
# LOAD LOCAL DATA
# ==============================

def load_local_data():
    if not os.path.exists(DATA_PATH):
        raise FileNotFoundError(f"Dataset not found at: {DATA_PATH}")
    
    print("📂 Loading dataset...")
    df = pd.read_csv(DATA_PATH)
    
    print(f"✅ Data loaded successfully! Rows: {len(df)}")
    return df


# ==============================
# PREPROCESS DATA
# ==============================

def preprocess_data(df):
    print("🛠️ Preprocessing data...")

    # Standardize column names
    df.columns = df.columns.str.lower()

    # Column mapping (VERY IMPORTANT)
    column_map = {
        'driver': 'driver',
        'driverid': 'driver',

        'lapnumber': 'lap',
        'lap': 'lap',

        'compound': 'tire',
        'tyre': 'tire',

        'laptime': 'lap_time',
        'lap_time': 'lap_time',

        'tracktemp': 'temp',
        'track_temperature': 'temp',

        'circuit': 'circuit',
        'circuitname': 'circuit',
        'eventname': 'circuit',

        # ✅ YOUR DATASET FIX
        'gp': 'circuit'
    }

    df.rename(columns=column_map, inplace=True)

    # Required columns
    required_cols = ['driver', 'circuit', 'lap', 'tire', 'lap_time']

    for col in required_cols:
        if col not in df.columns:
            raise ValueError(f"❌ Missing required column: {col}")

    # Drop missing values
    df = df.dropna(subset=required_cols)

    # Add temperature if missing
    if 'temp' not in df.columns:
        df['temp'] = 30

    print(f"✅ Preprocessing complete! Clean rows: {len(df)}")

    return df


# ==============================
# GET FINAL DATASET
# ==============================

def get_processed_data():
    df = load_local_data()
    df = preprocess_data(df)
    return df


# ==============================
# DEBUG RUN
# ==============================

if __name__ == "__main__":
    print("🚀 Starting Data Loader...\n")

    df = get_processed_data()

    print("\n📊 Sample Data:")
    print(df.head())

    print("\n📈 Dataset Info:")
    print(df.info())

    print("\n🏁 Done!")