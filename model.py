import pandas as pd
from sklearn.preprocessing import LabelEncoder
from sklearn.linear_model import LinearRegression
from data_loader import load_f1_data

def train_model():
    df = load_f1_data()

    le_driver = LabelEncoder()
    le_circuit = LabelEncoder()
    le_tire = LabelEncoder()

    df['driver'] = le_driver.fit_transform(df['driver'])
    df['circuit'] = le_circuit.fit_transform(df['circuit'])
    df['tire'] = le_tire.fit_transform(df['tire'])

    X = df[['driver', 'circuit', 'lap', 'tire', 'temp']]
    y = df['lap_time']

    model = LinearRegression()
    model.fit(X, y)

    return model, le_driver, le_circuit, le_tire