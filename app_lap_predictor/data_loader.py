"""
Data loading and filtering utilities for the Lap Time Predictor application.

Loads the master F1 dataset and provides helper functions to extract
unique drivers, circuits, and filtered subsets for a given driver/circuit pair.
"""

import os

import pandas as pd


def load_dataset(path: str = "../f1_master_dataset.csv") -> pd.DataFrame | None:
    """Load master dataset from *path*.

    Returns a :class:`pandas.DataFrame` on success, or ``None`` if the file
    does not exist at the given path.
    """
    if not os.path.exists(path):
        return None
    return pd.read_csv(path)


def get_drivers(df: pd.DataFrame) -> list[str]:
    """Return a sorted list of unique driver abbreviations from the dataset.

    Reads the ``driver`` column and returns all distinct values in
    ascending alphabetical order.
    """
    return sorted(df["driver"].dropna().unique().tolist())


def get_circuits(df: pd.DataFrame) -> list[str]:
    """Return a sorted list of unique Grand Prix names from the dataset.

    Reads the ``GP`` column and returns all distinct values in
    ascending alphabetical order.
    """
    return sorted(df["GP"].dropna().unique().tolist())


def filter_driver_circuit(
    df: pd.DataFrame, driver: str, circuit: str
) -> pd.DataFrame:
    """Return rows matching *driver* and *circuit*.

    Filters the dataframe to rows where ``driver == driver`` AND
    ``GP == circuit``, returning a new :class:`pandas.DataFrame`.
    """
    mask = (df["driver"] == driver) & (df["GP"] == circuit)
    return df[mask].reset_index(drop=True)
