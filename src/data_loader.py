"""
Load the Titanic CSV and display basic dataset characteristics.
"""

import pandas as pd


def load_data(filepath: str) -> pd.DataFrame:
    """Load the Titanic dataset from a CSV file.

    Parameters
    ----------
    filepath : str
        Path to the CSV file.

    Returns
    -------
    pd.DataFrame
        Raw Titanic dataframe.
    """
    df = pd.read_csv(filepath)
    print(f"[OK] Dataset loaded successfully from: {filepath}")
    print(f"   Shape: {df.shape[0]} rows x {df.shape[1]} columns\n")
    return df


def initial_inspection(df: pd.DataFrame) -> None:
    """Print a comprehensive overview of the dataset.

    Displays head, tail, shape, dtypes, descriptive statistics,
    info, and memory usage.

    Parameters
    ----------
    df : pd.DataFrame
        The Titanic dataframe.
    """
    print("=" * 60)
    print("1.1  FIRST 5 ROWS")
    print("=" * 60)
    display_df(df.head())

    print("\n" + "=" * 60)
    print("1.2  LAST 5 ROWS")
    print("=" * 60)
    display_df(df.tail())

    print("\n" + "=" * 60)
    print("1.3  SHAPE")
    print("=" * 60)
    print(f"Rows   : {df.shape[0]}")
    print(f"Columns: {df.shape[1]}")

    print("\n" + "=" * 60)
    print("1.4  DATA TYPES")
    print("=" * 60)
    print(df.dtypes.to_string())

    print("\n" + "=" * 60)
    print("1.5  DESCRIPTIVE STATISTICS (Numerical)")
    print("=" * 60)
    display_df(df.describe())

    print("\n" + "=" * 60)
    print("1.6  DESCRIPTIVE STATISTICS (Categorical)")
    print("=" * 60)
    display_df(df.describe(include=["object"]))

    print("\n" + "=" * 60)
    print("1.7  DATASET INFO")
    print("=" * 60)
    df.info()

    print("\n" + "=" * 60)
    print("1.8  MEMORY USAGE")
    print("=" * 60)
    mem = df.memory_usage(deep=True)
    print(mem.to_string())
    print(f"\nTotal: {mem.sum() / 1024:.2f} KB")


def display_df(df: pd.DataFrame) -> None:
    """Helper to display a dataframe, using IPython display if available."""
    try:
        from IPython.display import display
        display(df)
    except ImportError:
        print(df.to_string())
