
import sys
from pathlib import Path

import numpy as np
import pandas as pd


REQUIRED_COLUMNS = [
    "timestamp",
    "open",
    "high",
    "low",
    "close",
    "volume",
]


def load_ohlcv(file_path):
    """Load and validate OHLCV data from a CSV file."""

    path = Path(file_path)

    if not path.exists():
        raise FileNotFoundError(f"File not found: {path}")

    df = pd.read_csv(path)

    # Normalize column names
    df.columns = [col.strip().lower() for col in df.columns]

    missing_columns = [
        col for col in REQUIRED_COLUMNS if col not in df.columns
    ]

    if missing_columns:
        raise ValueError(f"Missing columns: {missing_columns}")

    df = df[REQUIRED_COLUMNS].copy()

    # Validate timestamps
    df["timestamp"] = pd.to_datetime(
        df["timestamp"], errors="coerce"
    )

    if df["timestamp"].isna().any():
        raise ValueError("Invalid or missing timestamps found.")

    if df["timestamp"].duplicated().any():
        raise ValueError("Duplicate timestamps found.")

    # Convert price and volume columns to numeric
    numeric_columns = ["open", "high", "low", "close", "volume"]

    for col in numeric_columns:
        df[col] = pd.to_numeric(df[col], errors="coerce")

    if df[numeric_columns].isna().any().any():
        raise ValueError("Missing or non-numeric OHLCV values found.")

    if not np.isfinite(df[numeric_columns].to_numpy()).all():
        raise ValueError("Infinite numeric values found.")

    # Validate prices and volume
    price_columns = ["open", "high", "low", "close"]

    if (df[price_columns] <= 0).any().any():
        raise ValueError("Prices must be greater than zero.")

    if (df["volume"] < 0).any():
        raise ValueError("Volume cannot be negative.")

    if (df["high"] < df[["open", "close", "low"]].max(axis=1)).any():
        raise ValueError("Invalid high prices found.")

    if (df["low"] > df[["open", "close", "high"]].min(axis=1)).any():
        raise ValueError("Invalid low prices found.")

    # Sort chronologically
    df = df.sort_values("timestamp").reset_index(drop=True)

    return df


if __name__ == "__main__":
    file_path = (
        sys.argv[1]
        if len(sys.argv) > 1
        else "data/raw/sample_ohlcv.csv"
    )

    try:
        data = load_ohlcv(file_path)

        print("\nNEXUS QUANT - DATA VALIDATION")
        print("-" * 40)
        print("Status: PASSED")
        print(f"Rows loaded: {len(data)}")
        print(f"Start: {data['timestamp'].min()}")
        print(f"End:   {data['timestamp'].max()}")
        print("\nFirst 5 rows:")
        print(data.head().to_string(index=False))

    except Exception as error:
        print(f"\nDATA VALIDATION FAILED: {error}")
        sys.exit(1)
