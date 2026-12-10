import math

import pandas as pd


def generate_signals(
    df: pd.DataFrame,
    lookback: int = 20,
    entry_z: float = 2.0,
) -> pd.DataFrame:
    """Generate mean-reversion signals from rolling close-price z-scores."""

    if not isinstance(lookback, int) or isinstance(lookback, bool) or lookback < 2:
        raise ValueError("Lookback must be an integer of at least 2.")
    if not math.isfinite(entry_z) or entry_z <= 0:
        raise ValueError("Entry z-score must be positive and finite.")

    if "close" not in df.columns:
        raise ValueError("Missing columns: ['close']")

    result = df.copy()
    result["close"] = pd.to_numeric(result["close"], errors="coerce")
    if result["close"].isna().any():
        raise ValueError("Missing or non-numeric close prices found.")

    rolling_close = result["close"].rolling(lookback, min_periods=lookback)
    result["rolling_mean"] = rolling_close.mean()
    result["rolling_std"] = rolling_close.std(ddof=0)
    result["z_score"] = (
        result["close"] - result["rolling_mean"]
    ).div(result["rolling_std"].where(result["rolling_std"] > 0))

    result["signal"] = "HOLD"
    result.loc[result["z_score"] <= -entry_z, "signal"] = "BUY"
    result.loc[result["z_score"] >= entry_z, "signal"] = "SELL"
    return result
