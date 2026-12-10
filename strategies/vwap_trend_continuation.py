import pandas as pd


def generate_signals(
    df: pd.DataFrame,
    trend_lookback: int = 1,
) -> pd.DataFrame:
    """Generate session VWAP continuation signals from completed candles."""

    if not isinstance(trend_lookback, int) or isinstance(trend_lookback, bool) or trend_lookback < 1:
        raise ValueError("Trend lookback must be a positive integer.")

    required = {"timestamp", "high", "low", "close", "volume"}
    missing = required - set(df.columns)
    if missing:
        raise ValueError(f"Missing columns: {sorted(missing)}")

    result = df.copy()
    result["timestamp"] = pd.to_datetime(result["timestamp"], errors="coerce")
    if result["timestamp"].isna().any():
        raise ValueError("Invalid timestamps found.")

    numeric_columns = ["high", "low", "close", "volume"]
    for column in numeric_columns:
        result[column] = pd.to_numeric(result[column], errors="coerce")

    if result[numeric_columns].isna().any().any():
        raise ValueError("Missing or non-numeric prices or volume found.")
    if (result["volume"] < 0).any():
        raise ValueError("Volume cannot be negative.")

    session = result["timestamp"].dt.normalize()
    typical_price = (result["high"] + result["low"] + result["close"]) / 3
    cumulative_volume = result["volume"].groupby(session, sort=False).cumsum()
    cumulative_value = (typical_price * result["volume"]).groupby(
        session, sort=False
    ).cumsum()
    result["vwap"] = cumulative_value.div(cumulative_volume.where(cumulative_volume > 0))

    previous_close = result["close"].groupby(session, sort=False).shift(
        trend_lookback
    )
    buy_condition = (result["close"] > result["vwap"]) & (
        result["close"] > previous_close
    )
    sell_condition = (result["close"] < result["vwap"]) & (
        result["close"] < previous_close
    )

    result["signal"] = "HOLD"
    result.loc[buy_condition, "signal"] = "BUY"
    result.loc[sell_condition, "signal"] = "SELL"
    return result
