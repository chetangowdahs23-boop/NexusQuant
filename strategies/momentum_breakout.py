
import pandas as pd


def generate_signals(
    df: pd.DataFrame,
    lookback: int = 5,
    volume_multiplier: float = 1.5,
) -> pd.DataFrame:
    """
    Generate momentum breakout signals.

    BUY:
        Close breaks above the previous lookback-period high
        AND volume exceeds the average volume threshold.

    SELL:
        Close breaks below the previous lookback-period low
        AND volume exceeds the average volume threshold.

    HOLD:
        Neither condition is satisfied.
    """

    if lookback < 2:
        raise ValueError("Lookback must be at least 2.")

    required = {"high", "low", "close", "volume"}
    missing = required - set(df.columns)

    if missing:
        raise ValueError(f"Missing columns: {sorted(missing)}")

    result = df.copy()

    # Exclude the current candle to avoid look-ahead bias.
    result["previous_high"] = (
        result["high"].shift(1).rolling(lookback).max()
    )

    result["previous_low"] = (
        result["low"].shift(1).rolling(lookback).min()
    )

    result["average_volume"] = (
        result["volume"].shift(1).rolling(lookback).mean()
    )

    result["volume_confirmed"] = (
        result["volume"]
        >= result["average_volume"] * volume_multiplier
    )

    buy_condition = (
        (result["close"] > result["previous_high"])
        & result["volume_confirmed"]
    )

    sell_condition = (
        (result["close"] < result["previous_low"])
        & result["volume_confirmed"]
    )

    result["signal"] = "HOLD"
    result.loc[buy_condition, "signal"] = "BUY"
    result.loc[sell_condition, "signal"] = "SELL"

    return result
