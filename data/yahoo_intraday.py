import argparse
from pathlib import Path

import pandas as pd


def fetch_yahoo_ohlcv(
    symbol="NIFTYBEES.NS",
    period="60d",
    interval="5m",
):
    """Fetch recent Yahoo Finance intraday candles as validated-schema OHLCV."""

    try:
        import yfinance as yf
    except ImportError as error:
        raise RuntimeError(
            "Install project dependencies with `pip install -r requirements.txt`."
        ) from error

    history = yf.Ticker(symbol).history(
        period=period,
        interval=interval,
        auto_adjust=False,
        actions=False,
    )
    if history.empty:
        raise ValueError(f"No Yahoo Finance candles returned for {symbol}.")

    if isinstance(history.columns, pd.MultiIndex):
        history.columns = history.columns.get_level_values(0)

    result = history.rename_axis("timestamp").reset_index()
    result.columns = [str(column).strip().lower() for column in result.columns]
    required = ["timestamp", "open", "high", "low", "close", "volume"]
    missing = set(required) - set(result.columns)
    if missing:
        raise ValueError(f"Yahoo response is missing columns: {sorted(missing)}")

    result = result[required].copy()
    timestamps = pd.to_datetime(result["timestamp"], errors="coerce")
    if timestamps.isna().any():
        raise ValueError("Yahoo response contains invalid timestamps.")
    if timestamps.dt.tz is None:
        timestamps = timestamps.dt.tz_localize("Asia/Kolkata")
    else:
        timestamps = timestamps.dt.tz_convert("Asia/Kolkata")
    result["timestamp"] = timestamps
    result = result.sort_values("timestamp").reset_index(drop=True)

    if result["timestamp"].duplicated().any():
        raise ValueError("Yahoo response contains duplicate timestamps.")

    return result


def summarize_coverage(data, interval="5m"):
    if not interval.endswith("m"):
        return None

    interval_minutes = int(interval[:-1])
    if interval_minutes <= 0:
        raise ValueError("Minute interval must be positive.")

    session = data["timestamp"].dt.date
    session_sizes = data.groupby(session).size()
    gaps = data.groupby(session)["timestamp"].diff()
    expected_bars = (375 + interval_minutes - 1) // interval_minutes

    return {
        "gaps_over_interval": int(
            (gaps > pd.Timedelta(minutes=interval_minutes)).sum()
        ),
        "sessions_below_expected": int(
            (session_sizes < expected_bars).sum()
        ),
        "expected_bars_per_session": expected_bars,
    }


def save_yahoo_ohlcv(
    symbol="NIFTYBEES.NS",
    output_path="data/raw/NIFTYBEES_5m_60d.csv",
    period="60d",
    interval="5m",
):
    data = fetch_yahoo_ohlcv(symbol, period=period, interval=interval)
    destination = Path(output_path)
    destination.parent.mkdir(parents=True, exist_ok=True)
    data.to_csv(destination, index=False)
    return data, destination


def main(argv=None):
    parser = argparse.ArgumentParser(
        description="Download recent Yahoo Finance intraday OHLCV data."
    )
    parser.add_argument("--symbol", default="NIFTYBEES.NS")
    parser.add_argument("--period", default="60d")
    parser.add_argument("--interval", default="5m")
    parser.add_argument(
        "--output",
        default="data/raw/NIFTYBEES_5m_60d.csv",
    )
    args = parser.parse_args(argv)

    data, destination = save_yahoo_ohlcv(
        symbol=args.symbol,
        output_path=args.output,
        period=args.period,
        interval=args.interval,
    )
    print(f"Symbol: {args.symbol}")
    print(f"Bars: {len(data)}")
    print(f"Range: {data['timestamp'].min()} to {data['timestamp'].max()}")
    print(f"Saved: {destination}")
    coverage = summarize_coverage(data, interval=args.interval)
    if coverage and (
        coverage["gaps_over_interval"]
        or coverage["sessions_below_expected"]
    ):
        print(
            "Coverage warning: "
            f"{coverage['gaps_over_interval']} gaps over {args.interval}; "
            f"{coverage['sessions_below_expected']} sessions below "
            f"{coverage['expected_bars_per_session']} expected bars."
        )


if __name__ == "__main__":
    main()
