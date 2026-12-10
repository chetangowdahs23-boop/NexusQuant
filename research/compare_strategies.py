import argparse
import math

import pandas as pd

from backtesting.engine import run_backtest
from data.data_loader import load_ohlcv
from strategies.mean_reversion import generate_signals as mean_reversion_signals
from strategies.momentum_breakout import generate_signals as momentum_breakout_signals
from strategies.vwap_trend_continuation import generate_signals as vwap_signals


DEFAULT_STRATEGIES = {
    "Momentum Breakout": momentum_breakout_signals,
    "VWAP Trend Continuation": vwap_signals,
    "Mean Reversion": mean_reversion_signals,
}


def compare_strategies(ohlcv: pd.DataFrame, backtest_options=None):
    """Run each default strategy on the same OHLCV data and cost settings."""

    if ohlcv.empty:
        raise ValueError("Cannot compare strategies with an empty DataFrame.")

    options = {"close_at_session_end": True}
    options.update(backtest_options or {})
    comparison = {}
    for name, signal_generator in DEFAULT_STRATEGIES.items():
        signals = signal_generator(ohlcv)
        trades, metrics = run_backtest(signals, **options)
        comparison[name] = {"trades": trades, "metrics": metrics}
    return comparison


def evaluate_out_of_sample(
    ohlcv: pd.DataFrame,
    test_fraction=0.3,
    backtest_options=None,
):
    """Compare strategies on a chronological holdout with prior-bar warmup."""

    if not math.isfinite(test_fraction) or not 0 < test_fraction < 1:
        raise ValueError("Test fraction must be between 0 and 1.")
    if len(ohlcv) < 4:
        raise ValueError("At least 4 candles are required for a holdout split.")

    split_index = int(len(ohlcv) * (1 - test_fraction))
    if split_index < 2 or split_index >= len(ohlcv) - 1:
        raise ValueError("The split must leave at least 2 candles in each segment.")

    options = {"close_at_session_end": True}
    options.update(backtest_options or {})
    comparison = {}
    for name, signal_generator in DEFAULT_STRATEGIES.items():
        signals = signal_generator(ohlcv)
        train_trades, train_metrics = run_backtest(
            signals.iloc[:split_index], **options
        )
        test_trades, test_metrics = run_backtest(
            signals.iloc[split_index - 1 :], **options
        )
        comparison[name] = {
            "train": {"trades": train_trades, "metrics": train_metrics},
            "test": {"trades": test_trades, "metrics": test_metrics},
        }
    return comparison


def main(argv=None):
    parser = argparse.ArgumentParser(
        description="Compare Nexus Quant strategies on one OHLCV CSV."
    )
    parser.add_argument(
        "csv_path",
        nargs="?",
        default="data/raw/sample_ohlcv.csv",
        help="OHLCV CSV path (default: data/raw/sample_ohlcv.csv)",
    )
    parser.add_argument("--initial-capital", type=float, default=100000)
    parser.add_argument("--quantity", type=float, default=1)
    parser.add_argument("--transaction-cost-bps", type=float, default=5)
    parser.add_argument("--slippage-bps", type=float, default=2)
    parser.add_argument("--test-fraction", type=float, default=0.3)
    args = parser.parse_args(argv)

    data = load_ohlcv(args.csv_path)
    split_index = int(len(data) * (1 - args.test_fraction))
    test_sessions = data.iloc[split_index:]["timestamp"].dt.normalize().nunique()
    comparison = evaluate_out_of_sample(
        data,
        test_fraction=args.test_fraction,
        backtest_options={
            "initial_capital": args.initial_capital,
            "quantity": args.quantity,
            "transaction_cost_bps": args.transaction_cost_bps,
            "slippage_bps": args.slippage_bps,
        },
    )

    print(f"Bars: {len(data)}; out-of-sample sessions: {test_sessions}")
    if test_sessions < 30:
        print(
            "Fewer than 30 out-of-sample sessions; treat results as exploratory."
        )
    if len(data) < 20:
        print(
            "Fewer than 20 bars: Mean Reversion has no full warmup window. "
            "Treat these results as an integration smoke test."
        )

    for segment in ("train", "test"):
        rows = [
            {"strategy": name, **result[segment]["metrics"]}
            for name, result in comparison.items()
        ]
        heading = "TRAIN" if segment == "train" else "OUT-OF-SAMPLE"
        print(f"\n{heading}")
        summary = pd.DataFrame(rows)
        summary["profit_factor"] = summary["profit_factor"].map(
            lambda value: "n/a" if pd.isna(value) else value
        )
        print(summary.to_string(index=False))


if __name__ == "__main__":
    main()
