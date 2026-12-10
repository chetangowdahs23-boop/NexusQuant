import argparse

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

    options = dict(backtest_options or {})
    comparison = {}
    for name, signal_generator in DEFAULT_STRATEGIES.items():
        signals = signal_generator(ohlcv)
        trades, metrics = run_backtest(signals, **options)
        comparison[name] = {"trades": trades, "metrics": metrics}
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
    args = parser.parse_args(argv)

    data = load_ohlcv(args.csv_path)
    comparison = compare_strategies(
        data,
        {
            "initial_capital": args.initial_capital,
            "quantity": args.quantity,
            "transaction_cost_bps": args.transaction_cost_bps,
            "slippage_bps": args.slippage_bps,
        },
    )

    print(f"Bars: {len(data)}")
    if len(data) < 20:
        print(
            "Fewer than 20 bars: Mean Reversion has no full warmup window. "
            "Treat these results as an integration smoke test."
        )

    rows = [
        {"strategy": name, **result["metrics"]}
        for name, result in comparison.items()
    ]
    print(pd.DataFrame(rows).to_string(index=False))


if __name__ == "__main__":
    main()
