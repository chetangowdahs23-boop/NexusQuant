
import unittest
import pandas as pd

from backtesting.engine import run_backtest


def make_data(signal, exit_high, exit_low, exit_open=102):
    exit_close = 101

    valid_high = max(exit_high, exit_open, exit_close)
    valid_low = min(exit_low, exit_open, exit_close)

    return pd.DataFrame({
        "timestamp": pd.date_range(
            "2026-12-01 09:15", periods=3, freq="5min"
        ),
        "open": [100, 100, exit_open],
        "high": [101, 101, valid_high],
        "low": [99, 99, valid_low],
        "close": [100, 100, exit_close],
        "signal": [signal, "HOLD", "HOLD"],
    })


class TestBacktestingEngine(unittest.TestCase):

    def test_long_target(self):
        df = make_data("BUY", 105, 101)
        trades, _ = run_backtest(
            df, transaction_cost_bps=0, slippage_bps=0
        )
        self.assertEqual(trades.iloc[0]["exit_reason"], "TARGET")

    def test_long_stop_loss(self):
        df = make_data("BUY", 101, 97)
        trades, _ = run_backtest(
            df, transaction_cost_bps=0, slippage_bps=0
        )
        self.assertEqual(trades.iloc[0]["exit_reason"], "STOP_LOSS")

    def test_short_target(self):
        df = make_data("SELL", 99, 95, exit_open=98)
        trades, _ = run_backtest(
            df, transaction_cost_bps=0, slippage_bps=0
        )
        self.assertEqual(trades.iloc[0]["exit_reason"], "TARGET")

    def test_short_stop_loss(self):
        df = make_data("SELL", 103, 99, exit_open=102)
        trades, _ = run_backtest(
            df, transaction_cost_bps=0, slippage_bps=0
        )
        self.assertEqual(trades.iloc[0]["exit_reason"], "STOP_LOSS")

    def test_stop_first_when_both_levels_touched(self):
        df = make_data("BUY", 105, 97)
        trades, _ = run_backtest(
            df, transaction_cost_bps=0, slippage_bps=0
        )
        self.assertEqual(trades.iloc[0]["exit_reason"], "STOP_LOSS")

    def test_gap_through_long_stop(self):
        df = make_data("BUY", 97, 95, exit_open=96)
        trades, _ = run_backtest(
            df, transaction_cost_bps=0, slippage_bps=0
        )
        self.assertEqual(trades.iloc[0]["exit_price"], 96)

    def test_transaction_costs_reduce_profit(self):
        df = make_data("BUY", 105, 101)

        free_trades, _ = run_backtest(
            df, transaction_cost_bps=0, slippage_bps=0
        )

        paid_trades, _ = run_backtest(
            df, transaction_cost_bps=5, slippage_bps=2
        )

        self.assertGreater(
            free_trades.iloc[0]["net_pnl"],
            paid_trades.iloc[0]["net_pnl"],
        )

    def test_no_trade(self):
        df = make_data("HOLD", 105, 99)
        trades, metrics = run_backtest(df)

        self.assertTrue(trades.empty)
        self.assertEqual(metrics["total_trades"], 0)
        self.assertIsNone(metrics["profit_factor"])


if __name__ == "__main__":
    unittest.main()
