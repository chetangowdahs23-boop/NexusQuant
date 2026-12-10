import unittest

import pandas as pd

from research.compare_strategies import compare_strategies


class TestStrategyComparison(unittest.TestCase):

    def test_all_strategies_use_the_same_input_and_return_metrics(self):
        timestamps = pd.date_range(
            "2026-12-01 09:15", periods=25, freq="5min"
        )
        close = [100 + index * 0.1 for index in range(25)]
        data = pd.DataFrame({
            "timestamp": timestamps,
            "open": close,
            "high": [price + 0.1 for price in close],
            "low": [price - 0.1 for price in close],
            "close": close,
            "volume": [1000] * len(close),
        })

        result = compare_strategies(
            data,
            {"transaction_cost_bps": 0, "slippage_bps": 0},
        )

        self.assertEqual(
            set(result),
            {
                "Momentum Breakout",
                "VWAP Trend Continuation",
                "Mean Reversion",
            },
        )
        for strategy_result in result.values():
            self.assertIn("total_trades", strategy_result["metrics"])
            self.assertIn("ending_equity", strategy_result["metrics"])

    def test_empty_input_is_rejected(self):
        with self.assertRaises(ValueError):
            compare_strategies(pd.DataFrame())


if __name__ == "__main__":
    unittest.main()
