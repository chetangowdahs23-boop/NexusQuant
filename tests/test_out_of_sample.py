import unittest
from unittest.mock import patch

import pandas as pd

from research.compare_strategies import DEFAULT_STRATEGIES, evaluate_out_of_sample


class TestOutOfSampleEvaluation(unittest.TestCase):

    def test_last_train_signal_can_enter_at_first_test_open(self):
        timestamps = pd.date_range(
            "2026-12-01 09:15", periods=10, freq="5min"
        )
        data = pd.DataFrame({
            "timestamp": timestamps,
            "open": [100] * 10,
            "high": [101] * 10,
            "low": [99] * 10,
            "close": [100] * 10,
            "volume": [1000] * 10,
        })

        def boundary_signal(frame):
            result = frame.copy()
            result["signal"] = "HOLD"
            result.loc[6, "signal"] = "BUY"
            return result

        with patch.dict(
            DEFAULT_STRATEGIES,
            {"Boundary": boundary_signal},
            clear=True,
        ):
            result = evaluate_out_of_sample(
                data,
                test_fraction=0.3,
                backtest_options={
                    "transaction_cost_bps": 0,
                    "slippage_bps": 0,
                },
            )

        boundary = result["Boundary"]
        self.assertEqual(boundary["train"]["metrics"]["total_trades"], 0)
        self.assertEqual(boundary["test"]["metrics"]["total_trades"], 1)
        self.assertEqual(
            boundary["test"]["trades"].iloc[0]["entry_time"],
            timestamps[7],
        )

    def test_invalid_test_fraction_is_rejected(self):
        data = pd.DataFrame({"close": [1, 2, 3, 4]})
        with self.assertRaises(ValueError):
            evaluate_out_of_sample(data, test_fraction=1)


if __name__ == "__main__":
    unittest.main()
