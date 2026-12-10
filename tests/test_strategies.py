import unittest

import pandas as pd

from strategies.mean_reversion import generate_signals as mean_reversion_signals
from strategies.momentum_breakout import generate_signals as momentum_breakout_signals
from strategies.vwap_trend_continuation import generate_signals as vwap_signals


class TestMomentumBreakout(unittest.TestCase):

    def test_breakout_requires_previous_range_and_volume_confirmation(self):
        data = pd.DataFrame({
            "high": [100, 101, 102, 103, 104, 110],
            "low": [98, 99, 100, 101, 102, 105],
            "close": [99, 100, 101, 102, 103, 109],
            "volume": [1000, 1000, 1000, 1000, 1000, 3000],
        })

        result = momentum_breakout_signals(data)

        self.assertEqual(result.iloc[-1]["previous_high"], 104)
        self.assertTrue(result.iloc[-1]["volume_confirmed"])
        self.assertEqual(result.iloc[-1]["signal"], "BUY")
        self.assertTrue((result.iloc[:-1]["signal"] == "HOLD").all())


class TestVwapTrendContinuation(unittest.TestCase):

    def test_vwap_resets_each_session_and_confirms_trend(self):
        data = pd.DataFrame({
            "timestamp": pd.to_datetime([
                "2026-12-01 09:15",
                "2026-12-01 09:20",
                "2026-12-01 09:25",
                "2026-12-02 09:15",
                "2026-12-02 09:20",
            ]),
            "high": [100, 101, 102, 50, 49],
            "low": [100, 101, 102, 50, 49],
            "close": [100, 101, 102, 50, 49],
            "volume": [10, 10, 10, 10, 10],
        })

        result = vwap_signals(data)

        self.assertEqual(result.loc[1, "signal"], "BUY")
        self.assertEqual(result.loc[3, "vwap"], 50)
        self.assertEqual(result.loc[3, "signal"], "HOLD")
        self.assertEqual(result.loc[4, "signal"], "SELL")


class TestMeanReversion(unittest.TestCase):

    def test_lower_and_upper_deviations_create_reversal_signals(self):
        lower = pd.DataFrame({"close": [10, 10, 10, 4]})
        upper = pd.DataFrame({"close": [10, 10, 10, 16]})

        lower_result = mean_reversion_signals(lower, lookback=3, entry_z=1)
        upper_result = mean_reversion_signals(upper, lookback=3, entry_z=1)

        self.assertEqual(lower_result.iloc[-1]["signal"], "BUY")
        self.assertEqual(upper_result.iloc[-1]["signal"], "SELL")
        self.assertEqual(lower_result.iloc[2]["signal"], "HOLD")

    def test_invalid_lookback_is_rejected(self):
        with self.assertRaises(ValueError):
            mean_reversion_signals(pd.DataFrame({"close": [1, 2]}), lookback=1)


if __name__ == "__main__":
    unittest.main()
