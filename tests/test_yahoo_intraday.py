import sys
import types
import unittest
from unittest.mock import MagicMock, patch

import pandas as pd

from data.yahoo_intraday import fetch_yahoo_ohlcv, summarize_coverage


class TestYahooIntraday(unittest.TestCase):

    def test_fetch_normalizes_columns_and_timestamps_to_ist(self):
        index = pd.date_range(
            "2026-12-01 03:45", periods=2, freq="5min", tz="UTC"
        )
        history = pd.DataFrame({
            "Open": [100, 101],
            "High": [101, 102],
            "Low": [99, 100],
            "Close": [100, 101],
            "Volume": [1000, 1200],
        }, index=index)
        ticker = MagicMock()
        ticker.history.return_value = history
        yahoo = types.SimpleNamespace(Ticker=MagicMock(return_value=ticker))

        with patch.dict(sys.modules, {"yfinance": yahoo}):
            result = fetch_yahoo_ohlcv("NIFTYBEES.NS")

        self.assertEqual(
            list(result.columns),
            ["timestamp", "open", "high", "low", "close", "volume"],
        )
        self.assertEqual(str(result.iloc[0]["timestamp"].tz), "Asia/Kolkata")
        self.assertEqual(result.iloc[0]["timestamp"].hour, 9)
        self.assertEqual(result.iloc[0]["timestamp"].minute, 15)
        ticker.history.assert_called_once_with(
            period="60d",
            interval="5m",
            auto_adjust=False,
            actions=False,
        )

    def test_empty_response_is_rejected(self):
        ticker = MagicMock()
        ticker.history.return_value = pd.DataFrame()
        yahoo = types.SimpleNamespace(Ticker=MagicMock(return_value=ticker))

        with patch.dict(sys.modules, {"yfinance": yahoo}):
            with self.assertRaises(ValueError):
                fetch_yahoo_ohlcv("NIFTYBEES.NS")

    def test_coverage_summary_reports_gaps_and_short_sessions(self):
        data = pd.DataFrame({
            "timestamp": pd.to_datetime([
                "2026-12-01 09:15+05:30",
                "2026-12-01 09:25+05:30",
            ]),
        })

        coverage = summarize_coverage(data, interval="5m")

        self.assertEqual(coverage["gaps_over_interval"], 1)
        self.assertEqual(coverage["sessions_below_expected"], 1)
        self.assertEqual(coverage["expected_bars_per_session"], 75)


if __name__ == "__main__":
    unittest.main()
