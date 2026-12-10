# NexusQuant
AI-powered quantitative research and trading

## Strategy research

The initial strategy set contains:

- Momentum Breakout: breaks the previous five-bar high or low with volume at least 1.5 times the previous five-bar average.
- VWAP Trend Continuation: signals above or below session VWAP when the close continues in the same direction as the prior bar.
- Mean Reversion: signals at or beyond two standard deviations from the rolling 20-bar close mean.

Fetch recent Yahoo 5-minute candles and run the chronological holdout comparison from the project root:

```text
python -m data.yahoo_intraday --symbol NIFTYBEES.NS
python -m research.compare_strategies data/raw/NIFTYBEES_5m_60d.csv --test-fraction 0.3
```

Yahoo intraday history is limited to the latest 60 days. This no-login source supports workflow testing; prefer broker or licensed exchange history for authoritative research.

The runner applies the same backtest and cost settings to every strategy and closes positions at each session end. The bundled 10-bar sample only checks that the workflow runs; it is too short to evaluate the strategies. Use a substantial, validated historical dataset and out-of-sample periods before interpreting results.
