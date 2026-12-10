
import math
import pandas as pd


def _check_exit(position, candle, stop_loss_pct, target_pct):
    """Check stop-loss and target using conservative OHLC assumptions."""

    direction = position["direction"]
    entry = position["entry_price"]

    if direction == 1:
        stop = entry * (1 - stop_loss_pct)
        target = entry * (1 + target_pct)

        if candle.open <= stop:
            return candle.open, "STOP_LOSS"
        if candle.open >= target:
            return candle.open, "TARGET"

        if candle.low <= stop:
            return stop, "STOP_LOSS"
        if candle.high >= target:
            return target, "TARGET"

    else:
        stop = entry * (1 + stop_loss_pct)
        target = entry * (1 - target_pct)

        if candle.open >= stop:
            return candle.open, "STOP_LOSS"
        if candle.open <= target:
            return candle.open, "TARGET"

        if candle.high >= stop:
            return stop, "STOP_LOSS"
        if candle.low <= target:
            return target, "TARGET"

    return None, None


def run_backtest(
    df,
    initial_capital=100000,
    quantity=1,
    stop_loss_pct=0.02,
    target_pct=0.04,
    transaction_cost_bps=5,
    slippage_bps=2,
    close_at_session_end=False,
):
    """
    Backtest BUY and SELL signals.

    A signal at candle close is executed at the next candle's open.
    Only one position can be open at a time.

    Costs and slippage are applied on both entry and exit.
    Drawdown uses bar-close mark-to-market equity.
    Positions can be flattened at each observed session boundary.
    """

    required = {
        "timestamp", "open", "high", "low",
        "close", "signal"
    }

    missing = required - set(df.columns)
    if missing:
        raise ValueError(f"Missing columns: {sorted(missing)}")

    if df.empty:
        raise ValueError("Cannot backtest an empty DataFrame.")

    if initial_capital <= 0 or quantity <= 0:
        raise ValueError("Capital and quantity must be positive.")

    if not 0 < stop_loss_pct < 1:
        raise ValueError("Stop-loss must be between 0 and 1.")

    if not 0 < target_pct < 1:
        raise ValueError("Target must be between 0 and 1.")

    if transaction_cost_bps < 0 or slippage_bps < 0:
        raise ValueError("Costs and slippage cannot be negative.")

    data = df.copy().reset_index(drop=True)
    data["timestamp"] = pd.to_datetime(
        data["timestamp"], errors="coerce"
    )

    if data["timestamp"].isna().any():
        raise ValueError("Invalid timestamps found.")

    if data["timestamp"].duplicated().any():
        raise ValueError("Duplicate timestamps found.")

    if not data["timestamp"].is_monotonic_increasing:
        raise ValueError("Data must be sorted chronologically.")

    price_columns = ["open", "high", "low", "close"]

    for col in price_columns:
        data[col] = pd.to_numeric(data[col], errors="coerce")

    if data[price_columns].isna().any().any():
        raise ValueError("Missing or non-numeric prices found.")

    if not data[price_columns].map(math.isfinite).all().all():
        raise ValueError("Infinite prices found.")

    if (data[price_columns] <= 0).any().any():
        raise ValueError("Prices must be positive.")

    if (data["high"] < data[["open", "close", "low"]].max(axis=1)).any():
        raise ValueError("Invalid high prices.")

    if (data["low"] > data[["open", "close", "high"]].min(axis=1)).any():
        raise ValueError("Invalid low prices.")

    valid_signals = {"BUY", "SELL", "HOLD"}

    if data["signal"].isna().any():
        raise ValueError("Missing signals found.")

    if not set(data["signal"].unique()).issubset(valid_signals):
        raise ValueError("Signals must be BUY, SELL or HOLD.")

    slippage = slippage_bps / 10000
    cost_rate = transaction_cost_bps / 10000

    trades = []
    position = None
    realized_pnl = 0.0
    equity_values = []

    def close_position(raw_exit_price, exit_time, reason):
        nonlocal realized_pnl

        direction = position["direction"]

        # Slippage makes the exit worse for the trader.
        exit_price = (
            raw_exit_price * (1 - slippage)
            if direction == 1
            else raw_exit_price * (1 + slippage)
        )

        gross_pnl = (
            (exit_price - position["entry_price"])
            * direction
            * quantity
        )

        entry_cost = position["entry_price"] * quantity * cost_rate
        exit_cost = exit_price * quantity * cost_rate
        total_cost = entry_cost + exit_cost
        net_pnl = gross_pnl - total_cost

        realized_pnl += net_pnl

        trades.append({
            "signal_time": position["signal_time"],
            "entry_time": position["entry_time"],
            "exit_time": exit_time,
            "side": position["side"],
            "quantity": quantity,
            "entry_price": round(position["entry_price"], 4),
            "exit_price": round(exit_price, 4),
            "gross_pnl": round(gross_pnl, 4),
            "transaction_cost": round(total_cost, 4),
            "net_pnl": round(net_pnl, 4),
            "exit_reason": reason,
        })

    def current_equity(mark_price):
        """Calculate equity including estimated liquidation costs."""

        if position is None:
            return initial_capital + realized_pnl

        direction = position["direction"]

        liquidation_price = (
            mark_price * (1 - slippage)
            if direction == 1
            else mark_price * (1 + slippage)
        )

        unrealized_gross = (
            (liquidation_price - position["entry_price"])
            * direction
            * quantity
        )

        entry_cost = position["entry_price"] * quantity * cost_rate
        estimated_exit_cost = liquidation_price * quantity * cost_rate

        return (
            initial_capital
            + realized_pnl
            + unrealized_gross
            - entry_cost
            - estimated_exit_cost
        )

    for i in range(len(data)):
        candle = data.iloc[i]

        # Manage an existing position before considering new signals.
        if position is not None:
            exit_price, reason = _check_exit(
                position, candle, stop_loss_pct, target_pct
            )

            if reason is not None:
                close_position(exit_price, candle.timestamp, reason)
                position = None

                # No new entry on the same candle as an exit.
                equity_values.append(initial_capital + realized_pnl)
                continue

        # A signal on the previous candle can enter at this candle's open.
        if position is None and i > 0:
            previous_candle = data.iloc[i - 1]
            signal = previous_candle["signal"]
            same_session = (
                previous_candle.timestamp.date() == candle.timestamp.date()
            )

            if signal in ("BUY", "SELL") and (
                not close_at_session_end or same_session
            ):
                direction = 1 if signal == "BUY" else -1
                raw_entry = candle.open

                entry_price = (
                    raw_entry * (1 + slippage)
                    if direction == 1
                    else raw_entry * (1 - slippage)
                )

                position = {
                    "direction": direction,
                    "side": signal,
                    "entry_price": entry_price,
                    "signal_time": data.iloc[i - 1].timestamp,
                    "entry_time": candle.timestamp,
                }

                # Check whether stop or target is reached in entry candle.
                exit_price, reason = _check_exit(
                    position, candle, stop_loss_pct, target_pct
                )

                if reason is not None:
                    close_position(exit_price, candle.timestamp, reason)
                    position = None

        session_ends_here = i == len(data) - 1
        if not session_ends_here:
            session_ends_here = (
                candle.timestamp.date()
                != data.iloc[i + 1].timestamp.date()
            )

        if position is not None and close_at_session_end and session_ends_here:
            close_position(candle.close, candle.timestamp, "END_OF_SESSION")
            position = None

        equity_values.append(current_equity(candle.close))

    # Close any remaining position at the final candle's close.
    if position is not None:
        close_position(
            data.iloc[-1].close,
            data.iloc[-1].timestamp,
            "END_OF_DATA",
        )
        position = None
        equity_values[-1] = initial_capital + realized_pnl

    trades_df = pd.DataFrame(trades)

    equity = pd.Series(equity_values, dtype=float)
    peak = equity.cummax()
    drawdown = (equity - peak) / peak * 100

    if trades_df.empty:
        metrics = {
            "total_trades": 0,
            "winning_trades": 0,
            "losing_trades": 0,
            "win_rate_pct": 0.0,
            "net_pnl": 0.0,
            "profit_factor": None,
            "max_drawdown_pct": round(float(abs(drawdown.min())), 2),
            "ending_equity": round(initial_capital, 2),
        }
        return trades_df, metrics

    wins = trades_df.loc[trades_df["net_pnl"] > 0, "net_pnl"]
    losses = trades_df.loc[trades_df["net_pnl"] < 0, "net_pnl"]

    gross_wins = float(wins.sum())
    gross_losses = float(abs(losses.sum()))

    profit_factor = (
        gross_wins / gross_losses
        if gross_losses > 0
        else None
    )

    net_pnl = float(trades_df["net_pnl"].sum())

    metrics = {
        "total_trades": int(len(trades_df)),
        "winning_trades": int(len(wins)),
        "losing_trades": int(len(losses)),
        "win_rate_pct": round(len(wins) / len(trades_df) * 100, 2),
        "net_pnl": round(net_pnl, 2),
        "profit_factor": (
            round(profit_factor, 3)
            if profit_factor is not None
            else None
        ),
        "max_drawdown_pct": round(float(abs(drawdown.min())), 2),
        "ending_equity": round(initial_capital + net_pnl, 2),
    }

    return trades_df, metrics
