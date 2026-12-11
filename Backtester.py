import numpy as np
import pandas as pd


class Backtester:
    def __init__(self, data, initial_balance=10000.0, commission_fee_pct=0.0005,
                 use_trailing_stop=True, atr_multiplier=2.5, slippage_pct=0.0):
        self.data = data.copy().sort_index()
        self.initial_balance = float(initial_balance)
        self.commission_fee_pct = float(commission_fee_pct)
        self.slippage_pct = float(slippage_pct)
        self.use_trailing_stop = use_trailing_stop
        self.atr_multiplier = atr_multiplier
        self.balance = float(initial_balance)
        self.position = 0
        self.trade_history = []
        self.metrics = {}

    def run_simulation(self):
        print(f"Starting historical backtest with ${self.initial_balance:,.2f} virtual balance "
              f"(Trailing Stop: {'ON' if self.use_trailing_stop else 'OFF'})...\n")
        if self.data.empty:
            self.metrics = {}
            return self.initial_balance, 0.0

        balance, position = self.initial_balance, 0
        entry_price, entry_cost = 0.0, 0.0
        highest_price = 0.0
        equity_curve, closed_trades = [], []
        previous_atr = None

        # A close-derived signal is only tradable at the following session's open.
        actions = self.data.get('Action', pd.Series('HOLD', index=self.data.index)).shift(1).fillna('HOLD')
        for (date, row), action in zip(self.data.iterrows(), actions):
            close = float(row['Close'])
            open_price = float(row.get('Open', close))
            low = float(row.get('Low', min(open_price, close)))
            high = float(row.get('High', max(open_price, close)))
            atr = previous_atr if previous_atr is not None else float(row.get('ATR_14', close * 0.02))
            stop_triggered = False
            fill_price = None

            if position > 0 and self.use_trailing_stop and atr > 0:
                stop_level = max(entry_price - 2.0 * atr, highest_price - self.atr_multiplier * atr)
                if open_price <= stop_level:
                    stop_triggered, fill_price = True, open_price
                elif low <= stop_level:
                    stop_triggered, fill_price = True, stop_level

            if position > 0 and (action == 'SELL' or stop_triggered):
                raw_exit = fill_price if stop_triggered else open_price
                effective_exit = raw_exit * (1.0 - self.slippage_pct) * (1.0 - self.commission_fee_pct)
                revenue = position * effective_exit
                pnl = revenue - entry_cost
                pnl_pct = pnl / entry_cost * 100.0 if entry_cost else 0.0
                balance += revenue
                trade = {
                    'Date': date, 'Type': 'SELL', 'Price': raw_exit, 'Shares': position,
                    'PnL': pnl, 'PnL_Pct': pnl_pct,
                    'Reason': 'TRAILING_STOP' if stop_triggered else 'SIGNAL_SELL',
                }
                self.trade_history.append(trade)
                closed_trades.append(trade)
                position = 0

            elif action == 'BUY' and position == 0:
                effective_entry = open_price * (1.0 + self.slippage_pct) * (1.0 + self.commission_fee_pct)
                shares = int(balance // effective_entry) if effective_entry > 0 else 0
                if shares > 0:
                    entry_cost = shares * effective_entry
                    balance -= entry_cost
                    position = shares
                    entry_price = effective_entry
                    highest_price = open_price
                    self.trade_history.append({
                        'Date': date, 'Type': 'BUY', 'Price': open_price, 'Shares': shares,
                    })

            # An opening fill can hit its initial protective stop later in that session.
            if position > 0 and action == 'BUY' and self.use_trailing_stop and atr > 0:
                initial_stop = entry_price - 2.0 * atr
                if low <= initial_stop:
                    effective_exit = initial_stop * (1.0 - self.slippage_pct) * (1.0 - self.commission_fee_pct)
                    revenue = position * effective_exit
                    pnl = revenue - entry_cost
                    balance += revenue
                    trade = {
                        'Date': date, 'Type': 'SELL', 'Price': initial_stop, 'Shares': position,
                        'PnL': pnl, 'PnL_Pct': pnl / entry_cost * 100.0 if entry_cost else 0.0,
                        'Reason': 'TRAILING_STOP',
                    }
                    self.trade_history.append(trade)
                    closed_trades.append(trade)
                    position = 0

            if position > 0:
                highest_price = max(highest_price, high)
            equity_curve.append(balance + position * close)
            current_atr = row.get('ATR_14', np.nan)
            if pd.notna(current_atr):
                previous_atr = float(current_atr)

        last_close = float(self.data.iloc[-1]['Close'])
        final_value = balance + position * last_close
        strategy_roi = (final_value / self.initial_balance - 1.0) * 100.0
        first_open = float(self.data.iloc[0].get('Open', self.data.iloc[0]['Close']))
        benchmark_entry = first_open * (1.0 + self.slippage_pct) * (1.0 + self.commission_fee_pct)
        benchmark_shares = int(self.initial_balance // benchmark_entry) if benchmark_entry > 0 else 0
        benchmark_cash = self.initial_balance - benchmark_shares * benchmark_entry
        benchmark_final = benchmark_cash + benchmark_shares * last_close * (1.0 - self.slippage_pct) * (1.0 - self.commission_fee_pct)
        benchmark_roi = (benchmark_final / self.initial_balance - 1.0) * 100.0
        equity = pd.Series(equity_curve, dtype=float)
        drawdown = (equity - equity.cummax()) / equity.cummax().replace(0, np.nan) * 100.0
        max_drawdown = float(drawdown.min()) if not drawdown.empty else 0.0
        wins = sum(t['PnL'] > 0 for t in closed_trades)
        self.metrics = {
            'Initial_Balance': self.initial_balance,
            'Final_Portfolio': final_value,
            'Strategy_ROI': strategy_roi,
            'Benchmark_ROI': benchmark_roi,
            'Total_Trades': len(self.trade_history),
            'Closed_Trades': len(closed_trades),
            'Win_Rate': wins / len(closed_trades) * 100.0 if closed_trades else 0.0,
            'Max_Drawdown': max_drawdown,
        }
        self.balance, self.position = balance, position
        return final_value, strategy_roi
