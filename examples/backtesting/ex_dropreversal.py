""" Backtest of a drop reversal (buy the dip) strategy.
Strategy
    Buy at the close of a day where the stock falls by more than `drop`, sell at the first close at least
    `target` above the entry close. One trade at a time, no stop-loss.
Timing, returns
    See sdevpy.backtesting.engine: traded at the signal's close, held from the next day, cash
    earns the risk-free rate, commission on traded notional. Benchmark is buy-and-hold.
"""
from pathlib import Path
import matplotlib.pyplot as plt
from sdevpy.backtesting import data, engine, metrics, plotting, signals


############ TODO #############################
# Isn't this starting by a sell?
# Bring its nice buy/sell plot triangles to the other ones, if not to the base plotting

root_path = Path.home() / "temp" / "sdevpy"
output_path = root_path / "backtesting"
use_file_data = True
ticker = "AAPL"
start_date, end_date = "2020-01-01", "2025-01-01"
eval_start = "2020-04-01"
commission = 0.001  # 0.1% fee per unit of traded notional
initial_capital = 10_000.0
rf = 1.5 / 100  # Risk-free rate earned on cash
drop = 2.0 / 100  # Entry: one-day return below -drop
target = 2.5 / 100  # Exit: close at least (1 + target) x entry close

# Fetch data
df = data.load_prices(ticker, root_path / "timeseries" / "eqspot", start_date, end_date, use_file_data)
close = df['Close']

# Signal and backtest
signal = signals.drop_reversal(close, drop, target)
bt = engine.run_backtest(close, signal, rf, commission, initial_capital, start=eval_start, end=end_date)

# Output
output_path.mkdir(parents=True, exist_ok=True)
bt.to_csv(output_path / "dropreversal.tsv", sep='\t')
metrics.print_summary(metrics.summary(bt), f"Backtest Results ({ticker})")

fig, (ax_eq, ax_px) = plt.subplots(2, 1, figsize=(12, 8), sharex=True, height_ratios=[1, 1])
title = f"{ticker} Backtest: drop reversal, drop {drop:.1%}, target {target:.1%}"
plotting.plot_equity(bt, "Drop Reversal Strategy", title, ax_eq)
trades = bt['Signal'].diff()
entries, exits = bt.index[trades > 0], bt.index[trades < 0]
ax_px.plot(bt.index, bt['Close'], label="Close", linewidth=0.8)
ax_px.scatter(entries, bt.loc[entries, 'Close'], marker='^', color='green', label="Buy", zorder=3)
ax_px.scatter(exits, bt.loc[exits, 'Close'], marker='v', color='red', label="Sell", zorder=3)
ax_px.legend()
ax_px.grid(True, alpha=0.3)
plt.tight_layout()
plt.show()
