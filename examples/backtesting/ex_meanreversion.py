""" Basic backtest of a mean reversion strategy.
Strategy
    Z-score band on the price, with the mean and dispersion taken from a rolling fit of an
    Ornstein-Uhlenbeck (discrete AR(1)) process ds = lambda (sbar - s) dt + sigma dW over the
    last `window` days: z = (Close - MR level) / stationary SD. Long when z < -entry, held until
    z > -exit; short when z > entry, held until z < exit (long_only: no short leg). Windows whose
    fit is not mean reverting, or reverts too slowly (half-life > max_half_life), give no signal.
    This is the single-asset version of the trade in sdevpy.timeseries.cointegration, where the
    traded series is a cointegrated basket instead of a price.
Timing, returns
    See sdevpy.backtesting.engine: traded at the signal's close, held from the next day, cash
    earns the risk-free rate, commission on traded notional. Benchmark is buy-and-hold.
"""
from pathlib import Path
import matplotlib.pyplot as plt
from sdevpy.backtesting import data, engine, metrics, plotting, signals
from sdevpy.timeseries import meanreversion as mr


root_path = Path.home() / "temp" / "sdevpy"
output_path = root_path / "backtesting"
use_file_data = True
ticker = "AAPL"
start_date, end_date = "2020-01-01", "2025-01-01"  # Data, including the warm-up
eval_start = "2020-04-01"  # Evaluation from there to end_date, after the warm-up
commission = 0.001  # 0.1% fee per unit of traded notional
initial_capital = 10_000.0
rf = 1.5 / 100  # Risk-free rate earned on cash
window = 40  # Days in the rolling OU fit
max_half_life = 20  # Days, slower fits are not traded
entry, exit = 2.0, 0.5  # Z-score bands
long_only = False

# Fetch data
df = data.load_prices(ticker, root_path / "timeseries" / "eqspot", start_date, end_date, use_file_data)
close = df['Close']

# Signal: z-score against the rolling OU fit, filtered on the half-life
ou = mr.rolling_mean_reversion_params(close, window)
zscore = ou['Z-Score'].where(ou['Half Life'] <= max_half_life)
signal = signals.zscore_band(zscore, entry, exit, long_only)

# Backtest
bt = engine.run_backtest(close, signal, rf, commission, initial_capital, start=eval_start, end=end_date)
bt = bt.join(ou)

# Output
output_path.mkdir(parents=True, exist_ok=True)
bt.to_csv(output_path / "meanreversion.tsv", sep='\t')
metrics.print_summary(metrics.summary(bt), f"Backtest Results ({ticker})")

fig, (ax_eq, ax_z) = plt.subplots(2, 1, figsize=(12, 8), sharex=True, height_ratios=[2, 1])
title = f"{ticker} Backtest: OU z-score {entry}/{exit}, {window}D window"
plotting.plot_equity(bt, "Mean Reversion Strategy", title, ax_eq)
ax_z.plot(bt.index, bt['Z-Score'], label="Z-score", linewidth=0.8)
ax_z.plot(bt.index, bt['Position'], label="Position", alpha=0.7)
for level in (-entry, -exit, exit, entry):
    ax_z.axhline(level, color='grey', linestyle='--', linewidth=0.6)
ax_z.legend()
ax_z.grid(True, alpha=0.3)
plt.tight_layout()
plt.show()
