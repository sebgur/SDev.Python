""" Basic backtest of a moving average crossover strategy.
Strategy
    Dual moving average crossover (here SMA 20/50), a classic trend-following
    (time-series momentum) rule. This is the long/flat variant: long when the short SMA
    is above the long SMA, in cash otherwise. The long/short variant goes short instead
    of flat. Crossings of the short SMA above/below the long one are called golden/death
    crosses, a term mostly used for the 50/200-day pair.
Timing, returns
    See sdevpy.backtesting.engine: traded at the signal's close, held from the next day, cash
    earns the risk-free rate, commission on traded notional. Benchmark is buy-and-hold.
"""
from pathlib import Path
import matplotlib.pyplot as plt
from sdevpy.backtesting import data, engine, metrics, plotting, signals


root_path = Path.home() / "temp" / "sdevpy"
output_path = root_path / "backtesting"
use_file_data = True
ticker = "AAPL"
start_date, end_date = "2020-01-01", "2025-01-01"  # Data, including the warm-up
eval_start = "2020-04-01"  # Evaluation from there to end_date, after the warm-up
commission = 0.001  # 0.1% fee per trade
initial_capital = 10_000.0
short_window, long_window = 20, 50
rf = 1.5 / 100  # Risk-free rate earned on cash


# Set paths
data_path = root_path / "timeseries" / "eqspot"
data_path.mkdir(parents=True, exist_ok=True)

# Fetch Historical Data
df = data.load_prices(ticker, data_path, start_date, end_date, use_file_data)

# Define signal: 1 when Short SMA > Long SMA (Long), 0 otherwise (Cash)
signal = signals.sma_crossover(df["Close"], short_window, long_window)

# Run backtesting
bt = engine.run_backtest(df['Close'], signal, rf, commission, initial_capital, start=eval_start, end=end_date)

#### Output ####
output_path.mkdir(parents=True, exist_ok=True)
bt.to_csv(output_path / "result.tsv", sep='\t')
metrics.print_summary(metrics.summary(bt), f"Backtest Results ({ticker})")

# Plot
plotting.plot_equity(bt, "SMA Crossover Strategy", f"{ticker} Backtest: {short_window}/{long_window} SMA Crossover")
plt.tight_layout()
plt.show()
