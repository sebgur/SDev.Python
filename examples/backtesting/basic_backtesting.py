""" Basic backtest of a moving average crossover strategy.
Strategy
    Dual moving average crossover (here SMA 20/50), a classic trend-following
    (time-series momentum) rule. This is the long/flat variant: long when the short SMA
    is above the long SMA, in cash otherwise. The long/short variant goes short instead
    of flat. Crossings of the short SMA above/below the long one are called golden/death
    crosses, a term mostly used for the 50/200-day pair.
Timing
    The signal is observed at today's close and the position is entered at that same
    close (an idealized market-on-close fill). The position therefore earns from
    tomorrow's return: Position[t] = Signal[t-1].
Returns
    Strategy return = Position * Market return + (1 - Position) * daily risk-free rate
                      - |change in Position| * commission.
    Cash earns the risk-free rate, so flat days have zero excess return. The benchmark is
    buy-and-hold.
Metrics
    Sharpe ratios are computed on daily excess returns over the risk-free rate and
    annualized by sqrt(252), which assumes i.i.d. returns (no autocorrelation).
"""
from pathlib import Path
import yfinance as yf
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt


root_path = Path.home() / "sdevpy"
output_path = root_path / "backtesting"
use_file_data = True
ticker = "AAPL"
start_date, end_date = "2020-01-01", "2025-01-01"
commission = 0.001  # 0.1% fee per trade
initial_capital = 10_000.0
short_window, long_window = 20, 50
rf = 1.5 / 100  # Risk-free rate earned on cash
yearly_trading_days = 252


def annualized_sharpe(returns, rf_daily, yearly_trading_days=252):
    excess = returns - rf_daily
    return excess.mean() / excess.std() * np.sqrt(yearly_trading_days)


# Set paths
data_path = root_path / "timeseries" / "eqspot"
data_path.mkdir(parents=True, exist_ok=True)

# Fetch Historical Data
data_file = data_path / f"{ticker}.tsv"
print(f"Data in file: {data_file}")
if use_file_data:
    df = pd.read_csv(data_file, sep='\t', index_col='Date', parse_dates=True)
else:
    df = yf.download(ticker, start=start_date, end=end_date, progress=False)

    # Flatten MultiIndex columns if yfinance returns them
    if isinstance(df.columns, pd.MultiIndex):
        df.columns = df.columns.get_level_values(0)

    df.to_csv(data_file, sep='\t')

# Add risk-free rate column
df['yrf'] = rf  # Yearly rate. In real life this could be time-dependent.
df['drf'] = (1 + rf) ** (1 / yearly_trading_days) - 1  # Daily rate

# Define Strategy Logic (SMA Crossover)
df["SMA_Short"] = df["Close"].rolling(window=short_window).mean()
df["SMA_Long"] = df["Close"].rolling(window=long_window).mean()

# Define signal: 1 when Short SMA > Long SMA (Long), 0 otherwise (Cash)
df["Signal"] = np.where(df["SMA_Short"] > df["SMA_Long"], 1, 0)

# Enter at today's close after observing today's signal. Earn from tomorrow's return.
df["Position"] = df["Signal"].shift(1)#.fillna(0)

# Calculate Returns & Transaction Costs
df["Market_Return"] = df["Close"].pct_change()#.fillna(0)  # Percentage return between T and T-1
df["Trades"] = df["Position"].diff().abs()#.fillna(0)

# Strategy return = (Position * Market Return) - Transaction Costs
df["Strategy_Return"] = df["Position"] * df["Market_Return"] - df["Trades"] * commission + \
                        (1 - df['Position']) * df['drf']

# Calculate Equity Curves
df["Benchmark_Equity"] = initial_capital * (1 + df["Market_Return"]).cumprod()
df["Strategy_Equity"] = initial_capital * (1 + df["Strategy_Return"]).cumprod()

#### Calculate Metrics ####
# Performance
total_return = (df["Strategy_Equity"].iloc[-1] / initial_capital - 1) * 100
benchmark_return = (df["Benchmark_Equity"].iloc[-1] / initial_capital - 1) * 100

# Annualized Sharpe Ratio
strategy_sharpe = annualized_sharpe(df["Strategy_Return"], df['drf'], yearly_trading_days)
benchmark_sharpe = annualized_sharpe(df["Market_Return"], df['drf'], yearly_trading_days)

# Maximum Drawdown
rolling_max = df["Strategy_Equity"].cummax()
drawdown = (df["Strategy_Equity"] - rolling_max) / rolling_max
max_drawdown = drawdown.min() * 100
df['Drawdown'] = drawdown * 100

#### Output ####
print(df)
df.to_csv(output_path / "result.tsv", sep='\t')

print(f"<><><><> Backtest Results ({ticker}) <><><><>")
print(f"Initial Capital:  ${initial_capital:,.2f}")
print(f"Final Equity:     ${df['Strategy_Equity'].iloc[-1]:,.2f}")
print(f"Strategy Return:  {total_return:.2f}%")
print(f"Benchmark Return: {benchmark_return:.2f}%")
print(f"Strategy Sharpe:  {strategy_sharpe:.4f}")
print(f"Benchmark Sharpe: {benchmark_sharpe:.4f}")
print(f"Max Drawdown:     {max_drawdown:.6f}%")
print(f"Mean return:      {df["Strategy_Return"].mean()*100:.7f}")
print(f"StDev return:     {df["Strategy_Return"].std()*100:.7f}")
print(f"Max point:        ${df["Strategy_Equity"].cummax().max():,.2f}")

# Plot
plt.figure(figsize=(12, 6))
plt.plot(df.index, df["Benchmark_Equity"], label="Buy & Hold (Benchmark)", alpha=0.7)
plt.plot(df.index, df["Strategy_Equity"], label="SMA Crossover Strategy", linewidth=2)
plt.title(f"{ticker} Backtest: {short_window}/{long_window} SMA Crossover")
plt.xlabel("Date")
plt.ylabel("Portfolio Value ($)")
plt.legend()
plt.grid(True, alpha=0.3)
plt.tight_layout()
plt.show()
