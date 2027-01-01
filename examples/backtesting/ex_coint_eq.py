""" Basic backtest of a cointegrated basket (a pair with 2 tickers).
Strategy
    Basket weights (units of each asset) from the Johansen test on [start_date, fit_end], then kept
    fixed. Z-score band on the basket value, with the mean and dispersion taken from a rolling OU fit
    over the last `window` days, as in ex_zscoreband.py: long the basket when z < -entry, held until
    z > -exit; short when z > entry, held until z < exit. Windows whose fit is not mean reverting, or
    reverts too slowly (half-life > max_half_life), give no signal and close any open trade.
Timing, returns
    See sdevpy.backtesting.engine.run_units_backtest: the legs are traded, not the basket value, which can
    cross zero and is only used for the signal. Sized at each entry to a gross value of `notional`, then
    constant units until the exit. Traded at the signal's close, cash earns the risk-free rate, commission
    on the traded value of each leg. The strategy is long/short, so there is no buy-and-hold benchmark.
Caution
    Fitting the weights on dates that are also traded is look-ahead: keep fit_end < eval_start.
"""
from pathlib import Path
import matplotlib.pyplot as plt
import pandas as pd
from sdevpy.backtesting import data, engine, metrics, signals, sizing
from sdevpy.timeseries import cointegration as coint, meanreversion as mr, timeseriestools as tst


root_path = Path.home() / "temp" / "sdevpy"
output_path = root_path / "backtesting"
use_file_data = True  # False on the first run, to download the prices
tickers = ["EWA", "EWC"]  # Any number of assets, e.g. add "IGE"
start_date, end_date = "2015-01-01", "2025-01-01"
fit_end = "2019-12-31"  # Weights fitted from start_date to there
eval_start = "2020-01-02"  # Evaluation from there to end_date
commission = 0.001  # 0.1% fee per unit of traded notional
initial_capital = 10_000.0
notional = initial_capital  # Gross value of the legs at each entry
rf = 1.5 / 100  # Risk-free rate earned on cash
window = 250  # Days in the rolling OU fit
max_half_life = 60  # Days, slower fits are not traded
entry, exit = 2.0, 0.5  # Z-score bands

# Fetch data, on the dates common to all assets
data_path = root_path / "timeseries" / "eqspot"
prices = pd.DataFrame({ticker: data.load_prices(ticker, data_path, start_date, end_date, use_file_data)['Close']
                       for ticker in tickers}).dropna()

# Basket weights: first cointegrating vector on the fit period
johansen = coint.johansen_test(prices.loc[:fit_end])
weights = johansen['weights']
print(f"<><><><> Johansen test up to {fit_end} <><><><>")
print(coint.trace_stats(johansen['_raw']).round(2))
print(coint.eigen_stats(johansen['_raw']).round(2))
print("Weights: " + ", ".join(f"{t} {w:.4f}" for t, w in zip(tickers, weights, strict=True)))

# Signal: z-score of the basket value against its rolling OU fit, filtered on the half-life
basket = tst.combine_series(prices, weights=weights, name='Basket')
ou = mr.rolling_mean_reversion_params(basket, window)
zscore = ou['Z-Score'].where(ou['Half Life'] <= max_half_life)
signal = signals.zscore_band(zscore, entry, exit)

# Backtest
units = sizing.basket_units(signal, prices, weights, notional)
bt = engine.run_units_backtest(prices, units, rf, commission, initial_capital, start=eval_start, end=end_date)
bt = bt.join(ou).join(signal.rename('Signal')).join(units.add_prefix('Units '))

# Output
output_path.mkdir(parents=True, exist_ok=True)
bt.to_csv(output_path / "cointbasket.tsv", sep='\t')
name = "/".join(tickers)
metrics.print_summary(metrics.summary(bt), f"Backtest Results ({name})")

fig, (ax_eq, ax_z) = plt.subplots(2, 1, figsize=(12, 8), sharex=True, height_ratios=[2, 1])
cash_only = initial_capital * (1.0 + bt['drf'].iloc[1:]).cumprod()
ax_eq.plot(bt.index, bt['Strategy_Equity'], label="Cointegrated Basket Strategy", linewidth=2)
ax_eq.plot(cash_only.index, cash_only, label="Cash", alpha=0.7)
ax_eq.set_title(f"{name} Backtest: OU z-score {entry}/{exit}, {window}D window")
ax_eq.set_ylabel("Portfolio Value")
ax_z.plot(bt.index, zscore.loc[bt.index], label="Z-score", linewidth=0.8)
ax_z.plot(bt.index, bt['Signal'], label="Signal", alpha=0.7)
for level in (-entry, -exit, exit, entry):
    ax_z.axhline(level, color='grey', linestyle='--', linewidth=0.6)

for ax in (ax_eq, ax_z):
    ax.legend()
    ax.grid(True, alpha=0.3)
plt.tight_layout()
plt.show()
