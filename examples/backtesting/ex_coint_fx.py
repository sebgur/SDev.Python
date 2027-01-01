""" Basic backtest of a cointegrated FX basket, against USD.
Strategy
    As in ex_cointbasket.py, on XXXUSD spots: Johansen weights (units of each currency) fitted on
    [start_date, fit_end], then z-score band on the basket value, with a rolling OU fit filtered on
    its half-life.
Carry
    A currency held earns its deposit rate, and a currency sold short pays it. The signal and the sizing use
    the spots, the P&L uses total return prices: value in USD of 1 unit of currency deposited at the first
    date. The USD cash, including the proceeds of the short legs, earns the USD rate in the engine, so
    each leg earns its rate differential. Rates are constant, about their 2020-2024 averages.
Timing, returns
    See sdevpy.backtesting.engine.run_units_backtest. FX trades on about 260 days a year.
"""
from pathlib import Path
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sdevpy.backtesting import data, engine, metrics, signals, sizing
from sdevpy.timeseries import cointegration as coint, meanreversion as mr, timeseriestools as tst


root_path = Path.home() / "temp" / "sdevpy"
output_path = root_path / "backtesting"
use_file_data = True  # False on the first run, to download the spots
deposit_rates = {'EUR': 1.1 / 100, 'JPY': 0.0, 'SGD': 1.9 / 100}  # Currencies of the basket, yearly rates
rf = 2.4 / 100  # USD rate earned on cash
start_date, end_date = "2015-01-01", "2025-01-01"
fit_end = "2019-12-31"  # Weights fitted from start_date to there
eval_start = "2020-01-02"  # Evaluation from there to end_date
commission = 0.0001  # 1bp per unit of traded notional
initial_capital = 10_000.0
notional = initial_capital  # Gross USD value of the legs at each entry
yearly_days = 260
window = 250  # Days in the rolling OU fit
max_half_life = 60  # Days, slower fits are not traded
entry, exit = 2.0, 0.5  # Z-score bands

# Fetch data: value of each currency in USD, on common dates
data_path = root_path / "timeseries" / "fxspot"
ccys = list(deposit_rates)
spots = pd.DataFrame({ccy: data.load_prices(f"{ccy}USD=X", data_path, start_date, end_date, use_file_data)['Close']
                      for ccy in ccys}).dropna()

# Total return prices: 1 unit of currency deposited at the first date grows to `deposits` units
daily_rates = engine.daily_rate(pd.Series(deposit_rates), yearly_days)
deposits = pd.DataFrame({ccy: (1.0 + daily_rates[ccy]) ** np.arange(len(spots)) for ccy in ccys}, index=spots.index)
total_return_prices = spots * deposits

# Basket weights: first cointegrating vector on the fit period
johansen = coint.johansen_test(spots.loc[:fit_end])
weights = johansen['weights']
print(f"<><><><> Johansen test up to {fit_end} <><><><>")
print(coint.trace_stats(johansen['_raw']).round(2))
print(coint.eigen_stats(johansen['_raw']).round(2))
print("Weights: " + ", ".join(f"{ccy} {w:.4f}" for ccy, w in zip(ccys, weights, strict=True)))

# Signal: z-score of the basket value against its rolling OU fit, filtered on the half-life
basket = tst.combine_series(spots, weights=weights, name='Basket')
ou = mr.rolling_mean_reversion_params(basket, window)
zscore = ou['Z-Score'].where(ou['Half Life'] <= max_half_life)
signal = signals.zscore_band(zscore, entry, exit)

# Units of currency at each entry, converted into units of the deposits (then constant: interest is reinvested)
currency_units = sizing.basket_units(signal, spots, weights, notional)
entry_deposits = deposits[signal != signal.shift(1)].reindex(deposits.index).ffill()
units = currency_units / entry_deposits

# Backtest
bt = engine.run_units_backtest(total_return_prices, units, rf, commission, initial_capital, yearly_days,
                               start=eval_start, end=end_date)
bt = bt.join(ou).join(signal.rename('Signal')).join(currency_units.add_prefix('Units '))

# Output
output_path.mkdir(parents=True, exist_ok=True)
bt.to_csv(output_path / "fxbasket.tsv", sep='\t')
name = "/".join(ccys)
metrics.print_summary(metrics.summary(bt, yearly_days), f"Backtest Results ({name})")

fig, (ax_eq, ax_z) = plt.subplots(2, 1, figsize=(12, 8), sharex=True, height_ratios=[2, 1])
cash_only = initial_capital * (1.0 + bt['drf'].iloc[1:]).cumprod()
ax_eq.plot(bt.index, bt['Strategy_Equity'], label="FX Basket Strategy", linewidth=2)
ax_eq.plot(cash_only.index, cash_only, label="Cash", alpha=0.7)
ax_eq.set_title(f"{name} Backtest: OU z-score {entry}/{exit}, {window}D window")
ax_eq.set_ylabel("Portfolio Value (USD)")
ax_z.plot(bt.index, zscore.loc[bt.index], label="Z-score", linewidth=0.8)
ax_z.plot(bt.index, bt['Signal'], label="Signal", alpha=0.7)
for level in (-entry, -exit, exit, entry):
    ax_z.axhline(level, color='grey', linestyle='--', linewidth=0.6)
for ax in (ax_eq, ax_z):
    ax.legend()
    ax.grid(True, alpha=0.3)
plt.tight_layout()
plt.show()
