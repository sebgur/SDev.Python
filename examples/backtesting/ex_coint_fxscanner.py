""" Screening of cointegrated FX baskets: Johansen test on all combinations of a list of currencies.
How to read it
    With many baskets, some pass by chance, and overlapping baskets pass or fail together. The number that pass
    is compared with the same screening on random walks of the same vols and correlations.
    A currency that is stationary by itself makes most of its baskets pass, whatever the other legs: that is not
    cointegration. Hence the ADF test of each currency.
    Weights and selection only use the formation period: judge a basket on later dates, with ex_coint_fx.py.
"""
from pathlib import Path
import numpy as np
import pandas as pd
from statsmodels.tsa.stattools import adfuller
from sdevpy.backtesting import data
from sdevpy.timeseries import basketscreening as bs


root_path = Path.home() / "temp" / "sdevpy"
use_file_data = False  # False on the first run, to download the spots
ccys = ["EUR", "GBP", "AUD", "NZD", "CAD", "JPY", "CHF", "SGD"]
start_date, end_date = "2015-02-01", "2019-12-31"  # Formation period, after the end of the CHF floor
sizes = (2, 3, 4)  # Currencies per basket
n_simulations = 100  # Screenings of random walks, about 0.2s each

# Fetch data: value of each currency in USD, on common dates
data_path = root_path / "timeseries" / "fxspot"
data_start, data_end = "2015-01-01", "2025-01-01"  # Same files as ex_coint_fx.py
spots = pd.DataFrame({ccy: data.load_prices(f"{ccy}USD=X", data_path, data_start, data_end, use_file_data)['Close']
                      for ccy in ccys}).dropna()
spots = spots[(spots.index.month != 1) | (spots.index.day != 1)]  # Market closed, wrong prices on Yahoo
spots = spots.loc[start_date:end_date]

# Currencies stationary by themselves
print("<><><><> ADF p-value of each currency (low: stationary by itself) <><><><>")
print(pd.Series({ccy: adfuller(spots[ccy])[1] for ccy in ccys}).round(3).to_string())


# Screening, against what random walks give
def n_pass(table):
    """ Number of baskets that pass the trace and eigen tests at 5% """
    return int(((table['Trace Ratio'] > 1.0) & (table['Eigen Ratio'] > 1.0)).sum())

spots = spots[(spots.index.month != 1) | (spots.index.day != 1)]  # Market closed, wrong prices on Yahoo

table = bs.screen_baskets(spots, sizes)
rng = np.random.default_rng(42)
by_chance = [n_pass(bs.screen_baskets(bs.random_walks(spots, rng), sizes)) for _ in range(n_simulations)]
print(f"\n<><><><> Screening of {len(table)} baskets, {start_date} to {end_date} <><><><>")
print(f"Pass at 5%: {n_pass(table)}")
print(f"By chance:  {np.mean(by_chance):.1f} on average, 95% of the time at most {np.percentile(by_chance, 95):.0f}")
table['Weights'] = [np.round(w, 3) for w in table['Weights']]
table.index = ["/".join(basket) for basket in table.index]
print(table.head(20).round(2).to_string())
