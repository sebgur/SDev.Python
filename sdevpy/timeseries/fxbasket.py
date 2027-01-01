""" Cointegrated FX baskets on Bloomberg XXXUSD tickers: trade notionals in market convention, and the
    diagnostics report of a Johansen basket """
import numpy as np
import pandas as pd
from sdevpy.conventions import fxconventions
from sdevpy.timeseries import cointegration as coint
from sdevpy.timeseries import meanreversion as mr
from sdevpy.timeseries import timeseriestools as tst


def is_inverted_quote_bbg(key: str) -> bool:
    if 'USD' not in key:
        raise ValueError(f"Unrecognized FX ticker (expected an XXXUSD-style Bloomberg ticker): {key}")

    ccy = key.split('USD')[0]
    if len(ccy) != 3:
        raise ValueError(f"Unrecognized FX ticker (expected an XXXUSD-style ticker): {key}")

    return fxconventions.is_inverted_quote(ccy)


def create_position(df_data, weights):
    name_list = list(df_data.keys())
    xxxusd_last = df_data.iloc[-1].values
    n = len(name_list)

    # Initialize
    weights_market_convention = np.array(weights, dtype=float)
    fx_market_convention = np.array(xxxusd_last)

    # Compute the weights in market convention quoting
    for x in range(n):
        if is_inverted_quote_bbg(name_list[x]):
            weights_market_convention[x] = -xxxusd_last[x] * weights[x]
            fx_market_convention[x] = 1.0 / fx_market_convention[x]

    # Compute USD amount
    usd_amount = 0
    for x in range(n):
        if is_inverted_quote_bbg(name_list[x]): # Like SGDUSD or CNHUSD
            usd_amount += weights_market_convention[x]
        else: # Like GBPUSD, AUDUSD
            usd_amount += -weights[x] * fx_market_convention[x]

    res_df = pd.DataFrame(list(zip(weights, fx_market_convention, weights_market_convention, strict=True)),
                          index = name_list,
                          columns=['weights', 'PX_LAST', 'market convention notional'])

    return res_df, usd_amount


def coint_diagnostics(test: dict, df_data: pd.DataFrame, verbose: bool=True) -> dict:
    """ Diagnostics of an FX basket from johansen_test results: state of the basket, and the trade towards
        its mean in market convention notionals """
    weights = test['weights']

    # Compute the Johansen dot product series with the estimated weights
    basket = tst.combine_series(df_data, weights=weights, name='Basket')

    # Mean reversion diagnostics on the basket
    diag = mr.mean_reversion_diagnostics(basket)
    zscore = diag['Z-Score']
    if np.isnan(zscore):
        raise ValueError("Basket is not mean reverting: no level or z-score to trade on")

    direction = -1 if zscore > 0 else 1  # Mean reversion: sell the basket when rich, else buy
    sharpe_ratio = direction * diag['Long Sharpe']
    position_df, usd_amount = create_position(df_data, weights)

    if verbose:
        _print_diagnostics(test, diag, sharpe_ratio, position_df, usd_amount)

    return {'Half life': diag['Half Life'], 'Rounded weights': [round(w, 8) for w in weights],
            'What you should trade': [round(direction*n, 4) for n in position_df['market convention notional'].values],
            'What you should trade USD amount': direction * usd_amount,
            'Current zscore': zscore,
            'Trace (5%)': test['trace (5%)'], 'Eigen (5%)': test['eigen (5%)'],
            'Trace (10%)': test['trace (10%)'], 'Eigen (10%)': test['eigen (10%)'],
            'Johansen Series': basket, '1mio 1SD in USD': 1e6 * diag['Stationary SD'],
            'PX_LAST' : [round(px, 4) for px in position_df['PX_LAST']],
            'Series stdev': diag['Stationary SD'], 'MR level': diag['MR Level'],
            'Half life Sharpe Ratio': sharpe_ratio, 'RSI 14': diag['RSI 14']}


def _print_diagnostics(test: dict, diag: dict, sharpe_ratio: float, position_df: pd.DataFrame,
                       usd_amount: float) -> None:
    """ Report of coint_diagnostics """
    line = ' -------------------------------------------------------'
    print(line)
    print(position_df)
    print('USD_amount = ' + str(round(usd_amount, 4)))
    print(line)
    for level in ('5%', '10%'):
        for name in ('trace', 'eigen'):
            print(f"Pass {name} test ({level}) = {test[f'{name} ({level})']}")
    print(coint.trace_stats(test['_raw']))
    print(coint.eigen_stats(test['_raw']))
    print(line)
    print(f"Half life = {round(diag['Half Life'], 3)}")
    print(f"DF p-value = {round(diag['DF p-value'], 8)}")
    print(f"Current zscore = {round(diag['Z-Score'], 3)}")
    print(f"SD Sharpe Ratio = {round(sharpe_ratio, 3)}")
    print(f"RSI 14 = {round(diag['RSI 14'], 3)}")
    print(f"Current level = {round(diag['Level'], 3)}")
    print(f"1mio 1SD in USD = {round(1e6 * diag['Stationary SD'], 0)}")
    print(f"Series stdev = {diag['Stationary SD']}")
    print(f"MR level = {diag['MR Level']}")
    print(f"MR rate = {diag['MR Rate']}")
