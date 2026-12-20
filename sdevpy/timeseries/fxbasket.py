""" Cointegrated FX baskets on Bloomberg XXXUSD tickers: trade notionals in market convention, and the
    diagnostics report of a Johansen basket """
import numpy as np
import pandas as pd
from ta.momentum import RSIIndicator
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


def coint_diagnostics(test: dict, df_data: pd.DataFrame, verbose: bool=True, det_order: int=0,
                      k_ar_diff: int=1) -> dict:
    """ Compute the diagnostics of a basket fom Johansen's test results """
    bool_trace_5pct = test['trace (5%)']
    bool_trace_10pct = test['trace (10%)']
    bool_eigen_5pct = test['eigen (5%)']
    bool_eigen_10pct = test['eigen (10%)']
    weights = test['weights']

    # Compute the Johansen dot product series with the estimated weights
    johansen_basket = tst.weighted_series(df_data, weights)

    # Compute the mean reversion time series statistics
    mr_ts = mr.MeanRevertingTimeSeries(johansen_basket)
    mr_level = mr_ts.get_mr_level()
    mr_rate = mr_ts.get_mr_rate()
    time_in_days = mr_ts.get_half_life()
    current_level = mr_ts.get_current_level()
    daily_hist_normal_vol = tst.last_daily_hist_normal_vol(johansen_basket)
    current_zscore = mr_ts.get_current_zscore()

    res_sharpe = mr.compute_sharpe_ratio(mr_level, mr_rate, time_in_days, current_level,
                                         daily_hist_normal_vol, current_zscore)

    sharpe_ratio_half_life = res_sharpe['Sharpe Ratio']

    half_life = mr_ts.get_half_life()
    series_stdev = mr_ts.get_stdev()

    position_df, usd_amount = create_position(df_data, weights)

    what_you_should_trade = list(position_df['market convention notional'].values)
    what_you_should_trade_usd_amount = usd_amount

    rsi_14 = RSIIndicator(johansen_basket, 14).rsi().iloc[-1]

    # Flip the sign of the basket if SD is +ve, to indicate that we sell the basket
    if current_zscore > 0:
        for i in range(len(what_you_should_trade)):
            what_you_should_trade[i] = -what_you_should_trade[i]

        what_you_should_trade_usd_amount = -1 * what_you_should_trade_usd_amount

    if verbose:
        const_pvalue = round(mr_ts.get_const_pvalue(), 8)
        series_pvalue = round(mr_ts.get_series_pvalue(), 8)
        print(' -------------------------------------------------------')
        print(position_df)
        print('USD_amount = ' + str(round(usd_amount, 4)))
        print(' -------------------------------------------------------')
        print('Pass trace test (5%) = ' + str(bool_trace_5pct))
        print('Pass eigen test (5%) = ' + str(bool_eigen_5pct))
        print('Pass trace test (10%) = ' + str(bool_trace_10pct))
        print('Pass eigen test (10%) = ' + str(bool_eigen_10pct))
        # series_johansen = coint_johansen(df_data, det_order, k_ar_diff)
        series_johansen = test['_raw'] # Retrieve directly instead of re-running as previous code above
        print(coint.trace_stats(series_johansen))
        print(coint.eigen_stats(series_johansen))
        print(' -------------------------------------------------------')
        print('Half life = ' + str(round(half_life, 3)))
        print('Const p-value = ' + str(const_pvalue))
        print('Series p-value = ' + str(series_pvalue))
        print('Current zscore = ' + str(round(current_zscore, 3)))
        print('SD Sharpe Ratio = ' + str(round(sharpe_ratio_half_life, 3)))
        print('RSI 14 = ' + str(round(rsi_14, 3)))
        print('Current level = ' + str(round(current_level, 3)))
        print('1mio 1SD in USD = ' + str(round(1e6 * series_stdev, 0)))
        print('Series stdev = ' + str(series_stdev))
        print('MR level = ' + str(mr_level))
        print('MR rate = ' + str(mr_ts.get_mr_rate()))

    rounded_weights = [round(w, 8) for w in weights]

    # Round PX_LAST and what_you_should_trade to 4 decimal for easy printing
    px_last = list(position_df['PX_LAST'].values)
    what_you_should_trade = [round(w, 4) for w in what_you_should_trade]
    px_last = [round(w, 4) for w in px_last]

    return {'Half life': half_life, 'Rounded weights': rounded_weights,
            'What you should trade': what_you_should_trade,
            'What you should trade USD amount': what_you_should_trade_usd_amount,
            'Current zscore': current_zscore,
            'Trace (5%)': bool_trace_5pct, 'Eigen (5%)': bool_eigen_5pct,
            'Trace (10%)': bool_trace_10pct, 'Eigen (10%)': bool_eigen_10pct,
            'Johansen Series': johansen_basket, '1mio 1SD in USD': 1e6 * series_stdev,
            'PX_LAST' : px_last, 'Series stdev': series_stdev, 'MR level': mr_level,
            'Half life Sharpe Ratio': sharpe_ratio_half_life, 'RSI 14': rsi_14}
