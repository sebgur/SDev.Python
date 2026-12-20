""" After-the-fact study of a single mean reversion trade on a fixed basket: realized returns and
    drawdowns over 2, 5 and 10 days after the trade date, in units of the basket's stdev """
import numpy as np
import pandas as pd
import math
from sdevpy.timeseries import timeseriestools as tst


def backtest_one_trade(from_date: str, trade_date: str, now_date: str, df_data: pd.DataFrame,
                       weights: list[float], zscore_trade_date: float) -> dict:
    """ Given a fixed basket, from date, trade date, now date, compute the sharpe ratio, z_score,
        5D realized return and 10D realized return from trade date """
    # Compute the basket up to NOW, because we need the realized 5D and 10D returns
    series_up_to_now = tst.weighted_series(df_data.loc[from_date:now_date], weights)

    # Compute the stdev as if we were on the TRADE DATE, this is used for computing the return in terms of ZScore
    stdev_to_tdate = np.std(series_up_to_now.loc[:trade_date])
    series_tdate_to_now = series_up_to_now.loc[trade_date:now_date]

    returns2d_from_tdate = tst.x_day_historical_returns_in_sd(series_tdate_to_now, 2, stdev_to_tdate).iloc[0]
    returns5d_from_tdate = tst.x_day_historical_returns_in_sd(series_tdate_to_now, 5, stdev_to_tdate).iloc[0]
    returns10d_from_tdate = tst.x_day_historical_returns_in_sd(series_tdate_to_now, 10, stdev_to_tdate).iloc[0]

    min_max_res_2d = tst.min_max_return_x_days_in_sd(series_tdate_to_now, 2, stdev_to_tdate).iloc[0]
    min_2d_rtns_in_sd = min_max_res_2d['min']
    max_2d_rtns_in_sd = min_max_res_2d['max']

    min_max_res_5d = tst.min_max_return_x_days_in_sd(series_tdate_to_now, 5, stdev_to_tdate).iloc[0]
    min_5d_rtns_in_sd = min_max_res_5d['min']
    max_5d_rtns_in_sd = min_max_res_5d['max']

    min_max_res_10d = tst.min_max_return_x_days_in_sd(series_tdate_to_now, 10, stdev_to_tdate).iloc[0]
    min_10d_rtns_in_sd = min_max_res_10d['min']
    max_10d_rtns_in_sd = min_max_res_10d['max']

    if math.isnan(returns10d_from_tdate):
        raise Exception('Trade DATE is less than 10 days ago.') # pragma: no cov

    if zscore_trade_date > 0:
        # Flip the return sign if zscore is above 0, because we sell. The basket goes down and we earn
        returns2d_from_tdate = -returns2d_from_tdate
        returns5d_from_tdate = -returns5d_from_tdate
        returns10d_from_tdate = -returns10d_from_tdate

        # So the max draw down is the negative of the max returns
        max_2d_draw_down_in_sd = -max_2d_rtns_in_sd
        max_5d_draw_down_in_sd = -max_5d_rtns_in_sd
        max_10d_draw_down_in_sd = -max_10d_rtns_in_sd
    else:
        # We buy so that max draw down is teh min returns
        max_2d_draw_down_in_sd = min_2d_rtns_in_sd
        max_5d_draw_down_in_sd = min_5d_rtns_in_sd
        max_10d_draw_down_in_sd = min_10d_rtns_in_sd

    # If the max draw down is a positive number, we floor it to 0 to show there is no loss
    max_2d_draw_down_in_sd = np.minimum(max_2d_draw_down_in_sd, 0.0)
    max_5d_draw_down_in_sd = np.minimum(max_5d_draw_down_in_sd, 0.0)
    max_10d_draw_down_in_sd = np.minimum(max_10d_draw_down_in_sd, 0.0)

    return {'2D Realized Rtns from Trade Date in SD': returns2d_from_tdate,
            '5D Realized Rtns from Trade Date in SD': returns5d_from_tdate,
            '10D Realized Rtns from Trade Date in SD': returns10d_from_tdate,
            '2D max draw down in SD': max_2d_draw_down_in_sd,
            '5D max draw down in SD': max_5d_draw_down_in_sd,
            '10D max draw down in SD': max_10d_draw_down_in_sd,
            'basket stdev on Trade Date': stdev_to_tdate}
