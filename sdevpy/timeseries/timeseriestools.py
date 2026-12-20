import numpy as np
import pandas as pd
from enum import Enum


class ToShiftOrNot(Enum):
    TO_SHIFT = 1
    NOT_SHIFT = 0


def compute_diff(time_series: pd.Series, num_of_days: int, to_shift: ToShiftOrNot) -> pd.DataFrame:
    """ Compute difference of time series """
    name_tag = time_series.name + ' diff'

    # Initialize the dataframe
    df = pd.DataFrame()

    # Compute the difference for x days to 1 day
    for i in range(1, num_of_days+1):
        diff = time_series.diff(i)

        if to_shift == ToShiftOrNot.TO_SHIFT:
            # Shift so that it is corresponding to the trade date
            diff = diff.shift(-i)

        # Give a unique name for each difference
        diff.name = name_tag + str(i)

        # Concat to the same dataframe
        df = pd.concat([df, diff], axis = 1)

    return df


def min_max_return_x_days(basket: pd.Series, time_in_days: int):
    """ Compute the min and max loss over x days of a basket over a period of trade dates """
    # Initialize the dataframe
    df = compute_diff(basket, time_in_days, ToShiftOrNot.TO_SHIFT)

    # Compute the min and max across the columns
    diff_max = df.max(axis=1)
    diff_max.name = 'max'

    diff_min = df.min(axis=1)
    diff_min.name = 'min'

    # Concate to the dataframe
    df = pd.concat([diff_max, diff_min, df], axis=1)
    df = df.dropna()

    return df


def min_max_return_x_days_in_sd(basket: pd.Series, time_in_days: int, basket_stdev: float):
    " Calculate min/max of returns "
    res = min_max_return_x_days(basket, time_in_days)
    return res / basket_stdev


def x_day_historical_returns_in_sd(basket: pd.Series, time: int, basket_stdev: float):
    """ Note that the mean cancels out if we take diff. So we don't need the mean """
    res = x_day_historical_returns(basket, time)
    return res / basket_stdev


def x_day_historical_returns(basket: pd.Series, time_in_days: int=5):
    """ Compute realized x day basket return """
    basket_x_day_return = basket.diff(time_in_days)

    # Shift the index backward to align with the predcition date
    basket_x_day_return = basket_x_day_return.shift(-time_in_days)
    basket_x_day_return = basket_x_day_return.rename('x days basket return')

    return basket_x_day_return


def weighted_series(df_data: pd.DataFrame, weights: list[float]) -> pd.Series:
    """ Given time series of fx spots and the weights, compute the dot product time series """
    series = pd.Series(np.dot(df_data, weights), name='Series')
    series.index = df_data.index
    return series


def last_daily_hist_normal_vol(series, period=15):
    subset_series = series.iloc[-(period + 1):]
    returns = subset_series.diff()
    return returns.std()


def daily_hist_normal_vol(series, period=15):
    """ Assume the input data has daily frequency """
    # Compute daily changes
    returns = series.diff()

    # Compute the stdev of the daily change
    diff_rolling = returns.rolling(period).std()
    return diff_rolling.rename('daily stdev with ' + str(period) + ' periods')
