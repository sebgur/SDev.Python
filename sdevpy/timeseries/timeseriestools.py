import numpy as np
import pandas as pd


def weighted_series(df_data: pd.DataFrame, weights: list[float]) -> pd.Series:
    """ Value of a basket: weighted sum of the columns of df_data """
    series = pd.Series(np.dot(df_data, weights), name='Series')
    series.index = df_data.index
    return series


def last_daily_hist_normal_vol(series, period=15):
    """ Stdev of the last `period` daily changes """
    subset_series = series.iloc[-(period + 1):]
    returns = subset_series.diff()
    return returns.std()
