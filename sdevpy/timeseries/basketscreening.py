""" Screening of cointegrated baskets among all combinations of a set of assets """
from collections.abc import Iterable
from itertools import combinations
import numpy as np
import pandas as pd
from sdevpy.timeseries import cointegration as coint, meanreversion as mr, timeseriestools as tst


def screen_baskets(prices: pd.DataFrame, sizes: Iterable[int], det_order: int=0, k_ar_diff: int=1) -> pd.DataFrame:
    """ Johansen test on every combination of `sizes` columns of prices. One row per basket, indexed by the
        tuple of its assets: Weights, Trace (statistic of r = 0), Trace Ratio (to its 5% critical value: > 1
        rejects 'no cointegration'), Eigen Ratio (same), and Half Life of the basket value over the period.
        Sorted by Trace Ratio, which is comparable across sizes. With many baskets, some pass by chance:
        compare the number that pass with the same screening on random_walks """
    rows = {}
    for size in sizes:
        for assets in combinations(prices.columns, size):
            basket_prices = prices[list(assets)]
            test = coint.johansen_test(basket_prices, det_order, k_ar_diff)
            res, weights = test['_raw'], test['weights']
            fit = mr.compute_mean_reversion_params(tst.combine_series(basket_prices, weights=weights, name='Basket'))
            rows[assets] = {'Weights': weights, 'Trace': res.lr1[0], 'Trace Ratio': res.lr1[0] / res.cvt[0, 1],
                            'Eigen Ratio': res.lr2[0] / res.cvm[0, 1], 'Half Life': fit['Half Life']}

    table = pd.DataFrame(list(rows.values()), index=pd.Index(list(rows), tupleize_cols=False, name='Basket'))
    return table.sort_values('Trace Ratio', ascending=False)


def random_walks(prices: pd.DataFrame, rng: np.random.Generator) -> pd.DataFrame:
    """ Prices without cointegration: daily log-returns drawn with replacement, by whole dates, so that vols
        and correlations are kept but any mean reversion is lost """
    returns = np.log(prices).diff().iloc[1:].to_numpy()
    draws = returns[rng.integers(0, len(returns), len(returns))]
    paths = np.vstack([np.zeros(prices.shape[1]), np.cumsum(draws, axis=0)])
    return pd.DataFrame(prices.iloc[0].to_numpy() * np.exp(paths), index=prices.index, columns=prices.columns)
