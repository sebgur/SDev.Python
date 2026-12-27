import numpy as np
import pandas as pd
import pytest
from sdevpy.timeseries import basketscreening as bs
from sdevpy.timeseries.cointegration import johansen_test


@pytest.fixture(scope='module')
def prices():
    """ A, B and C are independent random walks, D is tied to A: D = 0.5 A + noise """
    rng = np.random.default_rng(5)
    walks = 100.0 * np.exp(np.cumsum(rng.normal(0.0, 0.005, (1000, 3)), axis=0))
    df = pd.DataFrame(walks, index=pd.bdate_range('2015-01-01', periods=1000), columns=list('ABC'))
    df['D'] = 0.5 * df['A'] + rng.normal(0.0, 0.2, 1000)
    return df


def test_screen_baskets_combinations(prices):
    """ All combinations of the sizes asked for, best trace ratio first """
    table = bs.screen_baskets(prices, (2, 3))
    assert len(table) == 6 + 4 and table.index.is_unique
    assert {len(basket) for basket in table.index} == {2, 3}
    assert table['Trace Ratio'].is_monotonic_decreasing


def test_screen_baskets_finds_the_cointegrated_pair(prices):
    table = bs.screen_baskets(prices, [2])
    assert table.index[0] == ('A', 'D')
    best = table.iloc[0]
    assert best['Trace Ratio'] > 1.0 and best['Eigen Ratio'] > 1.0
    np.testing.assert_allclose(best['Weights'], [1.0, -2.0], rtol=0.05)
    assert best['Half Life'] < 5.0


def test_screen_baskets_same_as_johansen_test(prices):
    table = bs.screen_baskets(prices, [3])
    for basket, row in table.iterrows():
        test = johansen_test(prices[list(basket)])
        np.testing.assert_array_equal(row['Weights'], test['weights'])
        assert (row['Trace Ratio'] > 1.0) == test['trace (5%)']
        assert (row['Eigen Ratio'] > 1.0) == test['eigen (5%)']


def test_random_walks(prices):
    """ Same start, dates and assets. Each date's returns are those of one historical date, taken together """
    walks = bs.random_walks(prices, np.random.default_rng(1))
    pd.testing.assert_index_equal(walks.index, prices.index)
    pd.testing.assert_index_equal(walks.columns, prices.columns)
    np.testing.assert_allclose(walks.iloc[0], prices.iloc[0], rtol=1e-15)
    history = {tuple(r) for r in np.log(prices).diff().iloc[1:].round(9).to_numpy()}
    assert {tuple(r) for r in np.log(walks).diff().iloc[1:].round(9).to_numpy()} <= history


def test_random_walks_lose_cointegration(prices):
    walks = bs.random_walks(prices, np.random.default_rng(1))
    assert bs.screen_baskets(walks[['A', 'D']], [2])['Trace Ratio'].iloc[0] < 1.0
