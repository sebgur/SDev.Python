import numpy as np
import pandas as pd
import pytest
from sdevpy.backtesting import sizing

WEIGHTS = {2: [1.0, -2.0], 3: [1.0, -0.5, 0.3]}


def _series(values, start='2024-01-01'):
    return pd.Series(values, index=pd.bdate_range(start, periods=len(values)), dtype=float)


def _prices(n_assets, n_dates=6):
    rng = np.random.default_rng(3)
    paths = 50.0 * np.exp(np.cumsum(rng.normal(0.0, 0.02, (n_dates, n_assets)), axis=0))
    return pd.DataFrame(paths, index=pd.bdate_range('2024-01-01', periods=n_dates), columns=list('ABC')[:n_assets])


######### basket_units ############################################################################
def test_basket_units_by_hand():
    """ At entry one basket is worth 11 + 2 x 5 = 21 gross: 2 baskets for a notional of 42 """
    prices = pd.DataFrame({'A': _series([10.0, 11.0, 12.0, 12.0]), 'B': _series([5.0, 5.0, 4.0, 6.0])})
    units = sizing.basket_units(_series([0.0, 1.0, 1.0, 0.0]), prices, [1.0, -2.0], 42.0)
    np.testing.assert_allclose(units['A'], [0.0, 2.0, 2.0, 0.0], rtol=1e-15)
    np.testing.assert_allclose(units['B'], [0.0, -4.0, -4.0, 0.0], rtol=1e-15)


@pytest.mark.parametrize('n_assets', [2, 3])
def test_basket_units_constant_between_entries(n_assets):
    """ Sized to the notional on entry and on a flip, no rebalancing in between """
    prices, weights = _prices(n_assets), np.array(WEIGHTS[n_assets])
    units = sizing.basket_units(_series([1.0, 1.0, 1.0, -1.0, -1.0, 0.0]), prices, weights, 1000.0)
    gross = (units.abs() * prices).sum(axis=1)
    np.testing.assert_allclose(gross.iloc[[0, 3]], 1000.0, rtol=1e-14)
    for start, end in ((0, 2), (3, 4)):
        np.testing.assert_array_equal(units.iloc[start:end + 1], units.iloc[[start] * (end - start + 1)])

    assert (units.iloc[5] == 0.0).all()
    # Proportional to the weights, with the sign of the signal
    n_baskets = units / weights
    np.testing.assert_allclose(n_baskets, np.tile(n_baskets[['A']], n_assets), rtol=1e-14)
    assert (n_baskets.iloc[:3] > 0.0).all(axis=None) and (n_baskets.iloc[3:5] < 0.0).all(axis=None)


def test_basket_units_undefined_signal():
    """ Undefined during the signal's warm-up, sized on its first defined date """
    prices = _prices(2, 4)
    units = sizing.basket_units(_series([np.nan, np.nan, 1.0, 1.0]), prices, WEIGHTS[2], 1000.0)
    assert units.iloc[:2].isna().all(axis=None)
    assert (units.iloc[2].abs() * prices.iloc[2]).sum() == pytest.approx(1000.0, rel=1e-14)


def test_basket_units_wrong_number_of_weights_raises():
    with pytest.raises(ValueError):
        sizing.basket_units(_series([1.0] * 6), _prices(3), WEIGHTS[2], 1000.0)
