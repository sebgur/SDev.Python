import numpy as np
import pandas as pd
import pytest
from sdevpy.timeseries.timeseriestools import (
    compute_diff, min_max_return_x_days, min_max_return_x_days_in_sd,
    x_day_historical_returns, x_day_historical_returns_in_sd,
    is_inverted_quote_bbg, weighted_series, last_daily_hist_normal_vol, daily_hist_normal_vol,
    create_position
)


def _series(n=20, start=100.0, step=1.0):
    idx = pd.date_range('2024-01-01', periods=n, freq='B')
    return pd.Series(start + step * np.arange(n), index=idx, name='test')


def test_compute_diff_no_shift_shape():
    s = _series()
    df = compute_diff(s, num_of_days=3, to_shift=0)  # ToShiftOrNot.NOT_SHIFT = 0
    assert df.shape[1] == 3


def test_compute_diff_with_shift_shape():
    from sdevpy.timeseries.timeseriestools import ToShiftOrNot
    s = _series()
    df = compute_diff(s, num_of_days=2, to_shift=ToShiftOrNot.TO_SHIFT)
    assert df.shape[1] == 2


def test_compute_diff_linear_series():
    # Linear series: diff(1) should be constant = step
    from sdevpy.timeseries.timeseriestools import ToShiftOrNot
    s = _series(step=2.0)
    df = compute_diff(s, num_of_days=1, to_shift=ToShiftOrNot.NOT_SHIFT)
    vals = df.iloc[:, 0].dropna()
    assert np.allclose(vals, 2.0)


def test_min_max_return_x_days_columns():
    s = _series()
    df = min_max_return_x_days(s, time_in_days=2)
    assert 'max' in df.columns and 'min' in df.columns
    assert (df['max'] >= df['min']).all()


def test_min_max_return_x_days_in_sd():
    s = _series()
    res = min_max_return_x_days_in_sd(s, time_in_days=2, basket_stdev=2.0)
    ref = min_max_return_x_days(s, time_in_days=2) / 2.0
    assert np.allclose(res['max'].values, ref['max'].values)


def test_x_day_historical_returns_shape():
    s = _series(n=30)
    res = x_day_historical_returns(s, time_in_days=5)
    assert len(res) == len(s)

    s = _series(n=30)
    raw = x_day_historical_returns(s, time_in_days=3)
    scaled = x_day_historical_returns_in_sd(s, time=3, basket_stdev=5.0)
    assert np.allclose(raw.dropna().values, (scaled.dropna() * 5.0).values)


def test_is_inverted_quote():
    assert not is_inverted_quote_bbg('EURUSD Curncy')
    assert is_inverted_quote_bbg('JPYUSD Curncy')


def test_weighted_series_shape():
    idx = pd.date_range('2024-01-01', periods=10, freq='B')
    df = pd.DataFrame({'A': np.ones(10), 'B': 2 * np.ones(10)}, index=idx)
    s = weighted_series(df, [1.0, 0.5])
    assert len(s) == 10
    assert np.allclose(s.values, 2.0)  # 1*1 + 0.5*2


def test_last_daily_hist_normal_vol_positive():
    s = _series(n=30, step=0.5)
    vol = last_daily_hist_normal_vol(s, period=15)
    assert vol >= 0.0
    vol = daily_hist_normal_vol(s, period=5)
    assert len(vol) == len(s)


def _fx_prices():
    """ XXXUSD-style Bloomberg tickers: EUR and GBP are quoted XXX/USD, JPY and SGD are inverted (USD/XXX) """
    idx = pd.date_range('2024-01-01', periods=3, freq='B')
    return pd.DataFrame({'EURUSD': [1.08, 1.09, 1.10], 'JPYUSD': [0.0066, 0.0068, 0.0067],
                         'GBPUSD': [1.25, 1.26, 1.27], 'SGDUSD': [0.74, 0.75, 0.745]}, index=idx)


def test_is_inverted_quote_bbg_needs_usd():
    with pytest.raises(ValueError, match="Unrecognized FX ticker"):
        is_inverted_quote_bbg('EURGBP Curncy')


@pytest.mark.xfail(strict=True, reason="is_inverted_quote_bbg takes key.split('USD')[0], which is '' for a USD-first "
                                       "ticker (USDJPY): '' is reported as inverted instead of raising")
def test_is_inverted_quote_bbg_usd_first_ticker_raises():
    with pytest.raises(ValueError, match="Unrecognized FX ticker"):
        is_inverted_quote_bbg('USDJPY Curncy')


def test_create_position():
    """ Inverted pairs: price flipped to USD/XXX, notional in USD = -last * weight. USD amount = -sum(w * last) """
    df, weights = _fx_prices(), [1.0, 2.0, -0.5, 3.0]
    res, usd = create_position(df, weights)
    assert res.index.tolist() == ['EURUSD', 'JPYUSD', 'GBPUSD', 'SGDUSD']
    assert res.columns.tolist() == ['weights', 'PX_LAST', 'market convention notional']
    np.testing.assert_allclose(res['weights'], weights, rtol=0, atol=0)
    np.testing.assert_allclose(res['PX_LAST'], [1.10, 1 / 0.0067, 1.27, 1 / 0.745], rtol=1e-15)
    np.testing.assert_allclose(res['market convention notional'], [1.0, -2.0 * 0.0067, -0.5, -3.0 * 0.745],
                               rtol=1e-15)
    assert usd == pytest.approx(-np.dot(weights, df.iloc[-1].values), abs=1e-14)


def test_create_position_does_not_modify_inputs():
    df, weights = _fx_prices(), [1.0, 2.0, -0.5, 3.0]
    before = df.copy()
    create_position(df, weights)
    pd.testing.assert_frame_equal(df, before)
    assert weights == [1.0, 2.0, -0.5, 3.0]


@pytest.mark.xfail(strict=True, reason="create_position builds weights_market_convention = np.array(weights): integer "
                                       "weights give an int array, so -last * weight is truncated "
                                       "(JPYUSD -0.0134 -> 0) and the USD amount is wrong")
def test_create_position_integer_weights():
    df = _fx_prices()
    res_int, usd_int = create_position(df, [1, 2, -1, 3])
    res_flt, usd_flt = create_position(df, [1.0, 2.0, -1.0, 3.0])
    np.testing.assert_allclose(res_int['market convention notional'], res_flt['market convention notional'],
                               rtol=1e-15)
    assert usd_int == pytest.approx(usd_flt, abs=1e-14)
