import numpy as np
import pandas as pd
import pytest
import types
import datetime as dt
from zoneinfo import ZoneInfo
from sdevpy.timeseries.timeseriestools import (
    compute_diff, min_max_return_x_days, min_max_return_x_days_in_sd,
    x_day_historical_returns, x_day_historical_returns_in_sd,
    is_inverted_quote_bbg, weighted_series, last_daily_hist_normal_vol, daily_hist_normal_vol,
    create_position
)
from sdevpy.conventions.repository import convention_repository
from sdevpy.conventions.rateconventions import RFR_CURVES
from sdevpy.timeseries.swaptimeseries import _discount_curve_id, swap_series
from sdevpy.rates import swaps
from sdevpy.tests.test_rates.test_swaps import _sloped_curve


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


@pytest.mark.parametrize("conv_id, disc_curves, expected", [
    ('USD.SOFR.1D.SWAP', {}, 'USD.SOFR.1D'),
    ('USD.EFFR.1D.SWAP', {}, 'USD.SOFR.1D'),
    ('EUR.EURIBOR.6M.SWAP', {}, 'EUR.ESTR.1D'),
    ('EUR.EURIBOR.6M.SWAP', {'EUR.EURIBOR.6M.SWAP': 'EUR.EURIBOR.6M'}, 'EUR.EURIBOR.6M')])
def test_discount_curve_id(conv_id, disc_curves, expected):
    conv = convention_repository().swap(conv_id)
    assert _discount_curve_id(conv_id, conv, disc_curves) == expected


def test_discount_curve_id_without_rfr_is_single_curve():
    conv = types.SimpleNamespace(currency='NZD', float_index='NZD.BKBM.3M')
    assert _discount_curve_id('NZD.BKBM.3M.SWAP', conv, {}) == 'NZD.BKBM.3M'


def test_every_swap_currency_has_an_rfr_curve_index():
    repo = convention_repository()
    for conv_id in repo.ids('swaps'):
        assert repo.index(RFR_CURVES[repo.swap(conv_id).currency]).kind.value == 'overnight'


class _FakeCalibRepo:
    """ get_available_curves of CalibrationDataRepository on in-memory curves: {curve_id: {date: curve}} """
    def __init__(self, curves):
        self.curves = curves

    def get_available_curves(self, curve_ids, start_date=None, end_date=None):
        dates = sorted(set.intersection(*(set(self.curves.get(cid, {})) for cid in curve_ids)))
        return {d: {cid: self.curves[cid][d] for cid in curve_ids} for d in dates
                if (start_date is None or d >= start_date) and (end_date is None or d <= end_date)}


SOFR, ESTR, EURIBOR = 'USD.SOFR.1D', 'EUR.ESTR.1D', 'EUR.EURIBOR.6M'
SOFR_SWAP, ESTR_SWAP, EURIBOR_SWAP = 'USD.SOFR.1D.SWAP', 'EUR.ESTR.1D.SWAP', 'EUR.EURIBOR.6M.SWAP'
# Weekdays 4-Jan-2027 .. Fri 22-Jan-2027, then live on Mon 25-Jan-2027 11:00 New York
HIST_DATES = [d for d in pd.bdate_range('2027-01-04', '2027-01-22').to_pydatetime()]
MISSING_EURIBOR = HIST_DATES[3]
LIVE_DATE = dt.datetime(2027, 1, 25)
LIVE_NOW = dt.datetime(2027, 1, 25, 11, 0, tzinfo=ZoneInfo('America/New_York'))
NOT_LIVE_NOW = dt.datetime(2027, 1, 30, 11, 0, tzinfo=ZoneInfo('America/New_York'))  # Saturday


def _swap_args(conv_id):
    """ Schedule arguments of swap_series for a convention """
    repo = convention_repository()
    conv = repo.swap(conv_id)
    fx, fl = conv.fixed_leg, conv.float_leg
    return dict(cdr_ccy=conv.spot_calendar or fx.calendar, fix_freq=fx.frequency, fix_dc=fx.daycount,
                flt_freq=fl.frequency, flt_dc=fl.daycount, index_dc=repo.index(conv.float_index).daycount,
                bdc=fx.bdc, spot_lag=conv.spot_lag)


@pytest.fixture(scope='module')
def calib_repo():
    """ SOFR and ESTR on every history date, EURIBOR = ESTR + 30bp, missing on one date """
    def history(shift, skip=None):
        return {d: _sloped_curve(d, shift + 0.0002 * k) for k, d in enumerate(HIST_DATES) if d != skip}
    return _FakeCalibRepo({SOFR: history(0.0), ESTR: history(-0.01), EURIBOR: history(-0.007, MISSING_EURIBOR)})


def _run(repo, conv_ids, expiries, tenors, end_date=HIST_DATES[-1], now=NOT_LIVE_NOW, **kwargs):
    return swap_series(repo, conv_ids, expiries, tenors, HIST_DATES[0], end_date, now=now, **kwargs)


def _reference(repo, conv_id, expiry, tenor, disc_id, fwd_id, dates):
    """ Par rates in % from par_rate_unstacked, each date on its own schedule """
    return [100.0 * swaps.par_rate_unstacked(d, repo.curves[disc_id][d], repo.curves[fwd_id][d], expiry, tenor,
                                             **_swap_args(conv_id)) for d in dates]


def test_swap_series_single_curve(calib_repo):
    expiries, tenors = ['', '1Y', '2Y'], ['2Y', '1Y', '5Y']
    df = _run(calib_repo, [SOFR_SWAP] * 3, expiries, tenors)
    assert df.columns.tolist() == ['Date', 'USD.SOFR.1D.SWAP^2Y', 'USD.SOFR.1D.SWAP^1Yx1Y', 'USD.SOFR.1D.SWAP^2Yx5Y']
    assert df['Date'].tolist() == HIST_DATES
    for e, t, col in zip(expiries, tenors, df.columns[1:], strict=True):
        ref = _reference(calib_repo, SOFR_SWAP, e, t, SOFR, SOFR, HIST_DATES)
        np.testing.assert_allclose(df[col], ref, rtol=0, atol=1e-12)


@pytest.mark.parametrize("float_cache", ['exact', 'vectorized', 'vectorized_or_shifted'])
def test_swap_series_modes_exact(calib_repo, float_cache):
    ref = _run(calib_repo, [SOFR_SWAP, EURIBOR_SWAP], ['1Y', ''], ['2Y', '10Y'], float_cache='exact')
    df = _run(calib_repo, [SOFR_SWAP, EURIBOR_SWAP], ['1Y', ''], ['2Y', '10Y'], float_cache=float_cache)
    pd.testing.assert_frame_equal(df, ref, check_exact=False, rtol=0, atol=1e-12)


def test_swap_series_shifted_is_approximate(calib_repo):
    """ Exact on the first date (its own schedule), not on the later dates (rolls of the first date) """
    exact = _run(calib_repo, [SOFR_SWAP], ['1Y'], ['1Y'], float_cache='exact').iloc[:, 1]
    shifted = _run(calib_repo, [SOFR_SWAP], ['1Y'], ['1Y'], float_cache='shifted').iloc[:, 1]
    assert shifted.iloc[0] == pytest.approx(exact.iloc[0], abs=1e-12)
    assert (shifted - exact).abs().max() > 1e-6


def test_swap_series_dual_curve(calib_repo):
    """ EURIBOR swaps discounted on ESTR by default, on the dates where both curves exist """
    df = _run(calib_repo, [EURIBOR_SWAP], ['1Y'], ['5Y'])
    dates = [d for d in HIST_DATES if d != MISSING_EURIBOR]
    assert df['Date'].tolist() == dates
    np.testing.assert_allclose(df.iloc[:, 1], _reference(calib_repo, EURIBOR_SWAP, '1Y', '5Y', ESTR, EURIBOR, dates),
                               rtol=0, atol=1e-12)


def test_swap_series_disc_curves_override(calib_repo):
    df = _run(calib_repo, [EURIBOR_SWAP], ['1Y'], ['5Y'], disc_curves={EURIBOR_SWAP: EURIBOR})
    single = _reference(calib_repo, EURIBOR_SWAP, '1Y', '5Y', EURIBOR, EURIBOR, df['Date'].tolist())
    dual = _run(calib_repo, [EURIBOR_SWAP], ['1Y'], ['5Y']).iloc[:, 1]
    np.testing.assert_allclose(df.iloc[:, 1], single, rtol=0, atol=1e-12)
    assert (df.iloc[:, 1] - dual).abs().max() > 1e-6  # Discounting matters


def test_swap_series_keep_missing(calib_repo):
    """ Inner join drops the date missing for EURIBOR, outer join keeps it with NaN """
    args = ([SOFR_SWAP, EURIBOR_SWAP], ['', ''], ['2Y', '2Y'])
    inner = _run(calib_repo, *args)
    outer = _run(calib_repo, *args, keep_missing=True)
    assert len(inner) == len(HIST_DATES) - 1 and MISSING_EURIBOR not in inner['Date'].tolist()
    assert outer['Date'].tolist() == HIST_DATES
    row = outer.set_index('Date').loc[MISSING_EURIBOR]
    assert np.isnan(row.iloc[1]) and not np.isnan(row.iloc[0])
    pd.testing.assert_frame_equal(outer.dropna().reset_index(drop=True), inner)


def test_swap_series_start_and_end_dates(calib_repo):
    df = swap_series(calib_repo, [SOFR_SWAP], [''], ['2Y'], HIST_DATES[2], HIST_DATES[-3], now=NOT_LIVE_NOW)
    assert df['Date'].tolist() == HIST_DATES[2:-2]


def test_swap_series_vectorized_fallback(calib_repo):
    """ 18M tenor: 'vectorized' raises, 'vectorized_or_shifted' falls back to 'shifted' """
    args = ([SOFR_SWAP], [''], ['18M'])
    with pytest.raises(NotImplementedError):
        _run(calib_repo, *args, float_cache='vectorized')
    pd.testing.assert_frame_equal(_run(calib_repo, *args), _run(calib_repo, *args, float_cache='shifted'))


def test_swap_series_unknown_float_cache_raises(calib_repo):
    with pytest.raises(ValueError, match="Unknown float_cache"):
        _run(calib_repo, [SOFR_SWAP], [''], ['2Y'], float_cache='cached')


def test_swap_series_missing_curve_raises():
    with pytest.raises(ValueError, match="not found"):
        _run(_FakeCalibRepo({}), [SOFR_SWAP], [''], ['2Y'])


def _live_curves(repo, shift):
    return {cid: _sloped_curve(LIVE_DATE, shift) for cid in repo.curves}


def test_swap_series_live_row(calib_repo):
    live_curves = _live_curves(calib_repo, 0.0)
    live_curves[ESTR] = _sloped_curve(LIVE_DATE, -0.01)
    df = _run(calib_repo, [SOFR_SWAP, EURIBOR_SWAP], ['1Y', ''], ['2Y', '10Y'], end_date='live', now=LIVE_NOW,
              live_curves=live_curves)
    hist = _run(calib_repo, [SOFR_SWAP, EURIBOR_SWAP], ['1Y', ''], ['2Y', '10Y'])
    assert df['Date'].iloc[-1] == LIVE_DATE
    pd.testing.assert_frame_equal(df.iloc[:-1], hist)
    ref = [100.0 * swaps.par_rate_unstacked(LIVE_DATE, live_curves[SOFR], live_curves[SOFR], '1Y', '2Y',
                                            **_swap_args(SOFR_SWAP)),
           100.0 * swaps.par_rate_unstacked(LIVE_DATE, live_curves[ESTR], live_curves[EURIBOR], '', '10Y',
                                            **_swap_args(EURIBOR_SWAP))]
    np.testing.assert_allclose(df.iloc[-1, 1:].astype(float), ref, rtol=0, atol=1e-12)


@pytest.mark.parametrize("end_date", ['live', None, LIVE_DATE])
def test_swap_series_live_end_dates(calib_repo, end_date):
    """ 'live', None and the live trading day itself all end on the live row """
    df = _run(calib_repo, [SOFR_SWAP], [''], ['2Y'], end_date=end_date, now=LIVE_NOW,
              live_curves=_live_curves(calib_repo, 0.0))
    assert df['Date'].iloc[-1] == LIVE_DATE and len(df) == len(HIST_DATES) + 1


def test_swap_series_past_end_date_while_live(calib_repo):
    df = _run(calib_repo, [SOFR_SWAP], [''], ['2Y'], end_date=HIST_DATES[-1], now=LIVE_NOW)
    assert df['Date'].tolist() == HIST_DATES


def test_swap_series_live_missing_curves_raise(calib_repo):
    args = ([EURIBOR_SWAP], [''], ['2Y'])
    with pytest.raises(ValueError, match="pass live_curves"):
        _run(calib_repo, *args, end_date='live', now=LIVE_NOW)
    with pytest.raises(ValueError, match=r"misses \['EUR.EURIBOR.6M'\]"):
        _run(calib_repo, *args, end_date='live', now=LIVE_NOW, live_curves={ESTR: _sloped_curve(LIVE_DATE, 0.0)})
