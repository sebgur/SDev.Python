import numpy as np
import pandas as pd
import pytest
import types
import datetime as dt
from zoneinfo import ZoneInfo
from sdevpy.timeseries.timeseriestools import last_daily_hist_normal_vol, combine_series
from sdevpy.timeseries.timeseriestools import compute_returns
from sdevpy.conventions.repository import convention_repository
from sdevpy.conventions.rateconventions import RFR_CURVES
from sdevpy.timeseries.swaptimeseries import _discount_curve_id, swap_series
from sdevpy.rates import swaps
from sdevpy.tests.test_rates.test_swaps import _sloped_curve
from sdevpy.timeseries.swapcarry import aged_instruments, carry_roll_series, months_tenor, tenor_months


def test_combine_series_weights():
    idx = pd.date_range('2024-01-01', periods=10, freq='B')
    df = pd.DataFrame({'A': np.ones(10), 'B': 2 * np.ones(10)}, index=idx)
    s = combine_series(df, weights=[1.0, 0.5])
    assert len(s) == 10
    assert np.allclose(s.values, 2.0)  # 1*1 + 0.5*2


def test_last_daily_hist_normal_vol():
    """ Stdev of the last 4 changes (1, -1, 1, -1), the jump before them is ignored """
    s = pd.Series([0.0, 100.0, 101.0, 100.0, 101.0, 100.0])
    assert last_daily_hist_normal_vol(s, period=4) == pytest.approx(np.sqrt(4.0 / 3.0), rel=1e-14)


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


@pytest.fixture
def curve_df():
    """ Linear curve in tenor: 1Y=1, 2Y=2, 3Y=3, plus one NaN row """
    idx = pd.date_range('2024-01-01', periods=4, freq='B')
    df = pd.DataFrame({'1Y': [1.0] * 4, '2Y': [2.0] * 4, '3Y': [3.0] * 4}, index=idx)
    df.iloc[3, 1] = np.nan
    return df


def test_combine_series_presets(curve_df):
    spread = combine_series(curve_df, ['1Y', '3Y'], 'spread', scale=100.0)
    assert np.allclose(spread, 200.0)
    fly = combine_series(curve_df, ['1Y', '2Y', '3Y'], 'butterfly')
    assert np.allclose(fly.iloc[:3], 0.0) and np.isnan(fly.iloc[3])  # NaN leg -> NaN
    assert np.allclose(combine_series(curve_df, func='average').iloc[:3], 2.0)
    assert np.allclose(combine_series(curve_df, func='max').iloc[:3], 3.0)
    assert fly.name == 'butterfly(1Y,2Y,3Y)'


def test_combine_series_callable(curve_df):
    s = combine_series(curve_df, ['1Y', '3Y'], lambda d, k: k * d['3Y'] / d['1Y'], k=2.0, name='ratio')
    assert np.allclose(s, 6.0) and s.name == 'ratio'


@pytest.mark.parametrize('kwargs', [dict(columns=['1Y', '2Y'], func='butterfly'),
                                    dict(columns=['1Y', '2Y'], weights=[1.0, 2.0, 3.0]),
                                    dict(func='max', weights=[1.0, 1.0, 1.0]),
                                    dict(func='unknown')])
def test_combine_series_errors(curve_df, kwargs):
    with pytest.raises(ValueError):
        combine_series(curve_df, **kwargs)


@pytest.fixture
def prices():
    idx = pd.date_range('2024-01-01', periods=11, freq='B')
    return pd.DataFrame({'A': np.linspace(100.0, 110.0, 11), 'B': 2.0 ** np.arange(11)}, index=idx)


def test_compute_returns_absolute(prices):
    pd.testing.assert_frame_equal(compute_returns(prices), prices.diff())
    pd.testing.assert_series_equal(compute_returns(prices['A'], horizon=3), prices['A'].diff(3))


def test_compute_returns_relative_and_log(prices):
    rel = compute_returns(prices['B'], method='relative')
    assert np.allclose(rel.iloc[1:], 1.0) and np.isnan(rel.iloc[0])  # B doubles every row
    log_1 = compute_returns(prices, method='log')
    log_4 = compute_returns(prices, method='log', horizon=4)
    assert np.allclose(log_4.iloc[4:], log_1.rolling(4).sum().iloc[4:])  # Log returns add up


def test_compute_returns_non_overlapping(prices):
    res = compute_returns(prices['A'], horizon=4, overlapping=False)
    assert list(res.index) == list(prices.index[::4])  # ceil(11 / 4) = 3 rows
    assert np.allclose(res.iloc[1:], 4.0)


def test_compute_returns_shift():
    rates = pd.Series([-0.5, -0.2, 0.1, 0.4])  # Negative rates, in %
    with pytest.raises(ValueError, match="x \\+ shift > 0"):
        compute_returns(rates, method='log')
    res = compute_returns(rates, method='log', shift=3.0)
    assert np.isclose(res.iloc[1], np.log(2.8 / 2.5))


@pytest.mark.parametrize('kwargs, match', [(dict(method='unknown'), "Unknown method"),
                                           (dict(horizon=0), "horizon must be >= 1")])
def test_compute_returns_errors(prices, kwargs, match):
    with pytest.raises(ValueError, match=match):
        compute_returns(prices, **kwargs)


@pytest.mark.parametrize('tenor, months', [('', 0), ('3M', 3), ('18M', 18), ('1Y6M', 18), ('10Y', 120)])
def test_tenor_months(tenor, months):
    assert tenor_months(tenor) == months


@pytest.mark.parametrize('months, tenor', [(0, ''), (3, '3M'), (24, '2Y'), (117, '9Y9M')])
def test_months_tenor(months, tenor):
    assert months_tenor(months) == tenor


@pytest.mark.parametrize('expiry, tenor, horizon, fwd, static', [
    ('', '10Y', '3M', ('3M', '9Y9M'), ('', '9Y9M')),  # Spot: carry to the forward, roll down the curve
    ('3Y', '2Y', '3M', ('3Y', '2Y'), ('2Y9M', '2Y')),  # Forward after the horizon: no carry
    ('1M', '1Y', '3M', ('3M', '10M'), ('', '10M'))])  # Starts within the horizon
def test_aged_instruments(expiry, tenor, horizon, fwd, static):
    assert aged_instruments(expiry, tenor, horizon) == (fwd, static)


@pytest.mark.parametrize('call, match', [(lambda: tenor_months('2W'), "positive Y/M tenor"),
                                         (lambda: months_tenor(-1), "months >= 0"),
                                         (lambda: aged_instruments('', '1Y', '1Y'), "end before the swap"),
                                         (lambda: aged_instruments('', '1Y', ''), "must be > 0")])
def test_carry_errors(call, match):
    with pytest.raises(ValueError, match=match):
        call()


def _carry(repo, expiries, tenors, horizon='6M', **kwargs):
    return carry_roll_series(repo, [SOFR_SWAP] * len(tenors), expiries, tenors, horizon, HIST_DATES[0],
                             HIST_DATES[-1], now=NOT_LIVE_NOW, **kwargs)


def test_carry_roll_values(calib_repo):
    """ Spot 5Y received over 6M, against par_rate_unstacked """
    res = _carry(calib_repo, [''], ['5Y'])
    assert set(res) == {'Rate', 'Carry', 'Roll', 'Carry+Roll'}
    now, left_fwd, left_static = (np.array(_reference(calib_repo, SOFR_SWAP, e, t, SOFR, SOFR, HIST_DATES))
                                  for e, t in [('', '5Y'), ('6M', '4Y6M'), ('', '4Y6M')])
    col = 'USD.SOFR.1D.SWAP^5Y'
    np.testing.assert_allclose(res['Rate'][col], now, atol=1e-12)  # Exact schedules by default
    np.testing.assert_allclose(res['Carry'][col], 100.0 * (left_fwd - now), atol=1e-10)
    np.testing.assert_allclose(res['Roll'][col], 100.0 * (now - left_static), atol=1e-10)
    np.testing.assert_allclose(res['Carry+Roll'][col], res['Carry'][col] + res['Roll'][col], atol=1e-12)
    assert (res['Carry'][col] > 0.0).all() and (res['Roll'][col] > 0.0).all()  # Upward curve: receiver earns both


def test_carry_forward_after_horizon(calib_repo):
    """ A forward starting after the horizon has no carry: all of it is roll """
    res = _carry(calib_repo, ['2Y'], ['5Y'])
    col = 'USD.SOFR.1D.SWAP^2Yx5Y'
    assert (res['Carry'][col] == 0.0).all() and (res['Roll'][col] > 0.0).all()
    np.testing.assert_array_equal(res['Roll'][col], res['Carry+Roll'][col])


def test_carry_float_cache_override(calib_repo):
    """ float_cache can be overridden: 'shifted' reuses the first date's schedules, so differs on later dates """
    exact, shifted = _carry(calib_repo, [''], ['5Y']), _carry(calib_repo, [''], ['5Y'], float_cache='shifted')
    diff = (exact['Carry'] - shifted['Carry']).abs().iloc[:, 0]
    assert diff.iloc[0] < 1e-10 and diff.max() > 1e-3
