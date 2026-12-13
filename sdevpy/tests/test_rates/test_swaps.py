import datetime as dt
import numpy as np
import pytest
from sdevpy.utilities.daycounts import DayCount
from sdevpy.utilities.calendars import BDC, Calendar
from sdevpy.utilities import schedules as sch
from sdevpy.utilities import timegrids
from sdevpy.rates import swaps
from sdevpy.calibration.rates.curvestack import CurveStack
from sdevpy.calibration.rates.yieldcurve import InterpolatedYieldCurve


VALDATE = dt.datetime(2026, 10, 23)
SOFR = sch.LegConvention('1Y', DayCount.ACT360, 'USD', pay_lag=2)
USD_OIS = sch.SwapConvention(SOFR, SOFR)


def flat_df(rate):
    return lambda t: np.exp(-rate * np.asarray(t))


def test_swap_times():
    swap = sch.make_spot_swap_scheduler(VALDATE, '2Y', USD_OIS)
    st = swaps.swap_times(swap, VALDATE)
    assert np.allclose(st.fixed_pay, timegrids.model_time(VALDATE, swap.fixed.payment), rtol=0, atol=1e-15)
    assert np.allclose(st.float_start, [4 / 365, 369 / 365], rtol=0, atol=1e-15)  # 27-Oct-26, 27-Oct-27
    assert np.allclose(st.fixed_alpha, swap.fixed.accrual_fraction, rtol=0, atol=1e-15)


def test_annuity():
    st = swaps.swap_times(sch.make_spot_swap_scheduler(VALDATE, '5Y', USD_OIS), VALDATE)
    df = flat_df(0.04)
    assert abs(swaps.annuity(st, df) - np.sum(st.fixed_alpha * np.exp(-0.04 * st.fixed_pay))) < 1e-14


def test_float_leg_telescopes_without_pay_lag():
    # Single curve, payment at period end: float leg = P(start) - P(end)
    sofr0 = sch.LegConvention('1Y', DayCount.ACT360, 'USD')
    st = swaps.swap_times(sch.make_spot_swap_scheduler(VALDATE, '10Y', sch.SwapConvention(sofr0, sofr0)), VALDATE)
    df = flat_df(0.04)
    ref = df(st.float_start[0]) - df(st.float_end[-1])
    assert abs(swaps.float_leg_pv(st, df) - ref) < 1e-14


def test_one_period_par_rate():
    # One annual period, same payment date on both legs: K = (P(s)/P(e) - 1) / alpha
    st = swaps.swap_times(sch.make_spot_swap_scheduler(VALDATE, '1Y', USD_OIS), VALDATE)
    df = flat_df(0.035)
    ref = (df(st.float_start[0]) / df(st.float_end[0]) - 1.0) / st.fixed_alpha[0]
    assert abs(swaps.par_rate(st, df) - ref) < 1e-14


def test_dual_curve():
    eur = sch.SwapConvention(sch.LegConvention('1Y', DayCount.D30_360, 'EUR'),
                             sch.LegConvention('6M', DayCount.ACT360, 'EUR', fixing_lag=2))
    st = swaps.swap_times(sch.make_spot_swap_scheduler(VALDATE, '10Y', eur), VALDATE)
    disc = flat_df(0.04)
    # Same projection and discount curves: identical to single curve
    assert abs(swaps.par_rate(st, disc, disc) - swaps.par_rate(st, disc)) < 1e-15
    # Projection curve 20bp higher (continuous): par rate about 20bp higher
    spread = swaps.par_rate(st, disc, flat_df(0.042)) - swaps.par_rate(st, disc)
    assert 0.0019 < spread < 0.0022


def test_par_rates_regression():
    from sdevpy.calibration.rates import yieldcurve as ycrv
    zdates = [dt.datetime(2027, 10, 23), dt.datetime(2031, 10, 23), dt.datetime(2036, 10, 23),
              dt.datetime(2056, 10, 23)]
    zrs = np.array([0.035, 0.037, 0.040, 0.042])
    curve = ycrv.InterpolatedYieldCurve(valdate=VALDATE, interp_var='zerorate', interp_type='linear')
    curve.set_data(zdates, np.exp(-zrs * timegrids.model_time(VALDATE, zdates)))

    test = [swaps.par_rate(swaps.swap_times(sch.make_spot_swap_scheduler(VALDATE, t, USD_OIS), VALDATE),
                                            curve.discount_float) for t in ('1Y', '2Y', '5Y', '10Y', '30Y')]
    ref = [0.035137421956, 0.035643766953, 0.037112473365, 0.039864628649, 0.041521246891]
    assert np.allclose(test, ref, rtol=0, atol=1e-11)


WE_CAL = Calendar('WE')  # weekends only


def test_swap_unadjusted_dates():
    # Fri 23-Oct-26 + 2bd = Tue 27-Oct-26
    start, end = swaps.swap_unadjusted_dates(VALDATE, '1Y', '5Y', WE_CAL, spot_lag=2)
    assert (start, end) == (dt.datetime(2027, 10, 27), dt.datetime(2032, 10, 27))
    # No spot lag, dates left on the weekend (Sun 24-Oct-27), date input returned as datetime
    start, end = swaps.swap_unadjusted_dates(dt.date(2026, 10, 24), '1Y', '2Y', WE_CAL)
    assert (start, end) == (dt.datetime(2027, 10, 24), dt.datetime(2029, 10, 24))
    assert type(start) is dt.datetime and type(end) is dt.datetime


def _sched(**kwargs):
    args = dict(fix_freq='1Y', fix_dc='30/360', flt_freq='6M', flt_dc='ACT/360', calendar=WE_CAL)
    args.update(kwargs)
    return swaps.float_schedule(VALDATE, '1Y', '5Y', 'unused', **args)


def test_float_schedule_structure():
    s = _sched(spot_lag=2)
    assert len(s.fix_pay_t) == 5 and len(s.flt_start_t) == 10
    # Float periods are contiguous, legs end together, first start is the (business day) spot start
    assert np.array_equal(s.flt_start_t[1:], s.flt_end_t[:-1])
    assert s.fix_pay_t[-1] == s.flt_end_t[-1]
    assert s.flt_start_t[0] == pytest.approx(timegrids.model_time(VALDATE, dt.datetime(2027, 10, 27)), abs=1e-15)
    # unique_t is sorted, unique, and indices map back onto each leg
    assert np.all(np.diff(s.unique_t) > 0)
    assert np.array_equal(s.unique_t[s.i_fix_pay], s.fix_pay_t)
    assert np.array_equal(s.unique_t[s.i_flt_start], s.flt_start_t)
    assert np.array_equal(s.unique_t[s.i_flt_end], s.flt_end_t)
    assert len(s.unique_t) == 11  # fixed payments all coincide with float ends


def test_float_schedule_accruals():
    s = _sched()
    # 30/360 annual on adjusted roll dates: Sat 23-Oct-27 and Sat 23-Oct-32 roll to Mon 25-Oct (MF)
    assert np.allclose(s.fix_acc, np.array([358, 360, 360, 360, 362]) / 360, rtol=0, atol=1e-15)
    # ACT/360 vs model time ACT/365
    assert np.allclose(s.flt_acc, (s.flt_end_t - s.flt_start_t) * 365 / 360, rtol=0, atol=1e-12)
    # Index daycount defaults to the float daycount, and can be overridden
    assert np.array_equal(s.index_acc, s.flt_acc)
    s365 = _sched(index_dc='ACT/365F')
    assert np.allclose(s365.index_acc, s365.flt_end_t - s365.flt_start_t, rtol=0, atol=1e-12)
    assert np.array_equal(s365.flt_acc, s.flt_acc)


def test_float_schedule_business_day_convention():
    """ Start on Sun 24-Oct-27: MF rolls to Mon 25-Oct, unadjusted keeps Sunday """
    t0 = dt.datetime(2026, 10, 24)
    args = ('unused', '1Y', '30/360', '6M', 'ACT/360')
    s_mf = swaps.float_schedule(t0, '1Y', '2Y', *args, calendar=WE_CAL)
    s_u = swaps.float_schedule(t0, '1Y', '2Y', *args, bdc=BDC.U, calendar=WE_CAL)
    assert s_mf.flt_start_t[0] == timegrids.model_time(t0, dt.datetime(2027, 10, 25))
    assert s_u.flt_start_t[0] == timegrids.model_time(t0, dt.datetime(2027, 10, 24))


def test_float_schedule_spot_starting_empty_expiry():
    s = swaps.float_schedule(VALDATE, '', '5Y', 'unused', '1Y', '30/360', '6M', 'ACT/360', calendar=WE_CAL)
    s0 = swaps.float_schedule(VALDATE, '0D', '5Y', 'unused', '1Y', '30/360', '6M', 'ACT/360', calendar=WE_CAL)
    assert np.array_equal(s.unique_t, s0.unique_t)


SOFR_ARGS = dict(cdr_ccy='USGOV', fix_freq='1Y', fix_dc='ACT/360', flt_freq='1Y', flt_dc='ACT/360', spot_lag=2)
EURIBOR_ARGS = dict(cdr_ccy='EUR', fix_freq='1Y', fix_dc='30/360', flt_freq='6M', flt_dc='ACT/360', spot_lag=2)
# Two years of calendar days: weekends, holidays, month ends and 29-Feb-2028 valdates
SCHED_DATES = [dt.datetime(2027, 1, 1) + dt.timedelta(days=i) for i in range(730)]


@pytest.mark.parametrize("args, expiry, tenor", [(SOFR_ARGS, '', '5Y'), (SOFR_ARGS, '1Y', '1Y'),
                                                 (EURIBOR_ARGS, '2Y', '10Y'), (EURIBOR_ARGS, '', '3Y')])
def test_float_schedules_match_float_schedule(args, expiry, tenor):
    s = swaps.float_schedules(SCHED_DATES, expiry, tenor, **args)
    for k, d in enumerate(SCHED_DATES):
        r = swaps.float_schedule(d, expiry, tenor, **args)
        np.testing.assert_array_equal(s.t[k, s.i_fix_pay], r.fix_pay_t)
        np.testing.assert_array_equal(s.t[k, s.i_flt_start], r.flt_start_t)
        np.testing.assert_array_equal(s.t[k, s.i_flt_end], r.flt_end_t)
        for got, ref in ((s.fix_acc, r.fix_acc), (s.flt_acc, r.flt_acc), (s.index_acc, r.index_acc)):
            np.testing.assert_allclose(got[k], ref, rtol=0, atol=1e-15)


@pytest.mark.parametrize("tenor, fix_freq, flt_freq", [('18M', '1Y', '1Y'), ('5Y', '3M', '6M'), ('5Y', '1Y', '1W')])
def test_float_schedules_irregular_raise(tenor, fix_freq, flt_freq):
    args = {**SOFR_ARGS, 'fix_freq': fix_freq, 'flt_freq': flt_freq}
    with pytest.raises(NotImplementedError):
        swaps.float_schedules(SCHED_DATES[:2], '', tenor, **args)


def _sloped_curve(valdate, shift):
    curve = InterpolatedYieldCurve(valdate=valdate, interp_var='zerorate', interp_type='cubicspline')
    dates = [valdate + dt.timedelta(days=round(365 * y)) for y in (0.25, 1, 2, 5, 10, 30)]
    t = timegrids.model_time(valdate, dates)
    curve.set_data(dates, np.exp(-(0.03 + 0.01 * (1 - np.exp(-t / 5)) + shift) * t))
    return curve


def test_par_rates_vectorized_match_unstacked():
    """ Each date on its own exact schedule, single and dual curve """
    valdates = SCHED_DATES[::37]
    fwd = [_sloped_curve(d, 0.0001 * k) for k, d in enumerate(valdates)]
    disc = [_sloped_curve(d, -0.002) for d in valdates]
    for disc_curves in (fwd, disc):
        rates = swaps.par_rates_vectorized(CurveStack(disc_curves), CurveStack(fwd),
                                           swaps.float_schedules(valdates, '2Y', '5Y', **EURIBOR_ARGS))
        ref = [swaps.par_rate_unstacked(d, cd, cf, '2Y', '5Y', **EURIBOR_ARGS)
               for d, cd, cf in zip(valdates, disc_curves, fwd, strict=True)]
        np.testing.assert_allclose(rates, ref, rtol=0, atol=1e-14)


def test_float_schedules_30e_360_fixed_leg():
    args = {**EURIBOR_ARGS, 'fix_dc': '30E/360'}
    s = swaps.float_schedules(SCHED_DATES, '', '5Y', **args)
    for k, d in enumerate(SCHED_DATES):
        np.testing.assert_allclose(s.fix_acc[k], swaps.float_schedule(d, '', '5Y', **args).fix_acc, rtol=0, atol=1e-15)


@pytest.mark.parametrize("fix_dc", ['ACT/ACT ISDA', '30/360 EOM'])
def test_float_schedules_unsupported_daycount_raise(fix_dc):
    with pytest.raises(NotImplementedError, match="Vectorized yearfraction"):
        swaps.float_schedules(SCHED_DATES[:2], '', '5Y', **{**EURIBOR_ARGS, 'fix_dc': fix_dc})


def test_par_rates_stacked_match_unstacked():
    """ Curves on the schedule's valdate: stacked = unstacked curve by curve, single and dual curve """
    valdate = dt.datetime(2027, 3, 31)
    fwd = [_sloped_curve(valdate, 0.0005 * k) for k in range(6)]
    disc = [_sloped_curve(valdate, -0.002 + 0.0003 * k) for k in range(6)]
    sched = swaps.float_schedule(valdate, '2Y', '5Y', **EURIBOR_ARGS)
    fwd_stack = CurveStack(fwd)
    for disc_curves, disc_stack in ((fwd, fwd_stack), (disc, CurveStack(disc))):
        rates = swaps.par_rates_stacked(disc_stack, fwd_stack, sched)
        ref = [swaps.par_rate_unstacked(valdate, cd, cf, '2Y', '5Y', **EURIBOR_ARGS)
               for cd, cf in zip(disc_curves, fwd, strict=True)]
        assert rates.shape == (6,)
        np.testing.assert_allclose(rates, ref, rtol=0, atol=1e-14)
