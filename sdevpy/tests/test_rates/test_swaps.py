import datetime as dt
import numpy as np
import pytest
from sdevpy.utilities.daycounts import DayCount
from sdevpy.utilities.calendars import BDC, Calendar
from sdevpy.utilities import schedules as sch
from sdevpy.utilities import timegrids
from sdevpy.rates import swaps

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
    # 30/360 annual on unadjusted roll dates: exactly 1, even where adjusted dates move
    assert np.allclose(s.fix_acc, 1.0, rtol=0, atol=1e-15)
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
