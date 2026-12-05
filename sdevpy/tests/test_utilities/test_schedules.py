import datetime as dt
import numpy as np
import pytest
import dataclasses
from sdevpy.utilities.calendars import BDC
from sdevpy.utilities.daycounts import DayCount, icma_yearfraction, yearfraction
from sdevpy.utilities import schedules as sch
from sdevpy.conventions.bondconventions import UST, GILT, JGB, CAN, US_CORP


SOFR = sch.LegConvention('1Y', DayCount.ACT360, 'USD', pay_lag=2)
USD_OIS = sch.SwapConvention(SOFR, SOFR)


def dates64(*dates):
    return np.array(dates, dtype='datetime64[D]')


################ ICMA ##############################################################################

def test_icma_isda_examples():
    d = dt.date
    assert abs(icma_yearfraction(d(1999, 2, 1), d(1999, 7, 1), [d(1998, 7, 1), d(1999, 7, 1)], 1) - 150 / 365) < 1e-12
    assert abs(icma_yearfraction(d(2002, 8, 15), d(2003, 7, 15), [d(2002, 7, 15), d(2003, 7, 15)], 1) - 334 / 365) < 1e-12


def test_icma_bond_stubs():
    d = dt.date
    short = sch.make_bond_scheduler(d(2026, 1, 10), d(2031, 2, 15), GILT).schedule.accrual_fraction
    long = sch.make_bond_scheduler(d(2026, 1, 10), d(2031, 2, 15), GILT, stub='long_front').schedule.accrual_fraction
    back = sch.make_bond_scheduler(d(2026, 2, 15), d(2030, 10, 1), GILT, stub='short_back').schedule.accrual_fraction
    assert np.allclose(short, [36 / 368] + [0.5] * 10, rtol=0, atol=1e-12)
    assert np.allclose(long, [36 / 368 + 0.5] + [0.5] * 9, rtol=0, atol=1e-12)
    assert np.allclose(back, [0.5] * 9 + [47 / 368], rtol=0, atol=1e-12)


def test_icma_needs_schedule():
    with pytest.raises(ValueError):
        yearfraction(dt.date(2026, 1, 1), dt.date(2026, 7, 1), DayCount.ACTACT_ICMA)


def test_icma_explicit_first_coupon():
    d = dt.date
    alpha = sch.make_bond_scheduler(d(2026, 1, 10), d(2031, 2, 15), GILT, first_coupon=d(2026, 8, 15)).schedule.accrual_fraction
    assert np.allclose(alpha, [36 / 368 + 0.5] + [0.5] * 9, rtol=0, atol=1e-12)


def test_quasi_coupon_dates():
    d = dt.date
    # Short stub inside the regular half-year 15-Aug-25 -> 15-Feb-26
    assert sch.quasi_coupon_dates(d(2031, 2, 15), d(2026, 1, 10), d(2026, 2, 15), '6M') == [d(2025, 8, 15), d(2026, 2, 15)]
    # Long stub spanning two regular half-years
    assert sch.quasi_coupon_dates(d(2031, 2, 15), d(2026, 1, 10), d(2026, 8, 15), '6M') == \
        [d(2025, 8, 15), d(2026, 2, 15), d(2026, 8, 15)]
    # Anchor before the period (back stub), and end-of-month rule
    assert sch.quasi_coupon_dates(d(2026, 2, 15), d(2030, 8, 15), d(2030, 10, 1), '6M') == [d(2030, 8, 15), d(2031, 2, 15)]
    assert sch.quasi_coupon_dates(d(2035, 11, 30), d(2026, 5, 31), d(2026, 11, 30), '6M', eom=True) == \
        [d(2026, 5, 31), d(2026, 11, 30)]


def test_regular_anchor():
    d = dt.date
    start, end, first, ntl = d(2026, 1, 10), d(2031, 2, 15), d(2026, 8, 15), d(2030, 8, 15)
    assert sch.regular_anchor(start, end) == end
    assert sch.regular_anchor(start, end, stub='long_front') == end
    assert sch.regular_anchor(start, end, next_to_last_date=ntl) == ntl
    assert sch.regular_anchor(start, end, stub='short_back') == start
    assert sch.regular_anchor(start, end, stub='long_back', first_date=first) == first


def test_coupons_per_year():
    assert [sch.coupons_per_year(f) for f in ('1M', '3M', '6M', '1Y')] == [12, 4, 2, 1]
    for f in ('5M', '2Y', '1W'):
        with pytest.raises(ValueError):
            sch.coupons_per_year(f)


################ Legs ##############################################################################

def test_leg_payment_lag_and_accruals():
    leg = sch.make_leg_schedule(dt.date(2026, 10, 26), dt.date(2031, 10, 26), SOFR)
    assert (leg.adj_end == dates64('2027-10-26', '2028-10-26', '2029-10-26', '2030-10-28', '2031-10-27')).all()
    assert (leg.payment == dates64('2027-10-28', '2028-10-30', '2029-10-30', '2030-10-30', '2031-10-29')).all()
    ref = [365 / 360, 366 / 360, 365 / 360, 367 / 360, 364 / 360]
    assert np.allclose(leg.accrual_fraction, ref, rtol=0, atol=1e-12)
    assert leg.fixing is None
    assert leg.n_periods == 5


def test_leg_fixing_calendar():
    # Period starting Wed 5-May-2027, two days after the UK May bank holiday (TARGET open)
    on_leg_cal = sch.LegConvention('6M', DayCount.ACT360, 'EUR,GBP', fixing_lag=2)
    on_target = sch.LegConvention('6M', DayCount.ACT360, 'EUR,GBP', fixing_lag=2, fixing_calendar='EUR')
    assert sch.make_leg_schedule(dt.date(2027, 5, 5), dt.date(2028, 5, 5), on_leg_cal).fixing[0] == np.datetime64('2027-04-30')
    assert sch.make_leg_schedule(dt.date(2027, 5, 5), dt.date(2028, 5, 5), on_target).fixing[0] == np.datetime64('2027-05-03')


def test_leg_bond_style_accrual():
    # Payments roll to business days, accruals stay on the unadjusted dates
    bond_style = sch.LegConvention('6M', DayCount.D30_360, 'USD', bdc=BDC.F, adjust_accrual=False)
    swap_style = sch.LegConvention('6M', DayCount.D30_360, 'USD', bdc=BDC.F, adjust_accrual=True)
    start, end = dt.date(2026, 2, 15), dt.date(2030, 2, 15)
    leg = sch.make_leg_schedule(start, end, bond_style)
    assert (leg.payment[:2] == dates64('2026-08-17', '2027-02-16')).all()  # weekend, Presidents' Day
    assert np.allclose(leg.accrual_fraction, 0.5, rtol=0, atol=1e-12)
    adj = sch.make_leg_schedule(start, end, swap_style).accrual_fraction
    assert abs(adj[1] - 179 / 360) < 1e-12  # adjusted 17-Aug-26 -> 16-Feb-27 on 30/360


def test_payment_times():
    leg = sch.make_leg_schedule(dt.date(2026, 10, 26), dt.date(2028, 10, 26), SOFR)
    t = leg.payment_times(dt.datetime(2026, 10, 22))
    assert np.allclose(t, [371 / 365, 739 / 365], rtol=0, atol=1e-12)


################ Swaps #############################################################################

def test_spot_swap_dates():
    swap = sch.make_spot_swap_scheduler(dt.date(2026, 10, 23), '3Y', USD_OIS)  # Friday trade
    assert swap.start == np.datetime64('2026-10-27')  # T+2 = Tuesday
    assert swap.maturity == np.datetime64('2029-10-29')  # 27-Oct-2029 is a Saturday
    assert swap.fixed.n_periods == 3 and swap.floating.n_periods == 3


def test_forward_start_swap():
    swap = sch.make_spot_swap_scheduler(dt.date(2026, 10, 23), '5Y', USD_OIS, forward='5Y')
    assert swap.start == np.datetime64('2031-10-27')
    assert swap.maturity == np.datetime64('2036-10-27')


def test_swap_legs_with_different_frequencies():
    eur = sch.SwapConvention(sch.LegConvention('1Y', DayCount.D30_360, 'EUR'),
                             sch.LegConvention('6M', DayCount.ACT360, 'EUR', fixing_lag=2))
    swap = sch.make_spot_swap_scheduler(dt.date(2026, 10, 23), '2Y', eur)
    assert swap.fixed.n_periods == 2 and swap.floating.n_periods == 4
    assert swap.floating.fixing[0] == np.datetime64('2026-10-23')  # T-2 from spot = trade date
    assert swap.fixed.adj_end[-1] == swap.floating.adj_end[-1]


################ Bonds #############################################################################

def test_bond_schedule():
    bond = sch.make_bond_scheduler(dt.date(2025, 11, 30), dt.date(2035, 11, 30), UST)
    assert (bond.schedule.unadj_end[:3] == dates64('2026-05-31', '2026-11-30', '2027-05-31')).all()  # EOM rule
    assert bond.schedule.payment[0] == np.datetime64('2026-06-01')  # 31-May-2026 is a Sunday
    assert bond.maturity == np.datetime64('2035-11-30')
    assert bond.coupons_per_year == 2
    assert bond.anchor == dt.date(2035, 11, 30)
    assert np.allclose(bond.schedule.accrual_fraction, 0.5, rtol=0, atol=1e-12)


def test_bond_maturity_on_business_day():
    bond = sch.make_bond_scheduler(dt.date(2026, 1, 10), dt.date(2031, 2, 15), GILT)  # 15-Feb-2031 is a Saturday
    assert bond.maturity == np.datetime64('2031-02-17')


def test_bond_accrual_fraction():
    d = dt.date
    bond = sch.make_bond_scheduler(d(2026, 2, 15), d(2036, 2, 15), UST)
    assert abs(bond.accrual_fraction(d(2026, 2, 15), d(2026, 5, 15)) - 0.5 * 89 / 181) < 1e-12
    stub_bond = sch.make_bond_scheduler(d(2026, 1, 10), d(2031, 2, 15), GILT)
    assert abs(stub_bond.accrual_fraction(d(2026, 1, 10), d(2026, 1, 20)) - 10 / 368) < 1e-12


def test_bond_datetime_inputs():
    a = sch.make_bond_scheduler(dt.date(2026, 1, 10), dt.date(2031, 2, 15), GILT)
    b = sch.make_bond_scheduler(dt.datetime(2026, 1, 10), dt.datetime(2031, 2, 15), GILT)
    assert (a.schedule.payment == b.schedule.payment).all()
    assert np.allclose(a.schedule.accrual_fraction, b.schedule.accrual_fraction, rtol=0, atol=1e-15)
    assert b.anchor == dt.date(2031, 2, 15)


def test_to_date():
    d = dt.date(2026, 5, 15)
    assert sch.to_date(d) == d
    assert sch.to_date(dt.datetime(2026, 5, 15, 10, 30)) == d
    assert sch.to_date(np.datetime64('2026-05-15')) == d
    assert type(sch.to_date(np.datetime64('2026-05-15'))) is dt.date


def test_jgb_first_coupon():
    d = dt.date
    issue, mat = d(2026, 10, 1), d(2036, 9, 20)
    assert sch.previous_coupon_date(issue, mat, JGB) == d(2026, 9, 20)
    full = sch.make_bond_scheduler(issue, mat, JGB, accrual_start=sch.previous_coupon_date(issue, mat, JGB))
    assert full.schedule.unadj_start[0] == np.datetime64('2026-09-20')  # accrues from the previous 20th
    assert np.allclose(full.coupon_fraction, 0.5, rtol=0, atol=1e-15)  # full first coupon
    assert full.schedule.payment[0] == np.datetime64('2027-03-23')  # 20th Sat, 21-22 holidays
    assert abs(full.accrued_fraction(d(2026, 9, 20), d(2026, 10, 2)) - 12 / 365) < 1e-12
    short = sch.make_bond_scheduler(issue, mat, JGB)  # same bond without the term: accrues from issue
    # short first period: 0.5 less 11 unissued days (20-Sep to 1-Oct) / 365; ICMA would give 0.5 * 170/181
    assert abs(short.coupon_fraction[0] - (0.5 - 11 / 365)) < 1e-12
    assert np.allclose(full.coupon_fraction, 0.5, rtol=0, atol=1e-15)  # unchanged with a full first coupon
    assert short.schedule.unadj_start[0] == np.datetime64('2026-10-01')


def test_can_first_coupon():
    d = dt.date
    assert abs(sch.make_bond_scheduler(d(2026, 6, 10), d(2036, 12, 1), CAN).coupon_fraction[0] - 174 / 365) < 1e-12
    assert abs(sch.make_bond_scheduler(d(2026, 8, 2), d(2036, 2, 1), CAN).coupon_fraction[0]
               - (0.5 - 1 / 365)) < 1e-12  # 183 days into a 184-day quasi-period: counts back
    long = sch.make_bond_scheduler(d(2026, 3, 10), d(2036, 12, 1), CAN, stub='long_front')
    assert abs(long.coupon_fraction[0] - (0.5 + 83 / 365)) < 1e-12


def test_coupon_schedule():
    bond = sch.make_bond_scheduler(dt.date(2026, 10, 1), dt.date(2036, 12, 1), CAN)
    table = bond.coupon_schedule(0.04)
    np.testing.assert_allclose(table['Coupon'], 4.0 * bond.coupon_fraction)
    assert table['Coupon'][0] != pytest.approx(4.0 * table['Accrual fraction'][0])  # Canadian stub, not ICMA


def test_stub_complement_needs_daycount():
    with pytest.raises(ValueError):
        dataclasses.replace(JGB, stub_daycount=None)


################## US corporates: 1/f per regular period, 30/360 over quasi-coupon pieces ###########
US_CORP_ISSUE, US_CORP_MAT = dt.date(2026, 3, 1), dt.date(2031, 6, 15)


def test_us_corp_regular_periods_are_one_over_frequency():
    s = sch.make_bond_scheduler(US_CORP_ISSUE, US_CORP_MAT, US_CORP)
    np.testing.assert_allclose(s.coupon_fraction[1:], 0.5, rtol=0, atol=1e-15)


def test_us_corp_fixed_regular_periods_vs_plain_30_360():
    # EOM schedule Feb/Aug: 30/360 on Feb 28 -> Aug 31 is 183/360, the fixed convention pays 1/f
    s = sch.make_bond_scheduler(dt.date(2026, 2, 28), dt.date(2031, 8, 31), US_CORP)
    plain = dataclasses.replace(US_CORP.leg, fixed_regular_periods=False)
    starts, ends = s.accrual_dates()
    k = int(np.flatnonzero(starts == np.datetime64('2027-02-28'))[0])
    plain_alpha = sch.accrual_fractions([sch.to_date(starts[k])], [sch.to_date(ends[k])], plain, s.anchor)[0]
    assert s.coupon_fraction[k] == 0.5
    assert plain_alpha == pytest.approx(183.0 / 360.0, abs=1e-15)


@pytest.mark.parametrize("stub, n_days", [('short_front', 104), ('long_front', 284)])
def test_us_corp_irregular_first_coupon_is_30_360_over_pieces(stub, n_days):
    # Long stub: 03-01 -> 06-15 (104) + full quasi-period 06-15 -> 12-15 (180)
    s = sch.make_bond_scheduler(US_CORP_ISSUE, US_CORP_MAT, US_CORP, stub=stub)
    assert s.coupon_fraction[0] == pytest.approx(n_days / 360.0, abs=1e-15)


@pytest.mark.parametrize("start, end, n_days", [((2026, 12, 15), (2027, 2, 1), 46),
                                                ((2026, 3, 1), (2026, 5, 1), 60),
                                                ((2026, 3, 1), (2026, 6, 15), 104)])
def test_us_corp_accrual_fraction(start, end, n_days):
    s = sch.make_bond_scheduler(US_CORP_ISSUE, US_CORP_MAT, US_CORP)
    assert s.accrual_fraction(dt.date(*start), dt.date(*end)) == pytest.approx(n_days / 360.0, abs=1e-15)


@pytest.mark.parametrize("stub, ref", [('short_front', 106 / 365), ('long_front', 106 / 365 + 0.5)])
def test_stub_daycount_without_complement(stub, ref):
    # Broken part on stub_daycount (ACT/365F), full quasi-periods at 1/f; no market convention uses it yet
    conv = dataclasses.replace(US_CORP, stub_daycount=DayCount.ACT365F)
    s = sch.make_bond_scheduler(US_CORP_ISSUE, US_CORP_MAT, conv, stub=stub)
    assert s.coupon_fraction[0] == pytest.approx(ref, abs=1e-15)
    np.testing.assert_allclose(s.coupon_fraction[1:], 0.5, rtol=0, atol=1e-15)
