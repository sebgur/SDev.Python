import datetime as dt
import numpy as np
import pytest
from sdevpy.utilities import daycounts as dc
from sdevpy.utilities.calendars import Period


def test_yearfraction_act360():
    start, end = dt.date(2024, 1, 15), dt.date(2024, 4, 15)
    test = dc.yearfraction(start, end, dc.DayCount.ACT360)
    ref = 91 / 360
    assert abs(test - ref) < 1e-12


def test_yearfraction_act365f():
    start, end = dt.date(2024, 1, 15), dt.date(2024, 4, 15)
    test = dc.yearfraction(start, end, dc.DayCount.ACT365F)
    ref = 91 / 365
    assert abs(test - ref) < 1e-12


def test_yearfraction_30_360():
    # 30/360 treats each month as 30 days regardless of actual length
    start, end = dt.date(2024, 1, 31), dt.date(2024, 2, 29)
    test = dc.yearfraction(start, end, dc.DayCount.D30_360)
    ref = 29 / 360  # d1 clamped 31->30, d2=29 (not 31, no clamp) -> 0*360 + 1*30 + (29-30)
    assert abs(test - ref) < 1e-12


def test_yearfraction_act365_nl():
    start, end = dt.date(2027, 12, 20), dt.date(2028, 6, 20)  # crosses 29-Feb-2028
    test = dc.yearfraction(start, end, dc.DayCount.ACT365_NL)
    ref = 182 / 365
    assert abs(test - ref) < 1e-12
    assert dc.yearfraction(dt.date(2028, 2, 28), dt.date(2028, 2, 29), dc.DayCount.ACT365_NL) == 0.0


# Standard 30/360 example dates: (start, end, days 30/360 US, days 30E/360, days 30/360 EOM)
_D30_CASES = [
    ((2007, 1, 15), (2007, 1, 30), 15, 15, 15),
    ((2007, 1, 15), (2007, 2, 15), 30, 30, 30),
    ((2007, 1, 15), (2007, 7, 15), 180, 180, 180),
    ((2007, 9, 30), (2008, 3, 31), 180, 180, 180),
    ((2007, 9, 30), (2007, 10, 31), 30, 30, 30),
    ((2007, 9, 30), (2008, 9, 30), 360, 360, 360),
    ((2007, 1, 31), (2007, 2, 28), 28, 28, 28),
    ((2006, 8, 31), (2007, 2, 28), 178, 178, 178),
    ((2007, 2, 28), (2007, 8, 28), 180, 180, 178),
    ((2007, 2, 14), (2007, 2, 28), 14, 14, 14),
    ((2007, 2, 26), (2008, 2, 29), 363, 363, 363),
    ((2008, 2, 29), (2009, 2, 28), 359, 359, 360),
    ((2008, 2, 29), (2008, 3, 30), 31, 31, 30),
    ((2008, 2, 29), (2008, 3, 31), 32, 31, 30),
    ((2007, 2, 28), (2007, 3, 5), 7, 7, 5),
    ((2007, 10, 31), (2007, 11, 28), 28, 28, 28),
    ((2007, 8, 31), (2008, 2, 29), 179, 179, 179),
    ((2008, 2, 29), (2008, 8, 31), 182, 181, 180),
    ((2008, 8, 31), (2009, 2, 28), 178, 178, 178),
    ((2009, 2, 28), (2009, 8, 31), 183, 182, 180),
]


@pytest.mark.parametrize("start, end, us, eur, eom", _D30_CASES)
def test_yearfraction_30_360_variants(start, end, us, eur, eom):
    s, e = dt.date(*start), dt.date(*end)
    assert dc.yearfraction(s, e, dc.DayCount.D30_360) == pytest.approx(us / 360, abs=1e-15)
    assert dc.yearfraction(s, e, dc.DayCount.D30E_360) == pytest.approx(eur / 360, abs=1e-15)
    assert dc.yearfraction(s, e, dc.DayCount.D30_360_EOM) == pytest.approx(eom / 360, abs=1e-15)


def test_30_360_accepts_datetimes():
    s, e = dt.datetime(2008, 2, 29, 10), dt.datetime(2008, 8, 31, 17)
    assert dc.yearfraction(s, e, dc.DayCount.D30_360) == pytest.approx(182 / 360, abs=1e-15)


@pytest.mark.parametrize("convention", [dc.DayCount.ACT360, dc.DayCount.ACT365F, dc.DayCount.ACT365_NL,
                                        dc.DayCount.ACTACT_ISDA])
def test_act_vectorized(convention):
    """ Lists/arrays of dates give an array matching the scalar results; scalars give a float """
    starts = [dt.date(2023, 12, 31), dt.date(2024, 2, 28), dt.date(2024, 2, 29)]
    ends = [dt.date(2024, 12, 31), dt.date(2024, 3, 1), dt.date(2025, 2, 28)]
    out = dc.yearfraction(starts, ends, convention)
    assert isinstance(out, np.ndarray) and out.shape == (3,)
    scalar = [dc.yearfraction(s, e, convention) for s, e in zip(starts, ends, strict=True)]
    assert all(type(x) is float for x in scalar)
    np.testing.assert_allclose(out, scalar, rtol=0, atol=0)
    # Broadcasting: one start against several ends
    np.testing.assert_allclose(dc.yearfraction(starts[0], ends, convention),
                               [dc.yearfraction(starts[0], e, convention) for e in ends], rtol=0, atol=0)


def _nl_days_brute(s, e):
    days, d = 0, s
    while d < e:
        d += dt.timedelta(days=1)
        days += not (d.month == 2 and d.day == 29)
    return days


@pytest.mark.parametrize("start, end", [((1899, 12, 1), (1901, 3, 1)),   # 1900 not a leap year
                                        ((1999, 12, 1), (2001, 3, 1)),   # 2000 is
                                        ((2024, 2, 29), (2024, 3, 1)),   # from Feb 29
                                        ((2024, 2, 28), (2028, 2, 29)),  # to Feb 29, two leap days in range
                                        ((2025, 3, 1), (2025, 3, 1)),    # empty
                                        ((2028, 6, 20), (2027, 12, 20))])  # negative
def test_act365_nl_matches_day_by_day_count(start, end):
    s, e = dt.date(*start), dt.date(*end)
    expected = _nl_days_brute(s, e) if s <= e else -_nl_days_brute(e, s)
    assert dc.yearfraction(s, e, dc.DayCount.ACT365_NL) * 365 == pytest.approx(expected, abs=1e-12)


_ISDA_CASES = [((2003, 11, 1), (2004, 5, 1), 61 / 365 + 121 / 366),          # ISDA 2006 example, across year end
               ((2021, 3, 1), (2021, 9, 1), 184 / 365),                      # within a non-leap year
               ((2024, 3, 1), (2024, 9, 1), 184 / 366),                      # within a leap year
               ((2020, 1, 1), (2021, 1, 1), 1.0),                            # full leap year
               ((2019, 12, 15), (2022, 3, 15), 17 / 365 + 2.0 + 73 / 365),  # two full years in between
               ((2025, 3, 1), (2025, 3, 1), 0.0),                            # empty
               ((2004, 5, 1), (2003, 11, 1), -(61 / 365 + 121 / 366))]       # negative


@pytest.mark.parametrize("start, end, expected", _ISDA_CASES)
def test_yearfraction_actact_isda(start, end, expected):
    yf = dc.yearfraction(dt.date(*start), dt.date(*end), dc.DayCount.ACTACT_ISDA)
    assert type(yf) is float
    assert yf == pytest.approx(expected, abs=1e-12)


def _isda_brute(s, e):
    """ Sum over the days in [s, e) of 1 / days in that day's year """
    total, d = 0.0, s
    while d < e:
        total += 1.0 / (dt.date(d.year + 1, 1, 1) - dt.date(d.year, 1, 1)).days
        d += dt.timedelta(days=1)
    return total


@pytest.mark.parametrize("start, end", [((1899, 12, 1), (1901, 3, 1)),   # 1900 not a leap year
                                        ((1999, 12, 1), (2001, 3, 1)),   # 2000 is
                                        ((2024, 2, 29), (2024, 3, 1)),   # Feb 29 itself
                                        ((2023, 7, 14), (2031, 2, 3)),   # several years, two leap years
                                        ((2028, 6, 20), (2027, 12, 20))])  # negative
def test_actact_isda_matches_day_by_day_sum(start, end):
    s, e = dt.date(*start), dt.date(*end)
    expected = _isda_brute(s, e) if s <= e else -_isda_brute(e, s)
    assert dc.yearfraction(s, e, dc.DayCount.ACTACT_ISDA) == pytest.approx(expected, abs=1e-12)


@pytest.mark.parametrize("convention", [dc.DayCount.ACTACT_ICMA, dc.DayCount.ACT365_CANADIAN])
def test_schedule_daycounts_raise(convention):
    with pytest.raises(ValueError, match="needs a coupon schedule"):
        dc.yearfraction(dt.date(2024, 1, 1), dt.date(2024, 7, 1), convention)


def test_unsupported_daycount_raises():
    with pytest.raises(ValueError, match="Unsupported day count"):
        dc.yearfraction(dt.date(2024, 1, 1), dt.date(2024, 7, 1), "ACT/360")


def test_act365_canadian():
    """ Semi-annual quasi periods 1-Jun-27 / 1-Dec-27 (183 days) / 1-Jun-28 (183 days) """
    q = [dt.date(2027, 6, 1), dt.date(2027, 12, 1), dt.date(2028, 6, 1)]
    f = 2
    assert dc.act365_canadian(q[0], q[1], q, f) == 0.5  # full period: exactly 1/f
    assert dc.act365_canadian(q[0], q[2], q, f) == 1.0
    assert dc.act365_canadian(q[0], dt.date(2027, 11, 30), q, f) == pytest.approx(182 / 365, abs=1e-15)  # 182 < 182.5
    assert dc.act365_canadian(dt.date(2027, 6, 2), q[1], q, f) == pytest.approx(182 / 365, abs=1e-15)
    # 183 days in a 184-day period would be >= 365/f: 1/f - (period - d)/365
    q2 = [dt.date(2027, 12, 1), dt.date(2028, 6, 2)]  # 184 days
    assert dc.act365_canadian(dt.date(2027, 12, 2), q2[1], q2, f) == pytest.approx(0.5 - 1 / 365, abs=1e-15)
    # Range touching only the second period: the first contributes nothing
    assert dc.act365_canadian(q[1], dt.date(2028, 1, 1), q, f) == pytest.approx(31 / 365, abs=1e-15)
    assert dc.act365_canadian(q[1], q[1], q, f) == 0.0


def test_icma_yearfraction():
    q = [dt.date(2024, 1, 15), dt.date(2024, 7, 15), dt.date(2025, 1, 15)]  # 182 and 184 days
    assert dc.icma_yearfraction(q[0], q[1], q, 2) == 0.5
    assert dc.icma_yearfraction(q[0], q[2], q, 2) == 1.0
    s, e = dt.date(2024, 4, 15), dt.date(2024, 10, 15)  # 91 days in the first, 92 in the second period
    assert dc.icma_yearfraction(s, e, q, 2) == pytest.approx(91 / (2 * 182) + 92 / (2 * 184), abs=1e-15)


_DAYCOUNT_STRINGS = [("ACT/360", dc.DayCount.ACT360),
                     ("act/365", dc.DayCount.ACT365F),
                     (" 30/360 ", dc.DayCount.D30_360),
                     ("30/360 EOM", dc.DayCount.D30_360_EOM),
                     ("30E/360", dc.DayCount.D30E_360),
                     ("Act/Act", dc.DayCount.ACTACT_ISDA)]


@pytest.mark.xfail(strict=True, raises=AttributeError, reason="to_daycount calls .upper without parentheses")
@pytest.mark.parametrize("dc_str, expected", _DAYCOUNT_STRINGS)
def test_to_daycount(dc_str, expected):
    assert dc.to_daycount(dc_str) is expected


@pytest.mark.xfail(strict=True, raises=AttributeError, reason="to_daycount calls .upper without parentheses")
def test_to_daycount_unknown_raises():
    with pytest.raises(ValueError, match="Unknown daycount string"):
        dc.to_daycount("BUS/252")


@pytest.mark.xfail(strict=True, reason="to_daycount removes spaces, so the 'ACT/ACT ICMA' key can never match")
def test_to_daycount_actact_icma():
    assert dc.to_daycount("ACT/ACT ICMA") is dc.DayCount.ACTACT_ICMA


# Unadjusted 15-Jan -> 15-Feb, adjusted end rolled to Mon 16-Feb
_PERIOD = Period(dt.date(2026, 1, 15), dt.date(2026, 2, 15), dt.date(2026, 1, 15), dt.date(2026, 2, 16))


@pytest.mark.parametrize("convention, expected", [
    (dc.DayCount.D30_360, 30 / 360),
    (dc.DayCount.D30E_360, 30 / 360),
    (dc.DayCount.D30_360_EOM, 30 / 360),
    (dc.DayCount.ACT360, 32 / 360),
    (dc.DayCount.ACT365F, 32 / 365),
])
def test_period_yearfraction(convention, expected):
    """ 30/360 family accrues on unadjusted dates, ACT family on adjusted dates """
    assert dc.period_yearfraction(_PERIOD, convention) == pytest.approx(expected, abs=1e-15)
