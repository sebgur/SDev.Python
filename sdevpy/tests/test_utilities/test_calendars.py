import datetime as dt
import numpy as np
import pytest
import sdevpy.utilities.calendars as cdr
from sdevpy.utilities.calendars import (BDC, Calendar, Period, is_eom, to_eom, is_last_business_day_of_month,
                                        third_wednesday, next_imm_date, prev_imm_date, make_calendar, make_schedule,
                                        to_datetime, list_mcal_calendars)


d = dt.date
# Test calendar: weekends plus 2-Sep-2024 (Mon) and 25-Dec-2024 (Wed)
HOLS = {d(2024, 9, 2), d(2024, 12, 25)}
CAL = Calendar("TEST", HOLS)
WE = Calendar("WE")


# ---------------------------------------------------------------------------------------------------------------
# Calendar basics
# ---------------------------------------------------------------------------------------------------------------
def test_holiday_weekend_business_day():
    assert CAL.is_holiday(d(2024, 12, 25)) and CAL.is_holiday(dt.datetime(2024, 12, 25, 15, 30))
    assert not CAL.is_weekend(d(2024, 12, 25)) and not CAL.is_business_day(d(2024, 12, 25))
    assert CAL.is_weekend(d(2024, 8, 31)) and CAL.is_weekend(dt.datetime(2024, 9, 1))
    assert CAL.is_business_day(d(2024, 8, 30))
    assert CAL.to_date(dt.datetime(2024, 1, 2, 9)) == d(2024, 1, 2) and CAL.to_date(d(2024, 1, 2)) == d(2024, 1, 2)


def test_default_holidays_and_repr():
    assert WE._holidays == set()
    assert repr(CAL) == "Calendar('TEST', 2 holidays)"
    assert repr(WE) == "Calendar('WE', 0 holidays)"


def test_combine_calendars():
    other = Calendar("OTHER", {d(2024, 12, 26)})
    both = CAL + other
    assert both.name == "TEST+OTHER" and both._holidays == HOLS | {d(2024, 12, 26)}
    assert CAL._holidays == HOLS  # operands unchanged


# ---------------------------------------------------------------------------------------------------------------
# Business day conventions and business day arithmetic
# ---------------------------------------------------------------------------------------------------------------
@pytest.mark.parametrize("date, bdc, expected", [
    (d(2024, 8, 31), BDC.F, d(2024, 9, 3)),    # Sat -> skips Sun and the 2-Sep holiday
    (d(2024, 8, 31), BDC.MF, d(2024, 8, 30)),  # following crosses into September: back to Fri
    (d(2024, 8, 31), BDC.P, d(2024, 8, 30)),
    (d(2024, 8, 31), BDC.MP, d(2024, 8, 30)),  # preceding stays in August
    (d(2024, 9, 1), BDC.P, d(2024, 8, 30)),
    (d(2024, 9, 1), BDC.MP, d(2024, 9, 3)),    # preceding crosses into August: forward to Tue
    (d(2024, 9, 1), BDC.MF, d(2024, 9, 3)),
    (d(2024, 12, 25), BDC.F, d(2024, 12, 26)),
    (d(2024, 12, 25), BDC.U, d(2024, 12, 25)),
    (d(2024, 8, 30), BDC.MP, d(2024, 8, 30)),  # business day: unchanged under every convention
])
def test_adjust(date, bdc, expected):
    assert CAL.adjust(date, bdc) == expected


def test_add_business_days():
    assert CAL.add_business_days(d(2024, 8, 30), 1) == d(2024, 9, 3)  # Fri + 1: weekend and holiday skipped
    assert CAL.add_business_days(d(2024, 9, 3), -1) == d(2024, 8, 30)
    assert CAL.add_business_days(d(2024, 8, 30), 5) == d(2024, 9, 9)
    assert CAL.add_business_days(d(2024, 8, 31), 0) == d(2024, 8, 31)  # 0: no adjustment


def test_business_days_between():
    assert CAL.business_days_between(d(2024, 8, 30), d(2024, 9, 9)) == 5
    assert CAL.business_days_between(d(2024, 9, 9), d(2024, 8, 30)) == -5
    assert CAL.business_days_between(d(2024, 8, 30), d(2024, 8, 30)) == 0
    assert CAL.business_days_between(d(2024, 12, 20), d(2024, 12, 27)) == 4  # 23, 24, 26, 27


@pytest.mark.parametrize("start", [d(2024, 8, 28), d(2024, 8, 31), d(2024, 9, 2), d(2024, 12, 31)])
@pytest.mark.parametrize("end", [d(2024, 8, 26), d(2024, 9, 3), d(2024, 12, 24), d(2025, 1, 6)])
def test_business_days_between_inverts_add(start, end):
    """ For a business-day end, adding the count of business days between start and end gets back to end """
    assert CAL.add_business_days(start, CAL.business_days_between(start, end)) == end


# ---------------------------------------------------------------------------------------------------------------
# Month ends and IMM dates
# ---------------------------------------------------------------------------------------------------------------
@pytest.mark.parametrize("date, eom", [(d(2024, 2, 28), d(2024, 2, 29)), (d(2023, 2, 1), d(2023, 2, 28)),
                                       (d(2024, 12, 31), d(2024, 12, 31)), (d(2024, 4, 15), d(2024, 4, 30))])
def test_eom(date, eom):
    assert to_eom(date) == eom
    assert is_eom(eom) and (date == eom) == is_eom(date)


def test_is_last_business_day_of_month():
    assert is_last_business_day_of_month(CAL, d(2024, 8, 30))  # Aug 31 is a Saturday
    assert not is_last_business_day_of_month(CAL, d(2024, 8, 29))
    assert not is_eom(d(2024, 8, 30))  # the two notions differ exactly there
    assert is_last_business_day_of_month(CAL, d(2024, 12, 31))


def test_third_wednesday():
    assert third_wednesday(2024, 3) == d(2024, 3, 20)
    assert third_wednesday(2025, 1) == d(2025, 1, 15)  # month starting on a Wednesday
    assert third_wednesday(2024, 5) == d(2024, 5, 15)


@pytest.mark.parametrize("date, nxt, prv", [
    (d(2024, 1, 10), d(2024, 3, 20), d(2023, 12, 20)),
    (d(2024, 3, 20), d(2024, 6, 19), d(2023, 12, 20)),  # on an IMM date: strictly after / before
    (d(2024, 3, 21), d(2024, 6, 19), d(2024, 3, 20)),
    (d(2024, 12, 19), d(2025, 3, 19), d(2024, 12, 18)),  # past the December IMM: next year
    (d(2024, 6, 1), d(2024, 6, 19), d(2024, 3, 20)),
])
def test_imm_dates(date, nxt, prv):
    assert next_imm_date(date) == nxt and prev_imm_date(date) == prv


# ---------------------------------------------------------------------------------------------------------------
# Schedules and periods
# ---------------------------------------------------------------------------------------------------------------
def test_make_schedule_regular():
    sched = CAL.make_schedule(d(2024, 3, 2), d(2025, 3, 2), "3M", convention=BDC.MF)  # Sat start and end
    assert sched == [d(2024, 3, 4), d(2024, 6, 3), d(2024, 9, 3), d(2024, 12, 2), d(2025, 3, 3)]  # 2-Jun Sun, 2-Sep hol


def test_make_schedule_termination_convention():
    sched = CAL.make_schedule(d(2024, 6, 30), d(2024, 8, 31), "1M", convention=BDC.F,
                              termination_convention=BDC.P)
    assert sched == [d(2024, 7, 1), d(2024, 7, 31), d(2024, 8, 30)]  # end preceding, others following


def test_make_schedule_convert_to_datetime():
    sched = WE.make_schedule(d(2024, 1, 15), d(2024, 7, 15), "3M", convert_to_datetime=True)
    assert sched == [dt.datetime(2024, 1, 15), dt.datetime(2024, 4, 15), dt.datetime(2024, 7, 15)]


def test_make_schedule_dedups_adjusted_dates():
    """ 1D rolls over a weekend: Sat and Sun both adjust to Mon under F, which appears once """
    sched = WE.make_schedule(d(2024, 8, 30), d(2024, 9, 3), "1D", convention=BDC.F)
    assert sched == [d(2024, 8, 30), d(2024, 9, 2), d(2024, 9, 3)]


def test_make_schedule_eom():
    """ End on a month end with eom: every roll on the month end, including February """
    sched = WE.make_schedule(d(2023, 11, 30), d(2024, 5, 31), "1M", convention=BDC.U, eom=True)
    assert sched == [d(2023, 11, 30), d(2023, 12, 31), d(2024, 1, 31), d(2024, 2, 29), d(2024, 3, 31),
                     d(2024, 4, 30), d(2024, 5, 31)]
    no_eom = WE.make_schedule(d(2023, 11, 30), d(2024, 5, 31), "1M", convention=BDC.U)
    assert no_eom[1:5] == [d(2023, 12, 31), d(2024, 1, 31), d(2024, 2, 29), d(2024, 3, 31)]  # from the anchor


def test_make_schedule_imm():
    sched = WE.make_schedule(d(2024, 3, 20), d(2025, 3, 19), "3M", convention=BDC.U, roll_convention="IMM")
    assert sched == [d(2024, 3, 20), d(2024, 6, 19), d(2024, 9, 18), d(2024, 12, 18), d(2025, 3, 19)]
    semi = WE.make_schedule(d(2024, 3, 20), d(2025, 3, 19), "6M", convention=BDC.U, roll_convention="IMM")
    assert semi == [d(2024, 3, 20), d(2024, 9, 18), d(2025, 3, 19)]


@pytest.mark.parametrize("term", ["1M", "4M", "10D", "0M"])
def test_make_schedule_imm_needs_quarterly_term(term):
    with pytest.raises(ValueError, match="IMM roll convention requires"):
        WE.make_schedule(d(2024, 3, 20), d(2025, 3, 19), term, roll_convention="IMM")


@pytest.mark.parametrize("stub, expected", [
    ("short_front", [d(2024, 1, 15), d(2024, 2, 15), d(2024, 5, 15), d(2024, 8, 15)]),
    ("long_front", [d(2024, 1, 15), d(2024, 5, 15), d(2024, 8, 15)]),
    ("short_back", [d(2024, 1, 15), d(2024, 4, 15), d(2024, 7, 15), d(2024, 8, 15)]),
    ("long_back", [d(2024, 1, 15), d(2024, 4, 15), d(2024, 8, 15)]),
])
def test_stubs(stub, expected):
    assert WE.make_schedule(d(2024, 1, 15), d(2024, 8, 15), "3M", convention=BDC.U, stub=stub) == expected


@pytest.mark.xfail(strict=True, reason="_regular_roll_dates pops a date for long_front/long_back even when there is "
                                       "no stub: a regular Jan-Apr-Jul schedule loses its middle date")
@pytest.mark.parametrize("stub", ["long_front", "long_back"])
def test_long_stub_without_stub_is_regular(stub):
    sched = WE.make_schedule(d(2024, 1, 15), d(2024, 7, 15), "3M", convention=BDC.U, stub=stub)
    assert sched == [d(2024, 1, 15), d(2024, 4, 15), d(2024, 7, 15)]


def test_first_and_next_to_last_dates():
    sched = WE.make_schedule(d(2024, 1, 10), d(2025, 2, 20), "6M", convention=BDC.U,
                             first_date=d(2024, 3, 15), next_to_last_date=d(2024, 9, 15))
    assert sched == [d(2024, 1, 10), d(2024, 3, 15), d(2024, 9, 15), d(2025, 2, 20)]
    front = WE.make_schedule(d(2024, 1, 10), d(2025, 3, 15), "6M", convention=BDC.U, first_date=d(2024, 3, 15))
    assert front == [d(2024, 1, 10), d(2024, 3, 15), d(2024, 9, 15), d(2025, 3, 15)]


@pytest.mark.parametrize("kwargs, match", [
    ({'first_date': d(2024, 1, 10)}, "first_date must be strictly between"),
    ({'first_date': d(2025, 3, 1)}, "first_date must be strictly between"),
    ({'next_to_last_date': d(2025, 2, 20)}, "next_to_last_date must be strictly between"),
    ({'next_to_last_date': d(2023, 12, 1)}, "next_to_last_date must be strictly between"),
    ({'first_date': d(2024, 9, 15), 'next_to_last_date': d(2024, 3, 15)}, "first_date must precede"),
])
def test_stub_dates_validation(kwargs, match):
    with pytest.raises(ValueError, match=match):
        WE.make_schedule(d(2024, 1, 10), d(2025, 2, 20), "6M", **kwargs)


def test_make_periods():
    """ Rolls anchored at the end (1-Sep): unadjusted 1-Jun, adjusted MF to Mon 3-Jun; end adjusted preceding """
    kw = dict(convention=BDC.MF, termination_convention=BDC.P)
    periods = CAL.make_periods(d(2024, 3, 2), d(2024, 9, 1), "3M", **kw)
    assert periods == [Period(d(2024, 3, 2), d(2024, 6, 1), d(2024, 3, 4), d(2024, 6, 3)),
                       Period(d(2024, 6, 1), d(2024, 9, 1), d(2024, 6, 3), d(2024, 8, 30))]
    sched = CAL.make_schedule(d(2024, 3, 2), d(2024, 9, 1), "3M", **kw)
    assert [p.adj_start for p in periods] + [periods[-1].adj_end] == sched


# ---------------------------------------------------------------------------------------------------------------
# Calendar factory and helpers
# ---------------------------------------------------------------------------------------------------------------
def test_make_calendar_currency():
    usd = make_calendar("USD")
    assert usd.name == "USD" and make_calendar("USD") is usd  # cached
    assert usd.is_holiday(d(2024, 12, 25)) and usd.is_holiday(d(2026, 7, 3))  # 4-Jul-2026 Sat, observed Fri
    assert not usd.is_holiday(d(2024, 12, 26))
    assert make_calendar("WE")._holidays == set()


def test_make_calendar_combined():
    combo = make_calendar("USD,GBP")
    assert combo.name == "USD+GBP"
    assert combo.is_holiday(d(2024, 7, 4)) and combo.is_holiday(d(2024, 8, 26))  # US Independence, UK Aug bank hol
    assert not make_calendar("USD").is_holiday(d(2024, 8, 26))


def test_make_calendar_canadian_bond_market():
    """ Ontario statutory and optional holidays, plus Civic Holiday, Remembrance Day and Truth and
        Reconciliation; the market trades on Easter Monday """
    cagov = make_calendar("CAGOV")
    for hol in (d(2024, 2, 19), d(2024, 3, 29), d(2024, 8, 5), d(2024, 9, 30), d(2024, 11, 11), d(2024, 12, 26)):
        assert cagov.is_holiday(hol)
    assert not cagov.is_holiday(d(2024, 4, 1))  # Easter Monday


def test_make_calendar_mcal_aliases():
    usgov = make_calendar("USGOV")  # SIFMA
    assert usgov.name == "USGOV"
    assert usgov.is_holiday(d(2024, 10, 14))  # Columbus Day: bond market closed
    jpgov = make_calendar("JPGOV")  # JPX
    assert jpgov.name == "JPGOV" and jpgov.is_holiday(d(2025, 1, 2)) and jpgov.is_holiday(d(2025, 1, 3))


def test_list_mcal_calendars():
    names = list_mcal_calendars()
    assert "NYSE" in names and "SIFMAUS" in names


def test_make_schedule_helper():
    sched = make_schedule("WE", d(2024, 1, 15), d(2024, 7, 15), "3M", convert_to_datetime=True)
    assert sched == [dt.datetime(2024, 1, 15), dt.datetime(2024, 4, 15), dt.datetime(2024, 7, 15)]


def test_to_datetime():
    assert to_datetime(d(2024, 1, 15)) == dt.datetime(2024, 1, 15)
    assert to_datetime([d(2024, 1, 15), d(2024, 2, 1)]) == [dt.datetime(2024, 1, 15), dt.datetime(2024, 2, 1)]


@pytest.mark.parametrize("name", ["USGOV", "EUR", "USD,GBP"])
def test_holidays_array_matches_is_business_day(name):
    cal = cdr.make_calendar(name)
    days = np.arange('2000-01-01', '2031-01-01', dtype='datetime64[D]')
    expected = [cal.is_business_day(d.astype(dt.date)) for d in days]
    np.testing.assert_array_equal(np.is_busday(days, holidays=cal.holidays_array()), expected)
