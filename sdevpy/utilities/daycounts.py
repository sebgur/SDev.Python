import datetime as dt
from enum import Enum
import numpy as np
import numpy.typing as npt
from sdevpy.utilities.calendars import Period


# Act/365 vs Act/365 Fixed
#   * in modern times (post 2006), Act/365 and Act/365 Fixed are the same. Always divide by 365, even on leap years,
#     so on leap years the yearfrac is 366 / 365
#   * in the past (until 2006), Act/365 was a synonym of Act/Act (ISDA)


class DayCount(Enum):
    ACT360 = "ACT/360"
    ACT365F = "ACT/365F"
    D30_360 = "30/360"
    D30E_360 = "30E/360"
    D30_360_EOM = "30/360 EOM"  # SIFMA (SIA) 30/360 for month-end bonds: last day of February counts as the 30th
    ACTACT_ICMA = "ACT/ACT ICMA"
    ACTACT_ISDA = "ACT/ACT ISDA"
    ACT365_NL = "NL/365" # actual days with Feb 29 not counted / 365 (JGB accrued and simple yield)
    ACT365_CANADIAN = "ACT/365 Canadian bond"  # needs the coupon period: act365_canadian()


DAYCOUNT_ALIASES = {
    "ACT/360": DayCount.ACT360,
    "ACT/365": DayCount.ACT365F, "ACT/365F": DayCount.ACT365F,  # Modern usage, for pre-2006 Act/365 use Act/Act (ISDA)
    "30/360": DayCount.D30_360, "30/360EOM": DayCount.D30_360_EOM,
    "30E/360": DayCount.D30E_360,
    "ACT/ACT": DayCount.ACTACT_ISDA, "ACT/ACTISDA": DayCount.ACTACT_ISDA,
    "ACT/ACTICMA": DayCount.ACTACT_ICMA
}


def to_daycount(dc_str: str|DayCount) -> DayCount:
    """ Convert string to DayCount, DayCount passes through """
    if isinstance(dc_str, DayCount):
        return dc_str
    alias = dc_str.strip().upper().replace(" ", "")
    if alias not in DAYCOUNT_ALIASES:
        raise ValueError(f"Unknown daycount string: {dc_str}")
    return DAYCOUNT_ALIASES[alias]


def yearfraction(start: dt.date, end: dt.date, convention: DayCount) -> float|npt.NDArray[np.float64]:
    """ Year fraction between two dates, or two broadcastable arrays/lists of dates, under the given
        day-count convention.
        ACT360, ACT365F, ACT365_NL: fully vectorized via numpy datetime64 arithmetic.
        D30_360 and D30E_360: scalar-only. These index day/month/year components per date rather than
                              a single elapsed day count, so vectorizing them is separate work. """
    if convention in (DayCount.ACT360, DayCount.ACT365F):
        days = (np.asarray(end, dtype='datetime64[D]')
                - np.asarray(start, dtype='datetime64[D]')).astype(np.float64)
        denom = 360.0 if convention == DayCount.ACT360 else 365.0
        result = days / denom
        return float(result) if result.ndim == 0 else result

    if convention == DayCount.ACT365_NL:
        result = _nl_days(start, end) / 365.0
        return float(result) if result.ndim == 0 else result

    if convention == DayCount.ACTACT_ISDA:
        s, e = np.asarray(start, dtype='datetime64[D]'), np.asarray(end, dtype='datetime64[D]')
        result = _isda_time(e) - _isda_time(s)
        return float(result) if result.ndim == 0 else result

    if convention == DayCount.D30_360:
        return _30_360(start, end)

    if convention == DayCount.D30_360_EOM:
        return _30_360_eom(start, end)

    if convention == DayCount.D30E_360:
        return _30e_360(start, end)

    if convention in (DayCount.ACTACT_ICMA, DayCount.ACT365_CANADIAN):
        raise ValueError(f"{convention.value} needs a coupon schedule")

    raise ValueError(f"Unsupported day count: {convention}")


def icma_yearfraction(start: dt.date, end: dt.date, quasi_dates: list[dt.date], frequency: int) -> float:
    """ ACT/ACT ICMA (ICMA Rule 251). quasi_dates are the regular (quasi-)coupon dates covering [start, end].
        Sum over quasi-coupon periods (q0, q1) of the days of [start, end] inside (q0, q1), divided by
        frequency * days in (q0, q1). A full regular period gives exactly 1/frequency. """
    total = 0.0
    for q0, q1 in zip(quasi_dates[:-1], quasi_dates[1:], strict=True):
        overlap = (min(end, q1) - max(start, q0)).days
        if overlap > 0:
            total += overlap / (frequency * (q1 - q0).days)
    return total


def act365_canadian(start: dt.date, end: dt.date, quasi_dates: list[dt.date], frequency: int) -> float:
    """ Actual/365 (Canadian bond) fraction of [start, end] (IIAC, Canadian Conventions in Fixed Income Markets,
        2.2.2, 4.5, 6). Per quasi-coupon period (q0, q1) overlapping it by d days: d/365 while d < 365/f, else
        1/f - (days in (q0, q1) - d)/365. A full quasi-coupon period counts exactly 1/f """
    total = 0.0
    for q0, q1 in zip(quasi_dates[:-1], quasi_dates[1:], strict=True):
        s, e = max(start, q0), min(end, q1)
        days = (e - s).days
        if days <= 0:
            continue
        if (s, e) == (q0, q1):
            total += 1.0 / frequency
        elif days * frequency < 365:
            total += days / 365.0
        else:
            total += 1.0 / frequency - ((q1 - q0).days - days) / 365.0
    return total


def _nl_days(start, end) -> npt.NDArray[np.float64]:
    """ Actual days in (start, end], Feb 29 not counted """
    s, e = np.asarray(start, dtype='datetime64[D]'), np.asarray(end, dtype='datetime64[D]')
    return (e - s).astype(np.float64) - (_leap_days_through(e) - _leap_days_through(s))


def _isda_time(d: npt.NDArray[np.datetime64]) -> npt.NDArray[np.float64]:
    """ Decimal year for ACT/ACT ISDA: year + days since Jan 1 / days in that year """
    y = d.astype('datetime64[Y]')
    y0 = y.astype('datetime64[D]')
    n = ((y + np.timedelta64(1, 'Y')).astype('datetime64[D]') - y0).astype(np.float64)
    return y.astype(np.float64) + (d - y0).astype(np.float64) / n


def _leap_days_through(d: npt.NDArray[np.datetime64]) -> npt.NDArray[np.int64]:
    """ Number of Feb 29 on or before each date, counted from year 1 """
    y = d.astype('datetime64[Y]').astype(np.int64) + 1970
    p = y - 1
    leap = (y % 4 == 0) & ((y % 100 != 0) | (y % 400 == 0))
    doy = (d - d.astype('datetime64[Y]')).astype(np.int64)  # 0-based day of year, Feb 29 = 59
    return p // 4 - p // 100 + p // 400 + (leap & (doy >= 59))


def _30_360(start: dt.date, end: dt.date) -> float:
    """ US (NASD) 30/360 """
    d1, d2 = start.day, end.day
    if d1 == 31:
        d1 = 30
    if d2 == 31 and d1 == 30:
        d2 = 30
    return ((end.year - start.year) * 360 + (end.month - start.month) * 30 + (d2 - d1)) / 360


def _30e_360(start: dt.date, end: dt.date) -> float:
    """ 30E/360 (Eurobond) """
    d1 = min(start.day, 30)
    d2 = min(end.day, 30)
    return ((end.year - start.year) * 360 + (end.month - start.month) * 30 + (d2 - d1)) / 360


def _30_360_eom(start: dt.date, end: dt.date) -> float:
    """ SIFMA (SIA) 30/360 for month-end bonds: US 30/360, with the last day of February counted as the 30th """
    d1, d2 = start.day, end.day
    if _is_last_of_feb(start):
        if _is_last_of_feb(end):
            d2 = 30
        d1 = 30
    if d1 == 31:
        d1 = 30
    if d2 == 31 and d1 == 30:
        d2 = 30
    return ((end.year - start.year) * 360 + (end.month - start.month) * 30 + (d2 - d1)) / 360


def _is_last_of_feb(d: dt.date) -> bool:
    return d.month == 2 and (d + dt.timedelta(days=1)).month == 3


_USE_UNADJUSTED = {DayCount.D30_360, DayCount.D30E_360, DayCount.D30_360_EOM}


def period_yearfraction(period: Period, daycount: DayCount) -> float:
    """ yearfraction for a period """
    if daycount in _USE_UNADJUSTED:
        return yearfraction(period.unadj_start, period.unadj_end, daycount)
    return yearfraction(period.adj_start, period.adj_end, daycount)
