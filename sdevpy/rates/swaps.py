import datetime as dt
import numpy as np
from dataclasses import dataclass
from collections.abc import Callable
import numpy.typing as npt
from sdevpy.utilities import timegrids
from sdevpy.utilities.calendars import BDC, Calendar, make_calendar
from sdevpy.utilities.schedules import SwapScheduler
from sdevpy.utilities.daycounts import to_daycount, period_yearfraction
from sdevpy.utilities import dates as dts


DiscountFunction = Callable[[npt.NDArray[np.float64]], npt.NDArray[np.float64]]


@dataclass(frozen=True)
class SwapTimes:
    """ Float64 version of swap time information necessary for pricing """
    fixed_pay: npt.NDArray[np.float64]
    fixed_alpha: npt.NDArray[np.float64]
    float_start: npt.NDArray[np.float64]
    float_end: npt.NDArray[np.float64]
    float_pay: npt.NDArray[np.float64]


def swap_times(swap: SwapScheduler, valdate: dt.datetime) -> SwapTimes:
    fx, fl = swap.fixed, swap.floating
    return SwapTimes(timegrids.model_time(valdate, fx.payment), fx.accrual_fraction,
                     timegrids.model_time(valdate, fl.adj_start), timegrids.model_time(valdate, fl.adj_end),
                     timegrids.model_time(valdate, fl.payment))


def _as_datetime(date: dt.date|dt.datetime) -> dt.datetime:
    """ Convert input date to datetime, and if datetime, pass-through """
    return date if isinstance(date, dt.datetime) else dts.to_datetime(date)


def swap_unadjusted_dates(valdate: dt.datetime, expiry: str, tenor: str, cal: Calendar,
                          spot_lag: int=0) -> tuple[dt.datetime, dt.datetime]:
    """ Unadjusted start and end dates """
    spot = cal.add_business_days(valdate, spot_lag) if spot_lag else valdate
    start = dts.advance(spot, expiry) if expiry else spot
    end = dts.advance(start, tenor)
    return _as_datetime(start), _as_datetime(end)


def annuity(st: SwapTimes, df_disc: DiscountFunction) -> float:
    """ PV of the fixed leg per unit of fixed rate """
    return float(np.sum(st.fixed_alpha * df_disc(st.fixed_pay)))


def float_leg_pv(st: SwapTimes, df_disc: DiscountFunction, df_proj: DiscountFunction | None = None) -> float:
    """ PV of the floating leg, forwards projected on df_proj (default: df_disc). Coupon of period j is
        alpha_j * F_j = P(start_j) / P(end_j) - 1, so the accrual fraction cancels out """
    df_proj = df_disc if df_proj is None else df_proj
    coupons = df_proj(st.float_start) / df_proj(st.float_end) - 1.0
    return float(np.sum(coupons * df_disc(st.float_pay)))


def par_rate(st: SwapTimes, df_disc: DiscountFunction, df_proj: DiscountFunction | None = None) -> float:
    """ Fixed rate that makes the swap worth zero """
    return float_leg_pv(st, df_disc, df_proj) / annuity(st, df_disc)


@dataclass(frozen=True)
class FloatSchedule:
    """ Swap schedule expressed as model times and accruals. Built once, then resused for any
        curve whose valdate plays the role of the base date. """
    fix_pay_t: np.ndarray  # fixed leg payment times
    fix_acc: np.ndarray  # fixed leg accruals
    flt_start_t: np.ndarray  # float leg accrual starts
    flt_end_t: np.ndarray  # float leg accrual ends
    flt_acc: np.ndarray  # float leg accruals
    index_acc: np.ndarray  # index accruals
    unique_t: np.ndarray  # sorted unique times across both legs (ToDo: check for keta-ochi)
    i_fix_pay: np.ndarray  # index of each fixed payment time in unique_t
    i_flt_start: np.ndarray  # index of each float start time in unique_t
    i_flt_end: np.ndarray  # index of each float end time in unique_t


def float_schedule(valdate: dt.datetime, expiry: str, tenor: str, cdr_ccy: str,
                   fix_freq: str, fix_dc: str, flt_freq: str, flt_dc: str,
                   index_dc: str=None, bdc: BDC=BDC.MF, spot_lag: int=0,
                   stub: str="short_front", calendar: Calendar=None) -> FloatSchedule:
    """ Build a swap schedule once on base_date and convert it to model times,
        using the same time measure as the curves """
    cal = calendar or make_calendar(cdr_ccy)
    fix_dc = to_daycount(fix_dc)
    flt_dc = to_daycount(flt_dc)
    index_dc = to_daycount(index_dc) if index_dc is not None else flt_dc

    start, end = swap_unadjusted_dates(valdate, expiry, tenor, cal, spot_lag)
    fix_periods = [p for p in cal.make_periods(start, end, fix_freq, convention=bdc, stub=stub)
                   if p.adj_end > p.adj_start]
    flt_periods = [p for p in cal.make_periods(start, end, flt_freq, convention=bdc, stub=stub)
                   if p.adj_end > p.adj_start]

    def times(ds):
        return np.asarray(timegrids.model_time(valdate, [_as_datetime(d) for d in ds]), dtype=float)

    # Unique dates: to avoid calculating the discount factors a second time on the start of the next period
    fix_pay_t = times([p.adj_end for p in fix_periods])
    flt_start_t = times([p.adj_start for p in flt_periods])
    flt_end_t = times([p.adj_end for p in flt_periods])
    unique_t, inv = np.unique(np.concatenate([fix_pay_t, flt_start_t, flt_end_t]), return_inverse=True)
    n_fix, n_flt = len(fix_pay_t), len(flt_start_t)

    return FloatSchedule(fix_pay_t=fix_pay_t, fix_acc=np.array([period_yearfraction(p, fix_dc) for p in fix_periods]),
                         flt_start_t=flt_start_t, flt_end_t=flt_end_t,
                         flt_acc=np.array([period_yearfraction(p, flt_dc) for p in flt_periods]),
                         index_acc=np.array([period_yearfraction(p, index_dc) for p in flt_periods]),
                         unique_t=unique_t, i_fix_pay=inv[:n_fix], i_flt_start=inv[n_fix:n_fix + n_flt],
                         i_flt_end=inv[n_fix + n_flt:])


def _par_rates(ps: np.ndarray, pf: np.ndarray, sched: FloatSchedule) -> np.ndarray:
    """ Par rates from discount (ps) and projection (pf) factors on sched.unique_t, shape (..., n_times) """
    fwds = (pf[..., sched.i_flt_start] / pf[..., sched.i_flt_end] - 1.0) / sched.index_acc
    float_pv = (ps[..., sched.i_flt_end] * fwds) @ sched.flt_acc
    fix_annuity = ps[..., sched.i_fix_pay] @ sched.fix_acc
    return float_pv / fix_annuity


def par_rate_unstacked(valdate: dt.datetime, disc_curve, fwd_curve, expiry: str, tenor: str,
                       cdr_ccy: str, fix_freq: str, fix_dc: str, flt_freq: str, flt_dc: str, index_dc: str=None,
                       bdc: BDC=BDC.MF, spot_lag: int=0, stub: str="short_front", calendar: Calendar=None) -> float:
    """ Par rate calculation without stacking """
    sched = float_schedule(valdate, expiry, tenor, cdr_ccy, fix_freq, fix_dc, flt_freq, flt_dc, index_dc=index_dc,
                           bdc=bdc, spot_lag=spot_lag, stub=stub, calendar=calendar)
    pf = np.asarray(fwd_curve.discount_float(sched.unique_t), dtype=float)
    ps = pf if disc_curve is fwd_curve else np.asarray(disc_curve.discount_float(sched.unique_t), dtype=float)
    return float(_par_rates(ps, pf, sched))


def par_rates_stacked(disc_stack, fwd_stack, sched: FloatSchedule) -> np.ndarray:
    """ Par rates on a pre-built FloatSchedule for every curve of the stacks """
    pf = fwd_stack.discount_float(sched.unique_t)  # (n_curves, n_times)
    ps = pf if disc_stack is fwd_stack else disc_stack.discount_float(sched.unique_t)
    return _par_rates(ps, pf, sched)
    # fwds = (pf[:, sched.i_flt_start] / pf[:, sched.i_flt_end] - 1.0) / sched.index_acc
    # float_pv = (ps[:, sched.i_flt_end] * fwds) @ sched.flt_acc
    # fix_annuity = ps[:, sched.i_fix_pay] @ sched.fix_acc
    # return float_pv / fix_annuity


if __name__ == "__main__":
    from sdevpy.calibration.rates import yieldcurve as ycrv
    from sdevpy.utilities.daycounts import DayCount
    from sdevpy.utilities.schedules import LegConvention, SwapConvention, make_spot_swap_scheduler

    # Curve: linear zero rates
    valdate = dt.datetime(2026, 10, 23)
    zdates = [dt.datetime(2027, 10, 23), dt.datetime(2031, 10, 23), dt.datetime(2036, 10, 23),
              dt.datetime(2056, 10, 23)]
    zrs = np.array([0.035, 0.037, 0.040, 0.042])
    curve = ycrv.InterpolatedYieldCurve(valdate=valdate, interp_var='zerorate', interp_type='linear')
    curve.set_data(zdates, np.exp(-zrs * timegrids.model_time(valdate, zdates)))

    # USD SOFR OIS: annual ACT/360 both legs, payment 2 business days after period end
    sofr = LegConvention('1Y', DayCount.ACT360, 'USD', pay_lag=2)
    usd_ois = SwapConvention(sofr, sofr)

    # Cash flow dates of a 3Y swap
    swap = make_spot_swap_scheduler(valdate, '3Y', usd_ois)
    print(f"3Y SOFR swap: start {swap.start}, maturity {swap.maturity}")
    for s, e, p, a in zip(swap.fixed.adj_start, swap.fixed.adj_end, swap.fixed.payment,
                          swap.fixed.accrual_fraction, strict=True):
        print(f"  {s} -> {e}  pay {p}  alpha {a:.6f}")

    # Par rates
    for tenor in ('1Y', '2Y', '5Y', '10Y', '30Y'):
        st = swap_times(make_spot_swap_scheduler(valdate, tenor, usd_ois), valdate)
        print(f"{tenor:>4} par rate: {par_rate(st, curve.discount_float):.4%}")

    # Dual curve: EUR 6M swap, forwards projected on a curve 20bp above the discount curve
    eur_6m = SwapConvention(LegConvention('1Y', DayCount.D30_360, 'EUR'),
                            LegConvention('6M', DayCount.ACT360, 'EUR', fixing_lag=2))
    st = swap_times(make_spot_swap_scheduler(valdate, '10Y', eur_6m), valdate)
    df_proj = lambda t: curve.discount_float(t) * np.exp(-0.002 * t)
    print(f"EUR 10Y par rate: single curve {par_rate(st, curve.discount_float):.4%}, "
          f"dual curve {par_rate(st, curve.discount_float, df_proj):.4%}")
