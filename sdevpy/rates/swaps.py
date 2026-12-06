import datetime as dt
import numpy as np
from dataclasses import dataclass
from collections.abc import Callable
import numpy.typing as npt
from sdevpy.utilities import timegrids
from sdevpy.utilities.calendars import BDC, Calendar, make_calendar
from sdevpy.utilities.schedules import SwapScheduler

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


def float_schedule(base_date: dt.datetime, expiry: str, tenor: str, cdr_ccy: str,
                   fix_freq: str, fix_dc: str, flt_freq: str, flt_dc: str,
                   index_dc: str=None, bdc: BDC=BDC.MF, spot_lag: int=0,
                   stub: str="short_front", calendar: Calendar=None) -> FloatSchedule:
    """ Build a swap schedule once on base_date and convert it to model times,
        using the same time measure as the curves """
    cal = calendar or make_calendar(cdr_ccy)
    fix_dc = parse_daycount(fix_dc)
    flt_dc = parse_daycount(flt_dc)
    index_dc = parse_daycount(index_dc) if index_dc is not None else flt_dc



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
