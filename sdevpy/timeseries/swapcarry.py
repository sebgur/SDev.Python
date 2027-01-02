""" Carry and roll-down of swaps through time, in rate terms, from the par rates of the aged instruments.

    A swap with expiry E and tenor T (start E, end E + T from today), received over a horizon h, on each date's
    curves. After h, the swap left runs from max(E, h) to E + T (seen from today), a tenor R = E + T - max(E, h):
    * Carry = S(max(E, h), R) - S(E, T): the forward of the swap left above today's rate. For a spot swap, the
      fixed-minus-floating accrual over h in rate terms. Zero for a forward starting at or after h.
    * Roll = S(E, T) - S(max(E - h, 0), R): the rate rolls down the unchanged curve. For a spot swap,
      S(0, T) - S(0, T - h).
    * Carry+Roll = S(max(E, h), R) - S(max(E - h, 0), R): the receiver's gain in bp if the curve is unchanged.
    In bp over the horizon, for a receiver of fixed (payer: minus), so P&L ~ DV01 x bp. Funding of the upfront
    and convexity are ignored. Linear combinations (spreads, butterflies) carry the same combination of the legs'
    carries: use combine_series on the outputs. As the legs are receivers, the combined carry is that of the position
    that gains when the combination's level falls: a rich level (z > 0) with a positive carry point the same way.
    Expiries, tenors and horizon are Y/M tenors. The aged tenors are generally not a multiple of the fixed frequency
    (e.g. 9Y9M): the vectorized schedules cannot price them, and 'shifted' errors are large compared with carry
    (up to 0.4bp on a 10Y over 3M, for a carry of 2.5bp). So float_cache defaults to 'exact' here, about 0.8s per
    swap over 20 years of daily curves.
"""
import pandas as pd
from sdevpy.utilities import dates as dts
from sdevpy.timeseries import swaptimeseries as swapts

CARRY_OUTPUTS = ('Rate', 'Carry', 'Roll', 'Carry+Roll')


def tenor_months(tenor: str) -> int:
    """ Number of months of a Y/M tenor, 0 for '' (spot). Raises for W/D or negative tenors """
    if not tenor:
        return 0
    p = dts.period(tenor)
    if p.days or p.years < 0 or p.months < 0:
        raise ValueError(f"Expected a positive Y/M tenor, got '{tenor}'")
    return 12 * p.years + p.months


def months_tenor(months: int) -> str:
    """ Y/M tenor of a number of months, '' for 0: 117 -> '9Y9M', 24 -> '2Y', 3 -> '3M' """
    if months < 0:
        raise ValueError(f"Expected a number of months >= 0, got {months}")
    years, months = divmod(months, 12)
    return (f"{years}Y" if years else "") + (f"{months}M" if months else "")


def aged_instruments(expiry: str, tenor: str, horizon: str) -> tuple[tuple[str, str], tuple[str, str]]:
    """ (expiry, tenor) of the swap left after the horizon: seen from today (its forward, for carry) and seen from
        the horizon date on today's curve (for roll). See the module docstring """
    e, t, h = tenor_months(expiry), tenor_months(tenor), tenor_months(horizon)
    if h <= 0 or h >= e + t:
        raise ValueError(f"Horizon '{horizon}' must be > 0 and end before the swap's maturity ({expiry}x{tenor})")
    remaining = months_tenor(e + t - max(e, h))
    return (months_tenor(max(e, h)), remaining), (months_tenor(max(e - h, 0)), remaining)


def carry_roll_series(calib_repo, conv_ids: list[str], expiries: list[str], tenors: list[str], horizon: str,
                      start_date, end_date, **kwargs) -> dict[str, pd.DataFrame]:
    """ Rate (%), Carry, Roll and Carry+Roll (bp over the horizon, receiver) of each swap through time.
        Same inputs as swap_series, plus horizon (e.g. '3M'). kwargs are passed to swap_series (keep_missing,
        disc_curves, live_curves, now...), float_cache defaults to 'exact' (see the module docstring).
        All the instruments are priced in one swap_series call.
        Returns {output: DataFrame indexed by Date, one column per swap named as in swap_series} """
    specs = []
    for conv_id, expiry, tenor in zip(conv_ids, expiries, tenors, strict=True):
        fwd, static = aged_instruments(expiry, tenor, horizon)
        specs.append((conv_id, (expiry, tenor), fwd, static))

    instruments = list(dict.fromkeys((conv_id, *inst) for conv_id, *insts in specs for inst in insts))
    df = swapts.swap_series(calib_repo, [i[0] for i in instruments], [i[1] for i in instruments],
                            [i[2] for i in instruments], start_date, end_date,
                            **({'float_cache': 'exact'} | kwargs)).set_index('Date')
    names = [swapts.swap_series_id(conv_id, *now) for conv_id, now, _, _ in specs]

    def rates(k: int) -> pd.DataFrame:
        """ Par rates (%) of instrument k of each spec: 1 now, 2 the swap left seen from today, 3 from the horizon """
        return pd.DataFrame({name: df[swapts.swap_series_id(spec[0], *spec[k])]
                             for name, spec in zip(names, specs, strict=True)})

    rate, left_fwd, left_static = rates(1), rates(2), rates(3)
    return {'Rate': rate, 'Carry': 100.0 * (left_fwd - rate), 'Roll': 100.0 * (rate - left_static),
            'Carry+Roll': 100.0 * (left_fwd - left_static)}
