import numpy as np
import pandas as pd
import datetime as dt
from sdevpy.conventions.repository import convention_repository
from sdevpy.utilities import calendars
from sdevpy.utilities import sessions as ssn
from sdevpy.calibration.rates.curvestack import CurveStack
from sdevpy.rates import swaps


def swap_series_id(conv_id: str, expiry: str, tenor: str) -> str:
    """ Construct swap series ID from convention, expiry and tenor """
    series_id = conv_id + "^"
    if expiry is not None and expiry != "":
        series_id += expiry + "x"

    series_id += tenor
    return series_id


def swap_series(calib_repo, conv_ids: list[str], expiries: list[str], tenors: list[str],
                start_date: dt.datetime, end_date: dt.datetime|str|None, **kwargs) -> pd.DataFrame:
    """ Fetch par forward rate time series for several instruments
        Args:
            - conv_ids, expiries, tenors: same length, one series per tuple (conv_id, expiry, tenor)
            - start_date: datetime, None to start from earliest available
            - end_date: datetime, 'live' or None to end today. If it is the live trading day during a live
                        session, the last row is replaced with the live implied quotes
            - use_float_cache: price on a schedule built once per series (default True)
            - keep_missing: if True, keep dates where some series are missing (outer join), else only dates
                            common to all series (inner join)
            - live_curves: {curve_id: curve} calibrated on the live session, required when the end date is live.
        Returns a DataFrame with a 'Date' column and one column per series, named conv_id^expiry + x + tenor.
        Each cuve is loaded once and shared by all series that depend on it. """
    use_float_cache = kwargs.get('use_float_cache', True)
    keep_missing = kwargs.get('keep_missing', False)
    scaler = 100.0 # ToDo
    conv_repo = convention_repository()

    # Live end date: None, 'live' or today's trading day while in a live session
    center = kwargs.get('center', None)
    end_day, is_live = ssn.resolve_date_input(end_date, center=center, now=kwargs.get('now', None))
    live_date = calendars.to_datetime(end_day)
    end_is_live = is_live and (end_date is None or end_date == 'live'
                               or pd.Timestamp(end_date).normalize() == pd.Timestamp(live_date))

    curves_by_id, columns, live_specs = {}, {}, {}
    for conv_id, expiry, tenor in zip(conv_ids, expiries, tenors, strict=True):
        # Series ID
        series_id = swap_series_id(conv_id, expiry, tenor)
        print(series_id)

        # Instrument details
        conv = conv_repo.swap(conv_id)
        index_id = conv.float_index
        fx, fl = conv.fixed_leg, conv.float_leg
        sched_args = dict(cdr_ccy=conv.spot_calendar or fx.calendar, fix_freq=fx.frequency, fix_dc=fx.daycount,
                          flt_freq=fl.frequency, flt_dc=fl.daycount, index_dc=conv_repo.index(index_id).daycount,
                          bdc=fx.bdc, spot_lag=conv.spot_lag)

        # Curves
        curve_id = index_id
        if curve_id not in curves_by_id:
            available = calib_repo.get_available_curves([curve_id], start_date=start_date, end_date=live_date)
            if not available:
                raise ValueError(f"Curve {curve_id} not found between {start_date} and {end_date}")

            # Load curves
            curve_list = [c[curve_id] for c in available.values()]
            curves_by_id[curve_id] = (list(available), curve_list, CurveStack(curve_list))

        dates, curves, stack = curves_by_id[curve_id]

        # Calculate rates
        if use_float_cache:
            sched = swaps.float_schedule(dates[0], expiry, tenor, **sched_args)
            rates = swaps.par_rates_stacked(stack, stack, sched)
        else:
            rates = [swaps.par_rate_unstacked(date, curve, curve, expiry, tenor, **sched_args)
                     for date, curve in zip(dates, curves, strict=True)]

        # Record specs
        name = swap_series_id(conv_id, expiry, tenor)
        columns[name] = pd.Series(np.asarray(rates) * scaler, index=dates)
        live_specs[name] = (curve_id, expiry, tenor, sched_args)

    # Join over series
    df = pd.concat(columns, axis=1, join='outer' if keep_missing else 'inner')

    # Replace last one by live if end = live
    if end_is_live:
        live_curves = kwargs.get('live_curves', None)
        if live_curves is None:
            raise ValueError(f"End date {live_date:%d-%b-%Y} is live: pass live_curves={{curve_id: curve}}")
        live_row = {name: swaps.par_rate_unstacked(live_date, live_curves[cid], live_curves[cid], expiry, tenor,
                                                   **args) * scaler
                    for name, (cid, expiry, tenor, args) in live_specs.items()}
        df.loc[pd.Timestamp(live_date)] = pd.Series(live_row)
        df = df.sort_index()

    return df.rename_axis('Date').reset_index()


if __name__ == "__main__":
    from sdevpy.pricingcontext import default_calibration_repository

    calib_repo = default_calibration_repository()
    conv_ids = ['USD.SOFR.1D.SWAP', 'USD.SOFR.1D.SWAP']
    expiries = ['', '1Y']
    tenors = ['5Y', '5Y']
    start_date = dt.datetime(2025, 12, 15)
    end_date = None

    df = swap_series(calib_repo, conv_ids, expiries, tenors, start_date, end_date)
    print(df)
