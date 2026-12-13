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


FLOAT_CACHE_MODES = ('exact', 'shifted', 'vectorized', 'vectorized_or_shifted')


def _float_cache_mode(kwargs: dict) -> str:
    """ float_cache kwarg, default 'vectorized_or_shifted' """
    mode = kwargs.get('float_cache', 'vectorized_or_shifted')
    if mode not in FLOAT_CACHE_MODES:
        raise ValueError(f"Unknown float_cache '{mode}', expected one of {FLOAT_CACHE_MODES}")
    return mode


def swap_series(calib_repo, conv_ids: list[str], expiries: list[str], tenors: list[str],
                start_date: dt.datetime, end_date: dt.datetime|str|None, **kwargs) -> pd.DataFrame:
    """ Fetch par forward rate time series for several instruments
        Args:
            - conv_ids, expiries, tenors: same length, one series per tuple (conv_id, expiry, tenor)
            - start_date: datetime, None to start from earliest available
            - end_date: datetime, 'live' or None to end today. If it is the live trading day during a live
                        session, the last row is replaced with the live implied quotes
            - float_cache: how swap schedules are built, one of
                - 'exact': one schedule per date and series, priced curve by curve (slow reference)
                - 'shifted': one schedule per series on the first date, reused on every date, priced
                             on all curves at once. Fast but approximate: weekday/holiday rolls of the first date
                - 'vectorized': exact schedules for all dates at once, priced on all curves at once. Regular
                                swaps only (Y/M tenors and frequencies), NotImplementedError otherwise
                - 'vectorized_or_shifted' (default): 'vectorized', falling back to 'shifted' for the series
                                                     whose swap cannot be vectorized
            - keep_missing: if True, keep dates where some series are missing (outer join), else only dates
                            common to all series (inner join)
            - live_curves: {curve_id: curve} calibrated on the live session, required when the end date is live.
        Returns a DataFrame with a 'Date' column and one column per series, named conv_id^expiry + x + tenor.
        Each cuve is loaded once and shared by all series that depend on it. """
    float_cache = _float_cache_mode(kwargs)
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
        # # Series ID
        # series_id = swap_series_id(conv_id, expiry, tenor)
        # print(series_id)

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
        mode = float_cache
        if mode in ('vectorized', 'vectorized_or_shifted'):
            try:
                scheds = swaps.float_schedules(dates, expiry, tenor, **sched_args)
            except NotImplementedError:
                if mode == 'vectorized':
                    raise
                mode = 'shifted'  # Swap structure not supported by the vectorized schedules
            else:
                rates = swaps.par_rates_vectorized(stack, stack, scheds)

        if mode == 'shifted':
            sched = swaps.float_schedule(dates[0], expiry, tenor, **sched_args)
            rates = swaps.par_rates_stacked(stack, stack, sched)
        elif mode == 'exact':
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
    import time
    from pathlib import Path
    from zoneinfo import ZoneInfo
    from sdevpy.calibration.repository import CalibrationDataRepository
    from sdevpy.calibration.filesource import CalibrationDataFileSource
    from sdevpy.calibration.rates.yieldcurve import InterpolatedYieldCurve
    from sdevpy.utilities import timegrids

    # Toy history: 20Y of daily curves, generated by examples/calibration/ex_toycurvedata.py
    calib_repo = CalibrationDataRepository(CalibrationDataFileSource(root=Path.home() / "sdevpy" / "timeseries"))
    curve_id = 'USD.SOFR.1D'
    start_date = dt.datetime(2005, 12, 19)
    test_id = 'runtime_and_accuracy'  # one_call, runtime_and_accuracy

    # Instruments: spot and forward-starting SOFR swaps
    spot_tenors = ['1Y', '2Y', '5Y', '10Y', '30Y']
    fwd_pairs = [('1Y', '1Y'), ('2Y', '3Y'), ('5Y', '5Y'), ('10Y', '10Y'), ('10Y', '20Y')]
    expiries = [''] * len(spot_tenors) + [e for e, _ in fwd_pairs]
    tenors = spot_tenors + [t for _, t in fwd_pairs]
    conv_ids = ['USD.SOFR.1D.SWAP'] * len(tenors)

    # Live: Mon 22-Dec-2025 11:00 New York. History ends Fri 19-Dec EOD, the live curve is that EOD curve
    # re-dated to the live date with a +3bp parallel move in zero rates
    now = dt.datetime(2025, 12, 22, 11, 0, tzinfo=ZoneInfo('America/New_York'))
    live_date, shift = dt.datetime(2025, 12, 22), 0.0003
    eod = calib_repo[dt.datetime(2025, 12, 19)].get_yieldcurve(curve_id)
    t = np.asarray(timegrids.model_time(eod.valdate, eod.dates))
    live_curve = InterpolatedYieldCurve(name=curve_id, valdate=live_date, interp_var=eod.interp_var_str,
                                        interp_type=eod.interp_type)
    live_curve.set_data([d + (live_date - eod.valdate) for d in eod.dates], np.asarray(eod.dfs) * np.exp(-shift * t))

    #### Run tests ####################################################################################################
    if test_id == 'one_call':
        #### 1 call ###################################################################################################
        df = swap_series(calib_repo, conv_ids, expiries, tenors, start_date, 'live', now=now,
                        live_curves={curve_id: live_curve})
        pd.set_option('display.width', 250)
        pd.set_option('display.max_columns', 12)
        print(df)
    elif test_id == 'runtime_and_accuracy':
        #### Speed measurement #########################################################################################
        # The first load reads the files; the repository then caches the datasets, so the swap_series
        # timings below measure pricing (plus cached lookups)
        def best_time(fn, n_runs):
            """ Best wall time over n_runs, and the last result """
            times = []
            for _ in range(n_runs):
                timer = time.perf_counter()
                out = fn()
                times.append(time.perf_counter() - timer)
            return min(times), out

        def run(float_cache):
            return swap_series(calib_repo, conv_ids, expiries, tenors, start_date, 'live', now=now,
                               live_curves={curve_id: live_curve}, float_cache=float_cache)

        t_load, available = best_time(lambda: calib_repo.get_available_curves([curve_id], start_date, live_date), 1)
        t_stack, _ = best_time(lambda: CurveStack([c[curve_id] for c in available.values()]), 5)
        n_runs = {'shifted': 5, 'vectorized': 5, 'vectorized_or_shifted': 5, 'exact': 2}
        results = {mode: best_time(lambda m=mode: run(m), n_runs[mode]) for mode in FLOAT_CACHE_MODES}
        df_exact = results['exact'][1]

        n_points = len(df_exact) * len(tenors)
        print(f"{len(tenors)} series x {len(df_exact)} dates = {n_points} par rates")
        print(f"Load curves (cold, {len(available)} files): {t_load:.3f}s")
        print(f"Build CurveStack: {t_stack * 1e3:.1f}ms")
        for mode, (secs, _) in results.items():
            print(f"float_cache={mode:21s}: {secs:.3f}s, {secs / n_points * 1e6:6.2f}us per par rate, "
                  f"{results['exact'][0] / secs:5.0f}x faster than exact")

        # Accuracy against the exact path (each date priced on its own schedule). Rates are in %, so x100 = bp
        for mode in ('shifted', 'vectorized', 'vectorized_or_shifted'):
            diff_bp = (results[mode][1].set_index('Date') - df_exact.set_index('Date')) * 100.0
            stats = pd.DataFrame({'max_abs_bp': diff_bp.abs().max(), 'date_of_max': diff_bp.abs().idxmax().dt.date,
                                  'rms_bp': np.sqrt((diff_bp**2).mean()), 'mean_bp': diff_bp.mean(),
                                  'pct_above_0.1bp': (diff_bp.abs() > 0.1).mean() * 100.0})
            stats.index = [c.split('^')[1] for c in stats.index]
            print(f"\nfloat_cache={mode} vs exact (bp)")
            fmt = '{:.4f}' if mode == 'shifted' else '{:.2e}'
            print(stats.to_string(float_format=fmt.format))
            print(f"First date max |diff|: {diff_bp.iloc[0].abs().max():.2e}bp, "
                  f"live row max |diff|: {diff_bp.iloc[-1].abs().max():.2e}bp")
    else:
        raise ValueError(f"Unknown test ID: {test_id}")
