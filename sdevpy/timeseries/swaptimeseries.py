import numpy as np
import pandas as pd
import datetime as dt
from sdevpy.conventions.repository import convention_repository
from sdevpy.conventions.rateconventions import RFR_CURVES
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


def _discount_curve_id(conv_id: str, conv, disc_curves: dict[str, str]) -> str:
    """ Discount curve of a swap: disc_curves override by conv_id, else the RFR curve of its currency (cash CSA),
        else its own float index curve (single curve) """
    if conv_id in disc_curves:
        return disc_curves[conv_id]
    return RFR_CURVES.get(conv.currency, conv.float_index)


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
            - live_curves: {curve_id: curve} calibrated on the live session, for every discount and projection
                           curve of the series, required when the end date is live
            - disc_curves: {conv_id: curve_id} discount curve overrides. Default: RFR curve of the swap currency
                           (RFR_CURVES), else the float index curve (single curve)
        Returns a DataFrame with a 'Date' column and one column per series, named conv_id^expiry + x + tenor.
        Each series is discounted on its discount curve and projected on its float index curve, on the dates
        where both are available. Curves are loaded once per (discount, projection) pair and shared by all
        series that use the pair. """
    float_cache = _float_cache_mode(kwargs)
    keep_missing = kwargs.get('keep_missing', False)
    disc_overrides = kwargs.get('disc_curves', {})
    scaler = 100.0 # ToDo
    conv_repo = convention_repository()

    # Live end date: None, 'live' or today's trading day while in a live session
    center = kwargs.get('center', None)
    end_day, is_live = ssn.resolve_date_input(end_date, center=center, now=kwargs.get('now', None))
    live_date = calendars.to_datetime(end_day)
    end_is_live = is_live and (end_date is None or end_date == 'live'
                               or pd.Timestamp(end_date).normalize() == pd.Timestamp(live_date))

    curves_by_pair, columns, live_specs = {}, {}, {}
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

        # Curves: discount and projection, on the dates where both are available
        pair = (_discount_curve_id(conv_id, conv, disc_overrides), index_id)
        if pair not in curves_by_pair:
            ids = list(dict.fromkeys(pair))  # A single id when discount = projection
            available = calib_repo.get_available_curves(ids, start_date=start_date, end_date=live_date)
            if not available:
                raise ValueError(f"Curves {ids} not found between {start_date} and {end_date}")

            # Load curves. Single curve: the same list and stack serve both roles
            lists = {cid: [c[cid] for c in available.values()] for cid in ids}
            stacks = {cid: CurveStack(lists[cid]) for cid in ids}
            curves_by_pair[pair] = (list(available), *(lists[cid] for cid in pair), *(stacks[cid] for cid in pair))

        dates, disc_list, fwd_list, disc_stack, fwd_stack = curves_by_pair[pair]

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
                # rates = swaps.par_rates_vectorized(stack, stack, scheds)
                rates = swaps.par_rates_vectorized(disc_stack, fwd_stack, scheds)

        if mode == 'shifted':
            sched = swaps.float_schedule(dates[0], expiry, tenor, **sched_args)
            # rates = swaps.par_rates_stacked(stack, stack, sched)
            rates = swaps.par_rates_stacked(disc_stack, fwd_stack, sched)
        elif mode == 'exact':
            rates = [swaps.par_rate_unstacked(date, disc, fwd, expiry, tenor, **sched_args)
                     for date, disc, fwd in zip(dates, disc_list, fwd_list, strict=True)]

        # Record specs
        name = swap_series_id(conv_id, expiry, tenor)
        columns[name] = pd.Series(np.asarray(rates) * scaler, index=dates)
        live_specs[name] = (*pair, expiry, tenor, sched_args)

    # Join over series
    df = pd.concat(columns, axis=1, join='outer' if keep_missing else 'inner')

    # Replace last one by live if end = live
    if end_is_live:
        live_curves = kwargs.get('live_curves', None)
        if live_curves is None:
            raise ValueError(f"End date {live_date:%d-%b-%Y} is live: pass live_curves={{curve_id: curve}}")
        missing = {cid for disc_id, fwd_id, *_ in live_specs.values() for cid in (disc_id, fwd_id)} - set(live_curves)
        if missing:
            raise ValueError(f"End date {live_date:%d-%b-%Y} is live: live_curves misses {sorted(missing)}")
        live_row = {name: swaps.par_rate_unstacked(live_date, live_curves[disc_id], live_curves[fwd_id], expiry,
                                                   tenor, **args) * scaler
                    for name, (disc_id, fwd_id, expiry, tenor, args) in live_specs.items()}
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
    start_date = dt.datetime(2005, 12, 19)
    test_id = 'dual_curve'  # one_call, runtime_and_accuracy, dual_curve

    # Live: Mon 22-Dec-2025 11:00 New York. History ends Fri 19-Dec EOD, the live curves are those EOD curves
    # re-dated to the live date with a +3bp parallel move in zero rates
    now = dt.datetime(2025, 12, 22, 11, 0, tzinfo=ZoneInfo('America/New_York'))
    eod_date, live_date, shift = dt.datetime(2025, 12, 19), dt.datetime(2025, 12, 22), 0.0003

    def live_curve(curve_id):
        """ EOD curve re-dated to the live date, shifted by +shift in zero rates """
        eod = calib_repo[eod_date].get_yieldcurve(curve_id)
        t = np.asarray(timegrids.model_time(eod.valdate, eod.dates))
        curve = InterpolatedYieldCurve(name=curve_id, valdate=live_date, interp_var=eod.interp_var_str,
                                       interp_type=eod.interp_type)
        curve.set_data([d + (live_date - eod.valdate) for d in eod.dates], np.asarray(eod.dfs) * np.exp(-shift * t))
        return curve

    def best_time(fn, n_runs):
        """ Best wall time over n_runs, and the last result """
        times = []
        for _ in range(n_runs):
            timer = time.perf_counter()
            out = fn()
            times.append(time.perf_counter() - timer)
        return min(times), out

    def accuracy(results, title):
        """ Accuracy of the fast modes against the exact path (each date priced on its own schedule).
            Rates are in %, so x100 = bp """
        df_exact = results['exact'][1].set_index('Date')
        for mode in ('shifted', 'vectorized', 'vectorized_or_shifted'):
            diff_bp = (results[mode][1].set_index('Date') - df_exact) * 100.0
            stats = pd.DataFrame({'max_abs_bp': diff_bp.abs().max(), 'date_of_max': diff_bp.abs().idxmax().dt.date,
                                  'rms_bp': np.sqrt((diff_bp**2).mean()), 'mean_bp': diff_bp.mean(),
                                  'pct_above_0.1bp': (diff_bp.abs() > 0.1).mean() * 100.0})
            stats.index = [c.split('^')[1] if title == 'SOFR' else c for c in stats.index]
            print(f"\n{title}: float_cache={mode} vs exact (bp)")
            fmt = '{:.4f}' if mode == 'shifted' else '{:.2e}'
            print(stats.to_string(float_format=fmt.format))
            print(f"First date max |diff|: {diff_bp.iloc[0].abs().max():.2e}bp, "
                  f"live row max |diff|: {diff_bp.iloc[-1].abs().max():.2e}bp")

    def timings(run, n_series):
        """ Best times of the 4 modes, printed against exact """
        n_runs = {'shifted': 5, 'vectorized': 5, 'vectorized_or_shifted': 5, 'exact': 2}
        results = {mode: best_time(lambda m=mode: run(m), n_runs[mode]) for mode in FLOAT_CACHE_MODES}
        n_points = len(results['exact'][1]) * n_series
        print(f"{n_series} series x {len(results['exact'][1])} dates = {n_points} par rates")
        for mode, (secs, _) in results.items():
            print(f"float_cache={mode:21s}: {secs:.3f}s, {secs / n_points * 1e6:6.2f}us per par rate, "
                  f"{results['exact'][0] / secs:5.0f}x faster than exact")
        return results

    #### Run tests ####################################################################################################
    if test_id in ('one_call', 'runtime_and_accuracy'):
        # Instruments: spot and forward-starting SOFR swaps, single curve
        curve_id = 'USD.SOFR.1D'
        spot_tenors = ['1Y', '2Y', '5Y', '10Y', '30Y']
        fwd_pairs = [('1Y', '1Y'), ('2Y', '3Y'), ('5Y', '5Y'), ('10Y', '10Y'), ('10Y', '20Y')]
        expiries = [''] * len(spot_tenors) + [e for e, _ in fwd_pairs]
        tenors = spot_tenors + [t for _, t in fwd_pairs]
        conv_ids = ['USD.SOFR.1D.SWAP'] * len(tenors)
        live_curves = {curve_id: live_curve(curve_id)}

        def run(float_cache):
            return swap_series(calib_repo, conv_ids, expiries, tenors, start_date, 'live', now=now,
                               live_curves=live_curves, float_cache=float_cache)

        if test_id == 'one_call':
            df = run('vectorized_or_shifted')
            pd.set_option('display.width', 250)
            pd.set_option('display.max_columns', 12)
            print(df)
        else:
            # The first load reads the files; the repository then caches the datasets, so the swap_series
            # timings below measure pricing (plus cached lookups)
            t_load, available = best_time(lambda: calib_repo.get_available_curves([curve_id], start_date,
                                                                                    live_date), 1)
            t_stack, _ = best_time(lambda: CurveStack([c[curve_id] for c in available.values()]), 5)
            print(f"Load curves (cold, {len(available)} files): {t_load:.3f}s")
            print(f"Build CurveStack: {t_stack * 1e3:.1f}ms")
            accuracy(timings(run, len(tenors)), 'SOFR')
    elif test_id == 'dual_curve':
        # Instruments: EURIBOR 6M swaps discounted on ESTR (default, RFR_CURVES), and ESTR swaps (single curve)
        estr_id, euribor_id = RFR_CURVES['EUR'], 'EUR.EURIBOR.6M'
        euribor_conv, estr_conv = 'EUR.EURIBOR.6M.SWAP', 'EUR.ESTR.1D.SWAP'
        expiries = ['', '', '', '5Y', '10Y'] * 2
        tenors = ['2Y', '10Y', '30Y', '5Y', '10Y'] * 2
        conv_ids = [euribor_conv] * 5 + [estr_conv] * 5
        live_curves = {cid: live_curve(cid) for cid in (estr_id, euribor_id)}

        def run(float_cache, n=None, **kwargs):
            return swap_series(calib_repo, conv_ids[:n], expiries[:n], tenors[:n], start_date, 'live', now=now,
                               live_curves=live_curves, float_cache=float_cache, **kwargs)

        t_load, available = best_time(lambda: calib_repo.get_available_curves([estr_id, euribor_id], start_date,
                                                                                live_date), 1)
        print(f"Load curves (cold, {len(available)} dates x 2 curves): {t_load:.3f}s")
        results = timings(run, len(conv_ids))
        accuracy(results, 'EUR')

        # Sanity 1: discounting effect. Same EURIBOR swaps discounted on EURIBOR (single curve) vs ESTR (dual)
        dual = results['vectorized_or_shifted'][1].set_index('Date')
        single = run('vectorized_or_shifted', n=5, disc_curves={euribor_conv: euribor_id}).set_index('Date')
        diff_bp = (dual[single.columns] - single) * 100.0
        print("\nEURIBOR swaps, ESTR minus EURIBOR discounting (bp)")
        print(pd.DataFrame({'mean_bp': diff_bp.mean(), 'max_abs_bp': diff_bp.abs().max()}).to_string(
              float_format='{:.4f}'.format))

        # Sanity 2: the single-curve override on the projection curve itself must match a pure EURIBOR run,
        # and the 'exact' mode agrees with it (dual-curve plumbing does not mix the curves up)
        single_exact = run('exact', n=5, disc_curves={euribor_conv: euribor_id}).set_index('Date')
        print(f"Single-curve override, vectorized vs exact max |diff|: "
              f"{(single - single_exact).abs().max().max() * 100.0:.2e}bp")

        # Sanity 3: projection basis. EURIBOR minus ESTR par rates, same expiry and tenor
        basis_bp = pd.DataFrame({f"{e + 'x' if e else ''}{t}": (dual[swap_series_id(euribor_conv, e, t)]
                                                                - dual[swap_series_id(estr_conv, e, t)]) * 100.0
                                 for e, t in zip(expiries[:5], tenors[:5], strict=True)})
        print("\nEURIBOR minus ESTR par rates (bp)")
        print(basis_bp.describe().loc[['mean', 'min', 'max']].to_string(float_format='{:.1f}'.format))
        print(f"Live row: {basis_bp.iloc[-1].round(1).to_dict()}")
    else:
        raise ValueError(f"Unknown test ID: {test_id}")
