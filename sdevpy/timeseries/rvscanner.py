""" Relative value scanner: the state of many series at their last date, one row per series, to rank and filter.
    Combines the model-free statistics (seriesstats) with the OU fit (meanreversion). Works on any levels:
    raw series, combinations (spreads, butterflies) or baskets. Changes are absolute (compute_returns), so vol and
    'MR per day' are in the units of the levels (bp/yr and bp for series in bp).

    Columns, for each w in windows: Chg w = level - level w rows ago, Z w and Pct w = z-score and percentile rank
    of the last level against the last w levels.
    Vol: annualized vol of the last vol_window daily changes.
    Over the last mr_window rows (default: the longest window):
    * VR, VR z-stat and Hurst of the changes (seriesstats): VR < 1 and Hurst < 0.5 mean reverting.
    * OU fit of the levels (meanreversion.compute_mean_reversion_params): Half Life (rows), DF p-value, MR Level,
      OU Z (z-score against MR Level and the stationary SD) and MR per day = -MR Rate x (MR Level - Level), the
      expected move of the next day towards MR Level (> 0: expected to rise). NaN where the fit is not stationary.
    No view on whether to trade: that is the strategy's job.
"""
import numpy as np
import pandas as pd
from collections.abc import Sequence
from sdevpy.timeseries import meanreversion as mr
from sdevpy.timeseries import seriesstats as sst
from sdevpy.timeseries import timeseriestools as tst


def scan_series(s: pd.Series, windows: Sequence[int] = (63, 252), vol_window: int = 63, mr_window: int | None = None,
                vr_horizon: int = 10, periods_per_year: float = 252.0) -> dict[str, float]:
    """ Scanner row of one series of levels, at its last date. NaNs are dropped first. See the module docstring """
    s = s.dropna()
    mr_window = max(windows) if mr_window is None else mr_window
    n_needed = max(*windows, vol_window, mr_window) + 1
    if len(s) < n_needed:
        raise ValueError(f"Series '{s.name}' has {len(s)} points, expected at least {n_needed}")

    level = s.iloc[-1]
    row = {'Level': level}
    for w in windows:
        last = sst.summary_stats(s.iloc[-w:], ['zscore', 'pct_rank']).iloc[:, 0]
        row |= {f'Chg {w}': level - s.iloc[-1 - w], f'Z {w}': last['zscore'], f'Pct {w}': last['pct_rank']}

    dx = tst.compute_returns(s).iloc[1:]
    row['Vol'] = sst.summary_stats(dx.iloc[-vol_window:], 'vol', periods_per_year=periods_per_year).iloc[0, 0]
    reg = sst.summary_stats(dx.iloc[-mr_window:], ['variance_ratio', 'vr_zstat', 'hurst'],
                            vr_horizon=vr_horizon).iloc[:, 0]
    fit = mr.compute_mean_reversion_params(s.iloc[-(mr_window + 1):])
    return row | {'VR': reg['variance_ratio'], 'VR z-stat': reg['vr_zstat'], 'Hurst': reg['hurst'],
                  'Half Life': fit['Half Life'], 'DF p-value': fit['DF p-value'], 'MR Level': fit['MR Level'],
                  'OU Z': fit['Z-Score'], 'MR per day': -fit['MR Rate'] * (fit['MR Level'] - level)}


def scan(levels: pd.DataFrame, sort_by: str | None = None, **params) -> pd.DataFrame:
    """ Scanner table: one row per column of levels, one column per metric (see the module docstring).
        sort_by: a column, sorted by absolute value, largest first (e.g. 'Z 252'), NaNs last.
        params: those of scan_series (windows, vol_window, mr_window, vr_horizon, periods_per_year) """
    table = pd.DataFrame([scan_series(levels[col], **params) for col in levels.columns], index=levels.columns)
    if sort_by is not None:
        if sort_by not in table.columns:
            raise ValueError(f"Unknown sort_by '{sort_by}', expected one of {list(table.columns)}")
        table = table.iloc[np.argsort(-table[sort_by].abs().fillna(-np.inf).to_numpy(), kind='stable')]
    return table
