""" Model-free statistics of a generic series: raw data, a combination of series (combine_series) or returns
    (compute_returns). Model-based ones (OU fit, half-life, Dickey-Fuller) are in meanreversion.py.

    Conventions
    * ddof=1 (pandas default). kurt is the excess kurtosis (0 for a normal).
    * No look-ahead: the row at date t uses data up to and including t (known at the close of t).
      Lagging a signal before trading on it is the backtest engine's job.
    * Window: window=int is rolling over that many rows, window=None is expanding, halflife=... is exponentially
      weighted (mean, std, var and zscore only). min_periods is passed to pandas (default: window for rolling,
      1 for expanding, 0 for EWM), so the first rows are NaN.
    * zscore = (x - mean) / std, pct_rank = rank of x in its window in (0, 1] (1 = highest),
      range_pos = (x - min) / (max - min) in [0, 1]. zscore and range_pos are NaN where std or max - min is 0.
"""
import pandas as pd
from collections.abc import Callable, Sequence
from pandas.api.typing import Expanding, ExponentialMovingWindow, Rolling

Window = Rolling | Expanding | ExponentialMovingWindow


def _method(name: str) -> Callable[[pd.Series, Window], pd.Series]:
    """ Metric computed by the pandas window method of the same name """
    return lambda s, win: getattr(win, name)()


def _zscore(s: pd.Series, win: Window) -> pd.Series:
    std = win.std()
    return (s - win.mean()) / std.where(std > 0.0)


def _pct_rank(s: pd.Series, win: Window) -> pd.Series:
    return win.rank(pct=True)


def _range_pos(s: pd.Series, win: Window) -> pd.Series:
    lo, hi = win.min(), win.max()
    return (s - lo) / (hi - lo).where(hi > lo)


# Metric name -> f(series, pandas window) -> series of the metric, same index
METRICS: dict[str, Callable[[pd.Series, Window], pd.Series]] = {
    **{name: _method(name) for name in ('mean', 'std', 'var', 'skew', 'kurt', 'min', 'max', 'median', 'sem')},
    'zscore': _zscore, 'pct_rank': _pct_rank, 'range_pos': _range_pos}
EWM_METRICS = ('mean', 'std', 'var', 'zscore')
DEFAULT_METRICS = ('mean', 'std', 'skew', 'kurt', 'min', 'max', 'zscore', 'pct_rank')


def _check_metrics(metrics: str | Sequence[str] | None, ewm: bool) -> list[str]:
    """ List of metric names, default DEFAULT_METRICS. Raises on unknown names, or names not available in EWM """
    if metrics is None:
        metrics = DEFAULT_METRICS
    elif isinstance(metrics, str):
        metrics = [metrics]

    allowed = EWM_METRICS if ewm else tuple(METRICS)
    invalid = [m for m in metrics if m not in allowed]
    if invalid:
        kind = "EWM metrics" if ewm else "metrics"
        raise ValueError(f"Unknown {kind} {invalid}, expected some of {list(allowed)}")
    return list(metrics)


def rolling_stats(s: pd.Series, metrics: str | Sequence[str] | None = None, window: int | None = None,
                  halflife: float | None = None, min_periods: int | None = None) -> pd.DataFrame:
    """ Metrics of s through time, without look-ahead. One column per metric, same index as s.
        window=int: rolling over that many rows. window=None: expanding. halflife=...: exponentially weighted
        (in rows, exclusive with window). See the module docstring for the conventions """
    metrics = _check_metrics(metrics, ewm=halflife is not None)
    kwargs = {} if min_periods is None else {'min_periods': min_periods}
    if halflife is not None:
        if window is not None:
            raise ValueError("window and halflife are exclusive")
        win = s.ewm(halflife=halflife, **kwargs)
    elif window is None:
        win = s.expanding(**kwargs)
    else:
        win = s.rolling(window, **kwargs)

    return pd.DataFrame({m: METRICS[m](s, win) for m in metrics}, index=s.index)


def summary_stats(data: pd.Series | pd.DataFrame, metrics: str | Sequence[str] | None = None) -> pd.DataFrame:
    """ Whole-sample metrics: one row per metric, one column per series. NaNs are dropped series by series.
        zscore, pct_rank and range_pos are those of the last point against the whole sample.
        Same formulas as rolling_stats: it is the last row of the expanding version """
    df = data.to_frame() if isinstance(data, pd.Series) else data
    metrics = _check_metrics(metrics, ewm=False)
    out = {}
    for col in df.columns:
        s = df[col].dropna()
        if len(s) < 2:
            raise ValueError(f"Series '{col}' has {len(s)} non-NaN points, expected at least 2")
        out[col] = rolling_stats(s, metrics).iloc[-1]

    return pd.DataFrame(out)
