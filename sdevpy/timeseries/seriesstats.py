""" Model-free statistics of a generic series: raw data, a combination of series (combine_series) or returns
    (compute_returns). Model-based ones (OU fit, half-life, Dickey-Fuller) are in meanreversion.py.

    Conventions
    * ddof=1 (pandas default). kurt is the excess kurtosis (0 for a normal).
    * No look-ahead: the row at date t uses data up to and including t (known at the close of t).
      Lagging a signal before trading on it is the backtest engine's job.
    * Window: window=int is rolling over that many rows, window=None is expanding, halflife=... is exponentially
      weighted (EWM_METRICS only). min_periods is passed to pandas (default: window for rolling, 1 for expanding,
      0 for EWM), so the first rows are NaN.
    * Level metrics. zscore = (x - mean) / std, pct_rank = rank of x in its window in (0, 1] (1 = highest),
      range_pos = (x - min) / (max - min) in [0, 1]. zscore and range_pos are NaN where std or max - min is 0.
    * Change metrics: pass the changes (compute_returns), not the levels.
      vol = std x sqrt(periods_per_year). rms_vol = sqrt(mean(x^2)) x sqrt(periods_per_year), the zero-mean
      (RiskMetrics) vol; with halflife=halflife_from_decay(0.94) it is the RiskMetrics EWMA vol.
      autocorr = correlation of x(t) with x(t - lag), over the window's pairs (so window + lag observations):
      < 0 for a mean-reverting level, > 0 for a trending one.
      variance_ratio = Var(sum of vr_horizon changes) / (vr_horizon x Var(changes)), with overlapping sums
      (Lo-MacKinlay): 1 for a random walk, < 1 mean-reverting, > 1 trending. vr_zstat is its z-statistic
      under i.i.d. changes, (VR - 1) / sqrt(2 (2q - 1)(q - 1) / (3 q n)).
      hurst = half the slope of log Var(sum of q changes) against log q, for q in hurst_lags (aggregated
      variance): 0.5 for a random walk, < 0.5 mean-reverting, > 0.5 trending.
      On short windows the overlapping sums bias variance_ratio and hurst down (mean-reverting look).
"""
import numpy as np
import pandas as pd
from collections.abc import Callable, Sequence
from functools import partial
from pandas.api.typing import Expanding, ExponentialMovingWindow, Rolling

Window = Rolling | Expanding | ExponentialMovingWindow
WindowOf = Callable[[pd.Series], Window]  # Same window type and settings, applied to another series


def halflife_from_decay(decay: float) -> float:
    """ EWM half-life (in rows) of a decay factor lambda, weights lambda^k. RiskMetrics 0.94 -> 11.2 """
    if not 0.0 < decay < 1.0:
        raise ValueError(f"decay must be in (0, 1), got {decay}")
    return np.log(0.5) / np.log(decay)


def _method(name: str) -> Callable[..., pd.Series]:
    """ Metric computed by the pandas window method of the same name """
    return lambda s, win_of, **_: getattr(win_of(s), name)()


def _zscore(s: pd.Series, win_of: WindowOf, **_) -> pd.Series:
    win = win_of(s)
    std = win.std()
    return (s - win.mean()) / std.where(std > 0.0)


def _pct_rank(s: pd.Series, win_of: WindowOf, **_) -> pd.Series:
    return win_of(s).rank(pct=True)


def _range_pos(s: pd.Series, win_of: WindowOf, **_) -> pd.Series:
    win = win_of(s)
    lo, hi = win.min(), win.max()
    return (s - lo) / (hi - lo).where(hi > lo)


def _vol(s: pd.Series, win_of: WindowOf, periods_per_year: float, **_) -> pd.Series:
    return win_of(s).std() * np.sqrt(periods_per_year)


def _rms_vol(s: pd.Series, win_of: WindowOf, periods_per_year: float, **_) -> pd.Series:
    return np.sqrt(win_of(s * s).mean() * periods_per_year)


def _autocorr(s: pd.Series, win_of: WindowOf, lag: int, **_) -> pd.Series:
    return win_of(s).corr(s.shift(lag))


def _sum_var(s: pd.Series, win_of: WindowOf, q: int) -> pd.Series:
    """ Variance of the overlapping sums of q consecutive values, over the window """
    return win_of(s.rolling(q).sum() if q > 1 else s).var()


def _variance_ratio(s: pd.Series, win_of: WindowOf, vr_horizon: int, **_) -> pd.Series:
    var_1 = _sum_var(s, win_of, 1)
    return _sum_var(s, win_of, vr_horizon) / (vr_horizon * var_1.where(var_1 > 0.0))


def _vr_zstat(s: pd.Series, win_of: WindowOf, vr_horizon: int, **_) -> pd.Series:
    q, n = vr_horizon, win_of(s).count()
    return (_variance_ratio(s, win_of, vr_horizon) - 1.0) / np.sqrt(2.0 * (2 * q - 1) * (q - 1) / (3.0 * q * n))


def _hurst(s: pd.Series, win_of: WindowOf, hurst_lags: Sequence[int], **_) -> pd.Series:
    """ Row by row OLS slope of log Var(q-sums) on log q, halved """
    x = np.log(np.asarray(hurst_lags, dtype=float))
    x = x - x.mean()
    log_var = pd.concat([np.log(_sum_var(s, win_of, q).where(lambda v: v > 0.0)) for q in hurst_lags], axis=1)
    return pd.Series(0.5 * (log_var.to_numpy() @ x) / (x @ x), index=s.index)


# Metric name -> f(series, win_of, **params) -> series of the metric, same index
METRICS: dict[str, Callable[..., pd.Series]] = {
    **{name: _method(name) for name in ('mean', 'std', 'var', 'skew', 'kurt', 'min', 'max', 'median', 'sem')},
    'zscore': _zscore, 'pct_rank': _pct_rank, 'range_pos': _range_pos,
    'vol': _vol, 'rms_vol': _rms_vol, 'autocorr': _autocorr,
    'variance_ratio': _variance_ratio, 'vr_zstat': _vr_zstat, 'hurst': _hurst}
EWM_METRICS = ('mean', 'std', 'var', 'zscore', 'vol', 'rms_vol', 'autocorr')
DEFAULT_METRICS = ('mean', 'std', 'skew', 'kurt', 'min', 'max', 'zscore', 'pct_rank')
CHANGE_METRICS = ('vol', 'rms_vol', 'autocorr', 'variance_ratio', 'vr_zstat', 'hurst')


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


def _check_params(lag: int, vr_horizon: int, hurst_lags: Sequence[int]) -> None:
    if lag < 1:
        raise ValueError(f"lag must be >= 1, got {lag}")
    if vr_horizon < 2:
        raise ValueError(f"vr_horizon must be >= 2, got {vr_horizon}")
    if len(set(hurst_lags)) < 2 or min(hurst_lags) < 1:
        raise ValueError(f"hurst_lags must hold at least 2 distinct lags >= 1, got {hurst_lags}")


def rolling_stats(s: pd.Series, metrics: str | Sequence[str] | None = None, window: int | None = None,
                  halflife: float | None = None, min_periods: int | None = None, periods_per_year: float = 252.0,
                  lag: int = 1, vr_horizon: int = 5, hurst_lags: Sequence[int] = (1, 2, 4, 8, 16)) -> pd.DataFrame:
    """ Metrics of s through time, without look-ahead. One column per metric, same index as s.
        window=int: rolling over that many rows. window=None: expanding. halflife=...: exponentially weighted
        (in rows, exclusive with window). periods_per_year: vol and rms_vol. lag: autocorr.
        vr_horizon: variance_ratio and vr_zstat. hurst_lags: hurst. See the module docstring for the conventions """
    metrics = _check_metrics(metrics, ewm=halflife is not None)
    _check_params(lag, vr_horizon, hurst_lags)
    kwargs = {} if min_periods is None else {'min_periods': min_periods}
    win_of: WindowOf
    if halflife is not None:
        if window is not None:
            raise ValueError("window and halflife are exclusive")
        win_of = partial(pd.Series.ewm, halflife=halflife, **kwargs)
    elif window is None:
        win_of = partial(pd.Series.expanding, **kwargs)
    else:
        win_of = partial(pd.Series.rolling, window=window, **kwargs)

    params = dict(periods_per_year=periods_per_year, lag=lag, vr_horizon=vr_horizon, hurst_lags=hurst_lags)
    return pd.DataFrame({m: METRICS[m](s, win_of, **params) for m in metrics}, index=s.index)


def summary_stats(data: pd.Series | pd.DataFrame, metrics: str | Sequence[str] | None = None,
                  **params) -> pd.DataFrame:
    """ Whole-sample metrics: one row per metric, one column per series. NaNs are dropped series by series.
        zscore, pct_rank and range_pos are those of the last point against the whole sample.
        Same formulas as rolling_stats: it is the last row of the expanding version. params: those of
        rolling_stats for the change metrics (periods_per_year, lag, vr_horizon, hurst_lags) """
    df = data.to_frame() if isinstance(data, pd.Series) else data
    metrics = _check_metrics(metrics, ewm=False)
    out = {}
    for col in df.columns:
        s = df[col].dropna()
        if len(s) < 2:
            raise ValueError(f"Series '{col}' has {len(s)} non-NaN points, expected at least 2")
        out[col] = rolling_stats(s, metrics, **params).iloc[-1]

    return pd.DataFrame(out)
