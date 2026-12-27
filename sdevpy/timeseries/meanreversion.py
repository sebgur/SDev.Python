""" Fiting and testing of mean reverting processes. The process s(t) is defined by
        ds(t) = kappa x (L - s(t-1))dt + sigma x dW(t)
    where bigl is the long term mean and kappa is the mean reversion speed

    Interpretation of p-value: a low p-value in Dickey-Fuller is strong evidence of mean reversion.
    That is, it is likely that the process is mean-reverting, but whether it is OU-like mean reverting
    or mean reverting in a different way, the test doesn't say. It could be mean-reverting but in a
    non-OU way (such as non-linear reversion).

    How to interpret the DF t-stat
      DF t-stat   |	        Interpretation
    > -1.5	      | Looks like a random walk, or a trend (the t-stat is positive if lambda > 0)
    -1.5 to -2.86 | Not proven. Could be a random walk, or a slow OU process on too short a window
    < -2.86	      | Rejects a random walk at 5%
    < -3.43	      | Rejects at 1%

    DF t-stat | DF p-value | Interpretationg
     0.0	  |   0.96     | Random walk or trend
    -1.0	  |   0.75     |
    -1.5	  |   0.53     | About the median of a pure random walk
    -2.0	  |   0.29     | Not proven
    -2.57	  |   0.10     | 10% cutoff
    -2.86	  |   0.05     | 5% cutoff
    -3.0	  |   0.03     |
    -3.43	  |   0.01     | 1% cutoff
    -4.0	  |   0.0014   |
    -5.0	  |   ~1e-5    |
"""
import numpy as np
import pandas as pd
from scipy.stats import norm
from ta.momentum import RSIIndicator
from sdevpy.timeseries import timeseriestools as tst

# MacKinnon (1994) p-value surface, DF test with constant, one series (statsmodels.tsa.adfvalues)
_DF_C_SMALLP = (2.1659, 1.4412, 0.038269)
_DF_C_LARGEP = (1.7339, 0.93202, -0.12745, -0.010368)
_DF_C_STAR, _DF_C_MIN, _DF_C_MAX = -1.61, -18.83, 2.74


def df_pvalue(t_stat: pd.Series) -> pd.Series:
    """ Dickey-Fuller p-value (with constant) of a series of DF t-stats, MacKinnon (1994)
        asymptotic surface. Vectorised statsmodels.tsa.adfvalues.mackinnonp(t, 'c', N=1) """
    t = t_stat.to_numpy(dtype=float)
    small = np.polyval(_DF_C_SMALLP[::-1], t)
    large = np.polyval(_DF_C_LARGEP[::-1], t)
    p = norm.cdf(np.where(t <= _DF_C_STAR, small, large))
    p = np.where(t > _DF_C_MAX, 1.0, np.where(t < _DF_C_MIN, 0.0, p))
    return pd.Series(np.where(np.isnan(t), np.nan, p), index=t_stat.index)


def rolling_mean_reversion_params(s: pd.Series, window: int) -> pd.DataFrame:
    """ Rolling compute_mean_reversion_params without look-ahead: the row at date t regresses
        ds(u) = s(u) - s(u-1) on s(u-1) over the window dates u <= t (closed-form OLS).
        Columns: MR Rate (lambda, per period), MR Level (-a/lambda), Half Life (-ln2/ln|1+lambda|, in periods),
        Stationary SD (stdev of the fitted AR(1) s(u) = a + (1+lambda) * s(u-1) + e around its level) and
        Z-Score ((s(t) - MR Level) / Stationary SD).
        DF t-stat (Dickey-Fuller statistic of lambda) and DF p-value (MacKinnon, asymptotic, H0=unit root).
        All but MR Rate and the DF columns are NaN where the fit is not stationary (lambda outside (-2, 0)) """
    x = s.shift(1)
    ds = s.diff()
    x_var = x.rolling(window).var()
    lambda_ = ds.rolling(window).cov(x) / x_var
    a = ds.rolling(window).mean() - lambda_ * x.rolling(window).mean()
    # \sigma^2_{\epsilon}
    resid_var = (ds.rolling(window).var() - lambda_ * lambda_ * x_var) * (window - 1) / (window - 2)
    df_tstat = lambda_ / np.sqrt(resid_var / ((window - 1) * x_var))
    lambda_mr = lambda_.where((lambda_ < 0.0) & (lambda_ > -2.0))
    mr_level = -a / lambda_mr
    tau = 1.0  # In days
    kappa = -np.log((1.0 + lambda_mr).abs()) / tau
    half_life = np.log(2) / kappa
    stat_sd = np.sqrt(resid_var / (1.0 - (1.0 + lambda_mr) ** 2))  # \sigma_\infty
    return pd.DataFrame({'MR Rate': lambda_, 'MR Level': mr_level, 'Half Life': half_life,
                         'Stationary SD': stat_sd, 'Z-Score': (s - mr_level) / stat_sd,
                         'DF t-stat': df_tstat, 'DF p-value': df_pvalue(df_tstat)}, index=s.index)


def compute_mean_reversion_params(s: pd.Series) -> dict[str, float]:
    """ Fit of the whole series: last row of rolling_mean_reversion_params on a window covering all
        the data. Same keys, same NaN rule (lambda outside (-2, 0)). Z-Score is that of the last point """
    if len(s) < 4:
        raise ValueError(f"Expected at least 4 points to fit a mean reversion, got {len(s)}")

    return rolling_mean_reversion_params(s, len(s) - 1).iloc[-1].to_dict()


def mean_reversion_diagnostics(s: pd.Series) -> dict:
    """ State of a mean reverting series (e.g. a cointegrated basket) at its last point: keys of
        compute_mean_reversion_params, plus Level (last value), Long Sharpe (expected change over one half-life
        divided by its SD, for a long position: negative when the series is above its MR Level) and RSI 14.
        No view on whether to trade. NaN where the fit is not stationary """
    fit = compute_mean_reversion_params(s)
    level = s.iloc[-1]
    sharpe = compute_sharpe_ratio(fit['MR Level'], fit['MR Rate'], fit['Half Life'], level,
                                  tst.last_daily_hist_normal_vol(s), direction=1)
    return {**fit, 'Level': level, 'Long Sharpe': sharpe['Sharpe Ratio'],
            'RSI 14': RSIIndicator(s, 14).rsi().iloc[-1]}


def mr_expected_and_variance_change(mr_level, lambda_, time_in_days, current_level, normal_vol):
    """ mr_level: L
        time in days - because we estimate using daily data
        current_level - current level of basket, i.e. X(0)
        normal_vol - daily standard dev of the basket """
    decay = abs(1.0 + lambda_) ** time_in_days  # [e^{-kappa \tau}]^time_in_days
    level_at_t = current_level * decay + mr_level * (1.0 - decay)  # Expectation of s(t_e)

    # Expectation of return in time_in_days
    edx = level_at_t - current_level
    daily_var = normal_vol * normal_vol  # Identify with var of residuals

    # Variance of return in time_in_days
    vardx = daily_var * (1.0 - decay**2) / (1.0 - (1.0 + lambda_) ** 2)

    return edx, vardx


def compute_sharpe_ratio(mr_level, lambda_, time, current_level, normal_vol, direction):
    """ Calculate Sharpe ratio """
    if direction not in (1, -1):
        raise ValueError(f"Expected direction 1 (long) or -1 (short), got {direction}")

    mean_s, var_s = mr_expected_and_variance_change(mr_level, lambda_, time, current_level, normal_vol)
    expectation_over_t = direction * mean_s
    vol_over_t = np.sqrt(var_s)
    sharpe_ratio = expectation_over_t / vol_over_t

    return {'Sharpe Ratio': sharpe_ratio, 'Return Expectation': expectation_over_t, 'Return SD': vol_over_t}
