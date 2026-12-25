""" Fiting and testing of mean reverting processes. The process s(t) is defined by
        ds(t) = kappa x (bigl - s(t-1))dt + sigma x dW(t)
    where bigl is the long term mean and kappa is the mean reversion speed

    Interpretation of p-value: a low p-value in Dickey-Fuller is strong evidence of mean reversion.
    That is, it is likely that the process is mean-reverting, but whether it is OU-like mean reverting
    or mean reverting in a different way, the test doesn't say. It could be mean-reverting but in a
    non-OU way (such as non-linear reversion).

    How to interpret the DF t-stat
      DF t-stat   |	        Interpretation
    > -1.5	      | Looks like a random walk, or a trend (the t-stat is positive if b > 0)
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


############ TODO #################################################################################
# Clarify notations in rolling_mean vs latex doc
# Return dict instead of DataFrame? dataclass?
# Can we put them in one single function and simply pass a method argument to choose the method?
# What's the relation to Dickey-Fuller and Adjusted Dickey-Fuller?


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
        Columns: MR Rate (b, per period), MR Level (-a/b), Half Life (-ln2/b, in periods),
        Stationary SD (stdev of the fitted AR(1) s(u) = a + (1+b) s(u-1) + e around its level) and
        Z-Score ((s(t) - MR Level) / Stationary SD).
        DF t-stat (Dickey-Fuller statistic of b) and DF p-value (MacKinnon, asymptotic, H0=unit root).
        All but MR Rate and the DF columns are NaN where the fit is not stationary (b outside (-2, 0)) """
    x = s.shift(1)
    ds = s.diff()
    x_var = x.rolling(window).var()
    b = ds.rolling(window).cov(x) / x_var
    a = ds.rolling(window).mean() - b * x.rolling(window).mean()
    resid_var = (ds.rolling(window).var() - b * b * x_var) * (window - 1) / (window - 2)
    df_tstat = b / np.sqrt(resid_var / ((window - 1) * x_var))
    b_mr = b.where((b < 0.0) & (b > -2.0))
    mr_level = -a / b_mr
    stat_sd = np.sqrt(resid_var / (1.0 - (1.0 + b_mr) ** 2))
    return pd.DataFrame({'MR Rate': b, 'MR Level': mr_level, 'Half Life': -np.log(2) / b_mr,
                         'Stationary SD': stat_sd, 'Z-Score': (s - mr_level) / stat_sd,
                         'DF t-stat': df_tstat, 'DF p-value': df_pvalue(df_tstat)}, index=s.index)


class MeanRevertingTimeSeries:
    def __init__(self, time_series):
        self.time_series = time_series

        # Compute mean reversion statistics
        res = compute_mean_reversion_params(self.time_series)

        self.half_life = res['Half Life']
        self.mr_rate = res['MR Rate']
        self.mr_level =  res['MR Level']

        # Check accuracy of the OLS estimate. The smaller the value, the more accurate the result.
        # self.const_pvalue = res['Const p-value']
        self.series_pvalue = res['DF p-value']

        self.stdev = np.std(self.time_series)

        # Compute z score
        self.z_score_ts = (self.time_series - self.mr_level) / self.stdev
        self.z_score_ts = self.z_score_ts.rename('z score')

    def get_half_life(self):
        """ Get half-life """
        return self.half_life

    def get_mr_rate(self):
        """ Get mean reversion rate """
        return self.mr_rate

    def get_mr_level(self):
        """ Get mean reversion level """
        return self.mr_level

    # def get_const_pvalue(self):
    #     """ Get const p-value """
    #     return self.const_pvalue

    def get_series_pvalue(self):
        """ Get series p-value """
        return self.series_pvalue

    def get_level_at_t(self, date):
        """ Get level at t """
        return self.time_series.loc[date]

    def get_current_level(self):
        """ Get current level """
        return self.time_series.iloc[-1]

    def get_stdev(self):
        """ Get standard deviation """
        return self.stdev

    def get_zscores_time_series(self):
        """ Get time series z-scores """
        return self.z_score_ts

    def get_current_zscore(self):
        """ Get current z-score """
        return self.z_score_ts.iloc[-1]


def compute_mean_reversion_params(s: pd.Series) -> dict[str, float]:
    """ Fit of the whole series: last row of rolling_mean_reversion_params on a window covering all
        the data. Same keys, same NaN rule (b outside (-2, 0)). Z-Score is that of the last point """
    if len(s) < 4:
        raise ValueError(f"Expected at least 4 points to fit a mean reversion, got {len(s)}")

    return rolling_mean_reversion_params(s, len(s) - 1).iloc[-1].to_dict()


# def compute_mean_reversion_params(s):
#     """ Estimate mean reversion by assuming the process to be of the form
#         ds = lambda x (sbar - s(t-1))dt + sigma x dW(t) """
#     # Check consistency of input data and rename column
#     s = s.rename('Series')

#     # Compute the diff and the shift the position by -1 to have ds(t) facing s(t-1)
#     ds = s.diff().shift(-1)

#     # Skip the last element which is NA
#     ds = ds.iloc[:-1]

#     # Skip the last element of the original series as it's not used
#     s = s.iloc[:-1]

#     # Perform regression: dS(t) = a + b * S(t-1)
#     s_const = sm.add_constant(s)
#     reg = sm.OLS(ds, s_const).fit()

#     # If we assume ds(t) = lambda (sbar - s(t-1))dt + sigma dW(t), then
#     # a = lambda * S_bar * dt
#     # b = -lambda * dt
#     a = reg.params['const']
#     b = reg.params['Series']

#     # See Clewlow and Strickland's energy derivatives pricing and risk management p28, 29
#     # this is the proper way to do it, not using np.mean(basket) to compute the mean
#     mr_level = -a / b

#     # Modulo the Brownian noise, the proxe has the solution x(t) = x0 e^{-lambda t}
#     # so the half-life is T1/2 = ln(2) / lambda. To obtain the half-life in number of days,
#     # we need to do T1/2 / dt, which is -ln(2) / b.
#     half_life = -np.log(2) / b # This is a number of days i.e. a number of dt

#     # This is -lambda * dt, where dt depends on the data freq. If daily, dt = 1/365.
#     # To use this later, all we need is to put the number of days rather than year fraction
#     # and we don't need to put the minus sign
#     # e.g. 5 days -> exp(mean_rev_rate_in_days * 5) NOT exp(mean_rev_rate_in_days * 5/365)
#     mr_rate = b

#     return {'Half Life': half_life, 'MR Rate': mr_rate, 'MR Level': mr_level,
#             'Const p-value': reg.pvalues['const'], 'Series p-value': reg.pvalues['Series']}


def mr_expected_and_variance_change(mr_level, mr_rate, time, current_level, normal_vol):
    """ dX(t) = lambda * (mu - X(t))*dt + BM
        mr_level - mu
        mr_rate_in_days - mean rev rate (assume is -ve) in days
        time in days - because we estimate using daily data
        current_level - current level of basket, i.e. X(0)
        normal_vol - daily standard dev of the basket """
    exp_lam_t = np.exp(mr_rate * time)
    exp_2lam_t = np.exp(2.0 * mr_rate * time)
    level_at_t = current_level * exp_lam_t + mr_level * (1.0 - exp_lam_t)

    # Expectation of return in time_in_days
    edx = level_at_t - current_level
    daily_var = normal_vol * normal_vol

    # Variance of return in time_in_days
    vardx = daily_var / (-2.0 * mr_rate) * (1.0 - exp_2lam_t)

    return edx, vardx


def compute_sharpe_ratio(mr_level, mr_rate, time, current_level, normal_vol, direction):
    """ Calculate Sharpe ratio """
    if direction not in (1, -1):
        raise ValueError(f"Expected direction 1 (long) or -1 (short), got {direction}")

    mean_s, var_s = mr_expected_and_variance_change(mr_level, mr_rate, time, current_level, normal_vol)
    expectation_over_t = direction * mean_s
    vol_over_t = np.sqrt(var_s)
    sharpe_ratio = expectation_over_t / vol_over_t

    return {'Sharpe Ratio': sharpe_ratio, 'Return Expectation': expectation_over_t, 'Return SD': vol_over_t}
