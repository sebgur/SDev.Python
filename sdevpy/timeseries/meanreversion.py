import numpy as np
import pandas as pd
import statsmodels.api as sm


############ TODO #################################################################################
# Clarify notations in rolling_mean vs latex doc
# Unify notations in compute_mean_reversion_params()
# Can we put them in one single function and simply pass a method argument to choose the method?
# What's the relation to Dickey-Fuller and Adjusted Dickey-Fuller?



def rolling_mean_reversion_params(s: pd.Series, window: int) -> pd.DataFrame:
    """ Rolling compute_mean_reversion_params without look-ahead: the row at date t regresses
        ds(u) = s(u) - s(u-1) on s(u-1) over the window dates u <= t (closed-form OLS).
        Columns: MR Rate (b, per period), MR Level (-a/b), Half Life (-ln2/b, in periods),
        Stationary SD (stdev of the fitted AR(1) s(u) = a + (1+b) s(u-1) + e around its level) and
        Z-Score ((s(t) - MR Level) / Stationary SD).
        All but MR Rate are NaN where the fit is not stationary (b outside (-2, 0)) """
    x = s.shift(1)
    ds = s.diff()
    x_var = x.rolling(window).var()
    b = ds.rolling(window).cov(x) / x_var
    a = ds.rolling(window).mean() - b * x.rolling(window).mean()
    resid_var = (ds.rolling(window).var() - b * b * x_var) * (window - 1) / (window - 2)
    b_mr = b.where((b < 0.0) & (b > -2.0))
    mr_level = -a / b_mr
    stat_sd = np.sqrt(resid_var / (1.0 - (1.0 + b_mr) ** 2))
    return pd.DataFrame({'MR Rate': b, 'MR Level': mr_level, 'Half Life': -np.log(2) / b_mr,
                         'Stationary SD': stat_sd, 'Z-Score': (s - mr_level) / stat_sd}, index=s.index)


class MeanRevertingTimeSeries:
    def __init__(self, time_series):
        self.time_series = time_series

        # Compute mean reversion statistics
        res = compute_mean_reversion_params(self.time_series)

        self.half_life = res['Half Life']
        self.mr_rate = res['MR Rate']
        self.mr_level =  res['MR Level']

        # Check accuracy of the OLS estimate. The smaller the value, the more accurate the result.
        self.const_pvalue = res['Const p-value']
        self.series_pvalue = res['Series p-value']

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

    def get_const_pvalue(self):
        """ Get const p-value """
        return self.const_pvalue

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


def compute_mean_reversion_params(s):
    """ Estimate mean reversion by assuming the process to be of the form
        ds = lambda x (sbar - s(t-1))dt + sigma x dW(t) """
    # Check consistency of input data and rename column
    s = s.rename('Series')

    # Compute the diff and the shift the position by -1 to have ds(t) facing s(t-1)
    ds = s.diff().shift(-1)

    # Skip the last element which is NA
    ds = ds.iloc[:-1]

    # Skip the last element of the original series as it's not used
    s = s.iloc[:-1]

    # Perform regression: dS(t) = a + b * S(t-1)
    s_const = sm.add_constant(s)
    reg = sm.OLS(ds, s_const).fit()

    # If we assume ds(t) = lambda (sbar - s(t-1))dt + sigma dW(t), then
    # a = lambda * S_bar * dt
    # b = -lambda * dt
    a = reg.params['const']
    b = reg.params['Series']

    # See Clewlow and Strickland's energy derivatives pricing and risk management p28, 29
    # this is the proper way to do it, not using np.mean(basket) to compute the mean
    mr_level = -a / b

    # Modulo the Brownian noise, the proxe has the solution x(t) = x0 e^{-lambda t}
    # so the half-life is T1/2 = ln(2) / lambda. To obtain the half-life in number of days,
    # we need to do T1/2 / dt, which is -ln(2) / b.
    half_life = -np.log(2) / b # This is a number of days i.e. a number of dt

    # This is -lambda * dt, where dt depends on the data freq. If daily, dt = 1/365.
    # To use this later, all we need is to put the number of days rather than year fraction
    # and we don't need to put the minus sign
    # e.g. 5 days -> exp(mean_rev_rate_in_days * 5) NOT exp(mean_rev_rate_in_days * 5/365)
    mr_rate = b

    return {'Half Life': half_life, 'MR Rate': mr_rate, 'MR Level': mr_level,
            'Const p-value': reg.pvalues['const'], 'Series p-value': reg.pvalues['Series']}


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


if __name__ == "__main__":
    # import matplotlib.pyplot as plt
    # Generate a mean reverting time series i.e. a process s(t) defined by
    # ds(t) = lambda x (sbar - s(t-1))dt + sigma x dW(t)
    # where sbar is the long term mean and lambda is the mean reversion speed
    n_days = 252 * 10
    s0 = 119
    sbar = 120
    starget = sbar * 0.99999
    ttarget = 1.0 # in years
    kappa = - np.log((starget - sbar) / (s0 - sbar)) / ttarget
    dt = 1.0 / 252.0
    sqrt_dt = np.sqrt(dt)
    sigma = 0.1 * s0

    print(f"Simulating time series for {n_days} days")
    t0 = 0.0
    svec = [s0]
    tvec = [t0]
    ltmean = [sbar] * (n_days + 1)
    rng = np.random.RandomState(42)
    gaussians = rng.normal(0.0, 1.0, n_days)
    se = s0
    te = t0
    for g in gaussians:
        ds = kappa * (sbar - se) * dt + sigma * sqrt_dt * g
        se = se + ds
        te = te + dt
        svec.append(se)
        tvec.append(te)

    # Plot
    # plt.plot(tvec, svec, color='blue')
    # plt.plot(tvec, ltmean, color='red')
    # plt.show()

    # Run the test and see if it finds its mean reversion
    s = pd.DataFrame({'T': tvec, 'S': svec})
    s = s[['S']]

    print("Estimation mean reversion parameters")
    mr_res = compute_mean_reversion_params(s)
    mr_rate = mr_res['MR Rate']
    mr_level = mr_res['MR Level']

    print(f"True MR level: {sbar:,.6f}")
    print(f"Estimated MR level: {mr_level:,.6f}")
    print(f"True MR speed: {kappa:,.6f}")
    print(f"Estimated MR speed: {-mr_rate / dt:,.6f}")
