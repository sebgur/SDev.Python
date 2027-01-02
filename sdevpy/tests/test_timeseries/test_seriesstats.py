import numpy as np
import pandas as pd
import pytest
from scipy import stats as sps
from sdevpy.timeseries.seriesstats import (rolling_stats, summary_stats, halflife_from_decay,
 rolling_corr, rolling_regression)


@pytest.fixture
def rng_series():
    """ 300 business days of a skewed series, with 5 leading NaNs (like returns) """
    rng = np.random.default_rng(42)
    idx = pd.date_range('2020-01-01', periods=300, freq='B')
    s = pd.Series(rng.lognormal(0.0, 0.5, 300), index=idx, name='x')
    s.iloc[:5] = np.nan
    return s


def test_summary_matches_scipy(rng_series):
    x = rng_series.dropna().to_numpy()
    res = summary_stats(rng_series)['x']
    assert np.isclose(res['mean'], x.mean())
    assert np.isclose(res['std'], x.std(ddof=1))
    assert np.isclose(res['skew'], sps.skew(x, bias=False))
    assert np.isclose(res['kurt'], sps.kurtosis(x, bias=False))  # Excess kurtosis
    assert np.isclose(res['zscore'], (x[-1] - x.mean()) / x.std(ddof=1))
    assert np.isclose(res['pct_rank'], sps.rankdata(x)[-1] / len(x))


def test_summary_is_last_expanding_row(rng_series):
    df = pd.DataFrame({'a': rng_series, 'b': 2.0 * rng_series + 1.0})
    res = summary_stats(df, ['mean', 'var', 'median', 'sem', 'range_pos'])
    expanding = rolling_stats(rng_series.dropna(), ['mean', 'var', 'median', 'sem', 'range_pos']).iloc[-1]
    assert np.allclose(res['a'], expanding)
    assert np.isclose(res.loc['mean', 'b'], 2.0 * res.loc['mean', 'a'] + 1.0)
    assert np.isclose(res.loc['range_pos', 'b'], res.loc['range_pos', 'a'])  # Invariant under affine maps


def test_rolling_no_lookahead(rng_series):
    """ The row at t only depends on the data up to t """
    full = rolling_stats(rng_series, window=20)
    cut = rolling_stats(rng_series.iloc[:150], window=20)
    pd.testing.assert_frame_equal(full.iloc[:150], cut)
    assert full.iloc[:24].isna().all().all()  # 5 NaNs + 19 incomplete windows
    assert full.iloc[24].notna().all()


def test_rolling_values(rng_series):
    res = rolling_stats(rng_series, ['mean', 'std', 'zscore'], window=20)
    w = rng_series.iloc[-20:]
    assert np.isclose(res['mean'].iloc[-1], w.mean())
    assert np.isclose(res['zscore'].iloc[-1], (w.iloc[-1] - w.mean()) / w.std())


def test_ewm(rng_series):
    res = rolling_stats(rng_series, ['mean', 'zscore'], halflife=10.0)
    ewm = rng_series.ewm(halflife=10.0)
    assert np.allclose(res['mean'], ewm.mean(), equal_nan=True)
    assert np.allclose(res['zscore'], (rng_series - ewm.mean()) / ewm.std(), equal_nan=True)


def test_edge_cases():
    up = pd.Series(np.arange(10.0))
    res = rolling_stats(up, ['pct_rank', 'range_pos', 'zscore'], window=5)
    assert np.allclose(res['pct_rank'].iloc[4:], 1.0)
    assert np.allclose(res['range_pos'].iloc[4:], 1.0)
    const = rolling_stats(pd.Series(np.ones(10)), ['zscore', 'range_pos'], window=5)
    assert const.isna().all().all()  # Zero dispersion -> NaN, not inf


@pytest.mark.parametrize('kwargs, match', [(dict(metrics=['unknown']), "Unknown metrics"),
                                           (dict(metrics=['skew'], halflife=10.0), "Unknown EWM metrics"),
                                           (dict(metrics='mean', window=10, halflife=10.0), "exclusive")])
def test_rolling_errors(rng_series, kwargs, match):
    with pytest.raises(ValueError, match=match):
        rolling_stats(rng_series, **kwargs)


def test_summary_too_short():
    with pytest.raises(ValueError):
        summary_stats(pd.Series([1.0, np.nan]))


def _ar1(phi: float, n: int = 5000, seed: int = 1) -> pd.Series:
    """ AR(1) series x(t) = phi x(t-1) + e(t), e i.i.d. N(0, 1) """
    rng = np.random.default_rng(seed)
    e = rng.standard_normal(n)
    x = np.empty(n)
    x[0] = e[0]
    for i in range(1, n):
        x[i] = phi * x[i - 1] + e[i]
    return pd.Series(x, index=pd.date_range('2000-01-03', periods=n, freq='B'))


@pytest.fixture
def iid():
    """ Changes of a random walk """
    return _ar1(0.0)


def test_vol(iid):
    res = rolling_stats(iid, ['vol', 'rms_vol'], window=63)
    w = iid.iloc[-63:]
    assert np.isclose(res['vol'].iloc[-1], w.std() * np.sqrt(252.0))
    assert np.isclose(res['rms_vol'].iloc[-1], np.sqrt((w**2).mean() * 252.0))
    weekly = summary_stats(iid, 'vol', periods_per_year=52.0)
    assert np.isclose(weekly.iloc[0, 0], iid.std() * np.sqrt(52.0))  # params go through summary_stats


def test_riskmetrics_ewma_vol(iid):
    halflife = halflife_from_decay(0.94)
    assert np.isclose(halflife, 11.2, atol=0.01)
    res = rolling_stats(iid, 'rms_vol', halflife=halflife, periods_per_year=1.0)
    assert np.allclose(res['rms_vol'], np.sqrt((iid**2).ewm(alpha=0.06).mean()))  # 1 - lambda


def test_autocorr(iid):
    res = rolling_stats(iid, 'autocorr', window=50)
    assert np.isclose(res['autocorr'].iloc[-1], iid.iloc[-51:].autocorr())  # 50 pairs (t, t - 1)
    assert np.isclose(summary_stats(_ar1(-0.5), 'autocorr').iloc[0, 0], -0.5, atol=0.03)
    lag2 = summary_stats(_ar1(0.5), 'autocorr', lag=2).iloc[0, 0]
    assert np.isclose(lag2, 0.25, atol=0.04)  # phi^2


def test_variance_ratio_by_hand():
    x = pd.Series([1.0, -2.0, 0.5, 3.0, -1.0, 2.0, 0.0, -0.5])
    sums = x.rolling(3).sum().dropna()
    expected = sums.var() / (3 * x.var())
    res = summary_stats(x, ['variance_ratio', 'vr_zstat'], vr_horizon=3)[0]
    assert np.isclose(res['variance_ratio'], expected)
    assert np.isclose(res['vr_zstat'], (expected - 1.0) / np.sqrt(2.0 * 5 * 2 / (3.0 * 3 * 8)))


@pytest.mark.parametrize('phi, regime', [(0.0, 'random walk'), (-0.3, 'mean reverting'), (0.3, 'trending')])
def test_vr_and_hurst_regimes(phi, regime):
    """ Changes of a random walk, of a mean-reverting level and of a trending level """
    res = summary_stats(_ar1(phi), ['variance_ratio', 'vr_zstat', 'hurst'], vr_horizon=10)[0]
    if regime == 'random walk':
        assert abs(res['vr_zstat']) < 3.0
        assert np.isclose(res['variance_ratio'], 1.0, atol=0.1) and np.isclose(res['hurst'], 0.5, atol=0.05)
    elif regime == 'mean reverting':
        assert res['vr_zstat'] < -3.0 and res['variance_ratio'] < 0.9 and res['hurst'] < 0.45
    else:
        assert res['vr_zstat'] > 3.0 and res['variance_ratio'] > 1.1 and res['hurst'] > 0.55


def test_rolling_change_metrics_no_lookahead(iid):
    metrics = ['vol', 'autocorr', 'variance_ratio', 'hurst']
    full = rolling_stats(iid, metrics, window=100)
    cut = rolling_stats(iid.iloc[:400], metrics, window=100)
    pd.testing.assert_frame_equal(full.iloc[:400], cut)
    assert full['hurst'].iloc[:114].isna().all() and full['hurst'].iloc[115:].notna().all()  # 100 + 16 - 1


@pytest.mark.parametrize('kwargs, match', [(dict(lag=0), "lag must be"), (dict(vr_horizon=1), "vr_horizon must"),
                                           (dict(hurst_lags=(4, 4)), "hurst_lags must"),
                                           (dict(metrics='hurst', halflife=10.0), "Unknown EWM metrics")])
def test_change_metrics_errors(iid, kwargs, match):
    with pytest.raises(ValueError, match=match):
        rolling_stats(iid, **kwargs)


def test_halflife_from_decay_errors():
    with pytest.raises(ValueError, match="decay must be"):
        halflife_from_decay(1.0)


@pytest.fixture
def factors():
    """ y = 1 + 2 level - 0.5 slope + noise, 500 business days, with a NaN in y and one in slope """
    rng = np.random.default_rng(7)
    idx = pd.date_range('2022-01-03', periods=500, freq='B')
    x = pd.DataFrame({'level': rng.standard_normal(500).cumsum(), 'slope': rng.standard_normal(500)}, index=idx)
    y = (1.0 + 2.0 * x['level'] - 0.5 * x['slope'] + 0.1 * rng.standard_normal(500)).rename('fly')
    y.iloc[100], x.iloc[200, 1] = np.nan, np.nan
    return y, x


def _ols(y: pd.Series, x: pd.DataFrame) -> tuple[np.ndarray, np.ndarray]:
    """ Reference OLS with a constant: coefficients [alpha, betas] and residuals """
    a = np.column_stack([np.ones(len(x)), x.to_numpy()])
    coef = np.linalg.lstsq(a, y.to_numpy(), rcond=None)[0]
    return coef, y.to_numpy() - a @ coef


def test_regression_matches_lstsq(factors):
    y, x = factors
    res = rolling_regression(y, x, window=60)
    d = pd.concat([y, x], axis=1).dropna().iloc[-60:]
    coef, resid = _ols(d['fly'], d[['level', 'slope']])
    last = res.iloc[-1]
    assert np.allclose([last['alpha'], last['beta_level'], last['beta_slope']], coef)
    assert np.isclose(last['resid'], resid[-1])
    assert np.isclose(last['resid_std'], resid.std(ddof=1))  # In-window residuals, ddof=1
    assert np.isclose(last['r2'], 1.0 - resid.var() / d['fly'].var())
    assert np.isclose(last['resid_zscore'], resid[-1] / resid.std(ddof=1))


def test_regression_nan_rows_and_no_lookahead(factors):
    y, x = factors
    res = rolling_regression(y, x, window=60)
    assert res.index.equals(y.index)
    assert res.iloc[[100, 200]].isna().all().all()  # NaN in y or in x: no fit, NaN row
    assert res.iloc[:59].isna().all().all() and res.iloc[59:100].notna().all().all()
    cut = rolling_regression(y.iloc[:300], x.iloc[:300], window=60)
    pd.testing.assert_frame_equal(res.iloc[:300], cut)


def test_regression_fit_lag(factors):
    y, x = factors
    res, lagged = rolling_regression(y, x, window=60), rolling_regression(y, x, window=60, fit_lag=1)
    pd.testing.assert_series_equal(lagged['beta_level'].iloc[61:99], res['beta_level'].iloc[60:98],
                                   check_index=False)
    t = 80  # Out of sample: today's x with yesterday's fit
    expected = res['alpha'].iloc[t - 1] + res['beta_level'].iloc[t - 1] * x['level'].iloc[t] \
        + res['beta_slope'].iloc[t - 1] * x['slope'].iloc[t]
    assert np.isclose(lagged['fitted'].iloc[t], expected)


def test_univariate_beta_and_corr(factors):
    """ One x: beta = Cov(x, y) / Var(x), the hedge ratio. Same for expanding and EWM windows """
    y, x = factors
    y, lvl = y.dropna(), x['level'].reindex(y.dropna().index)
    for kwargs in (dict(window=60), dict(), dict(halflife=20.0)):
        res = rolling_regression(y, lvl, **kwargs)
        win = y.rolling(60) if 'window' in kwargs else (y.ewm(halflife=20.0) if kwargs else y.expanding())
        lwin = lvl.rolling(60) if 'window' in kwargs else (lvl.ewm(halflife=20.0) if kwargs else lvl.expanding())
        assert np.allclose(res['beta_level'], win.cov(lvl) / lwin.var(), equal_nan=True)
        corr = rolling_corr(y, lvl, **kwargs)['level']
        assert np.allclose(res['r2'], corr**2, equal_nan=True)  # One x: R2 = corr^2


def test_rolling_corr_columns(factors):
    y, x = factors
    res = rolling_corr(y, x, window=60)
    assert list(res.columns) == ['level', 'slope'] and res.index.equals(y.index)
    w = pd.concat([y, x['slope']], axis=1).iloc[-60:].dropna()
    assert np.isclose(res['slope'].iloc[-1], w['fly'].corr(w['slope']))


def test_regression_singular():
    """ Constant or collinear x: NaN betas, not an error or garbage """
    idx = pd.date_range('2022-01-03', periods=50, freq='B')
    y = pd.Series(np.arange(50.0), index=idx)
    const = rolling_regression(y, pd.Series(1.0, index=idx, name='c'), window=20)
    assert const['beta_c'].isna().all() and const['resid_zscore'].isna().all()
    collinear = pd.DataFrame({'a': np.sin(np.arange(50.0)), 'b': 2.0 * np.sin(np.arange(50.0))}, index=idx)
    assert rolling_regression(y, collinear, window=20)[['beta_a', 'beta_b']].isna().all().all()


def test_regression_errors(factors):
    y, x = factors
    with pytest.raises(ValueError, match="fit_lag must be"):
        rolling_regression(y, x, fit_lag=-1)
    with pytest.raises(ValueError, match="exclusive"):
        rolling_corr(y, x, window=10, halflife=5.0)
