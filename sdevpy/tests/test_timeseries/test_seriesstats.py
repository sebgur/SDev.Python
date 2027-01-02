import numpy as np
import pandas as pd
import pytest
from scipy import stats as sps
from sdevpy.timeseries.seriesstats import rolling_stats, summary_stats, halflife_from_decay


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
