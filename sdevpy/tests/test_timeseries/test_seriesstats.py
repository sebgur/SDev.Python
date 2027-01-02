import numpy as np
import pandas as pd
import pytest
from scipy import stats as sps
from sdevpy.timeseries.seriesstats import rolling_stats, summary_stats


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
