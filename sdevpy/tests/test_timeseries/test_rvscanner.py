import numpy as np
import pandas as pd
import pytest
from sdevpy.timeseries import meanreversion as mr
from sdevpy.timeseries.rvscanner import scan, scan_series


def _ar1_level(phi: float, n: int = 1000, seed: int = 3) -> np.ndarray:
    """ Level x(t) = phi x(t-1) + e(t): OU-like for phi < 1, random walk for phi = 1 """
    rng = np.random.default_rng(seed)
    e = rng.standard_normal(n)
    x = np.zeros(n)
    for i in range(1, n):
        x[i] = phi * x[i - 1] + e[i]
    return x


@pytest.fixture
def levels():
    idx = pd.date_range('2022-01-03', periods=1000, freq='B')
    df = pd.DataFrame({'ou': 10.0 + _ar1_level(0.9), 'rw': 50.0 + _ar1_level(1.0)}, index=idx)
    df.iloc[:3, 0] = np.nan  # Leading NaNs are dropped
    return df


def test_scan_series_values(levels):
    s = levels['ou']
    row = scan_series(s, windows=(21, 63), vol_window=21, mr_window=250)
    tail = s.iloc[-63:]
    assert row['Level'] == s.iloc[-1]
    assert np.isclose(row['Chg 21'], s.iloc[-1] - s.iloc[-22])
    assert np.isclose(row['Z 63'], (tail.iloc[-1] - tail.mean()) / tail.std())
    assert np.isclose(row['Pct 63'], tail.rank(pct=True).iloc[-1])
    assert np.isclose(row['Vol'], s.diff().iloc[-21:].std() * np.sqrt(252.0))
    fit = mr.compute_mean_reversion_params(s.iloc[-251:])
    assert np.isclose(row['Half Life'], fit['Half Life']) and np.isclose(row['OU Z'], fit['Z-Score'])
    assert np.isclose(row['MR per day'], -fit['MR Rate'] * (fit['MR Level'] - s.iloc[-1]))


def test_scan_regimes(levels):
    """ OU level (phi 0.9, half-life ln2 / -ln 0.9 = 6.6 days) against a random walk, over the whole sample """
    table = scan(levels, mr_window=990)
    ou, rw = table.loc['ou'], table.loc['rw']
    assert np.isclose(ou['Half Life'], np.log(2.0) / -np.log(0.9), rtol=0.3)
    assert ou['DF p-value'] < 0.01 and ou['VR'] < 0.7 and ou['Hurst'] < 0.4
    assert rw['DF p-value'] > 0.05 and np.isclose(rw['Hurst'], 0.5, atol=0.1)
    assert np.sign(ou['MR per day']) == np.sign(ou['MR Level'] - ou['Level'])  # Towards the mean


def test_scan_sort(levels):
    df = levels.assign(flat=np.r_[np.zeros(999), 5.0])  # Last point far above the rest: largest |Z 252|
    table = scan(df, sort_by='Z 252')
    assert table.index[0] == 'flat'
    assert list(table.columns[:4]) == ['Level', 'Chg 63', 'Z 63', 'Pct 63']
    with pytest.raises(ValueError, match="Unknown sort_by"):
        scan(levels, sort_by='Z 21')


def test_scan_series_too_short(levels):
    with pytest.raises(ValueError, match="expected at least 253"):
        scan_series(levels['ou'].iloc[:200])


def test_scan_carry(levels):
    ramp = np.linspace(1.0, 2.0, len(levels))
    carry = pd.DataFrame({col: ramp for col in levels.columns}, index=levels.index)
    table = scan(levels, carry=carry, carry_horizon=0.25)
    assert np.allclose(table['Carry'], 2.0)  # Value at the last date
    assert np.allclose(table['Carry/Risk'], 2.0 / (table['Vol'] * 0.5))
    assert list(table.columns).index('Carry') == list(table.columns).index('Vol') + 1
    with pytest.raises(ValueError, match="carry misses"):
        scan(levels, carry=carry[['ou']], carry_horizon=0.25)
    with pytest.raises(ValueError, match="carry_horizon > 0"):
        scan(levels, carry=carry)
