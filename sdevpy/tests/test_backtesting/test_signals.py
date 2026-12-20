import numpy as np
import pandas as pd
import pytest
from sdevpy.backtesting import signals


def _series(values):
    return pd.Series(values, index=pd.bdate_range('2024-01-01', periods=len(values)), dtype=float)


######### sma_crossover ###########################################################################
@pytest.mark.parametrize("long_only, expected", [(True, [np.nan, 1, 1, 0, 0]), (False, [np.nan, 1, 1, -1, -1])])
def test_sma_crossover_by_hand(long_only, expected):
    """ SMA1 = close, SMA2 = [nan, 1.5, 2.5, 2.5, 1.5]: above on dates 1-2, below on 3-4 """
    close = _series([1.0, 2.0, 3.0, 2.0, 1.0])
    signal = signals.sma_crossover(close, 1, 2, long_only)
    np.testing.assert_array_equal(signal, expected)
    pd.testing.assert_index_equal(signal.index, close.index)


@pytest.mark.parametrize("long_only", [True, False])
def test_sma_crossover_nan_during_warm_up(long_only):
    close = _series(np.linspace(100.0, 50.0, 30))  # Falling: short SMA below long SMA
    signal = signals.sma_crossover(close, 5, 20, long_only)
    assert signal.iloc[:19].isna().all()
    assert (signal.iloc[19:] == (0.0 if long_only else -1.0)).all()


def test_sma_crossover_nan_over_a_data_gap():
    """ A missing close leaves the long SMA undefined for long_window dates: so is the signal """
    close = _series(np.linspace(50.0, 100.0, 30))
    close.iloc[25] = np.nan
    for long_only in (True, False):
        signal = signals.sma_crossover(close, 2, 3, long_only)
        assert signal.iloc[25:28].isna().all()
        assert (signal.iloc[2:25] == 1.0).all() and signal.iloc[28] == 1.0


def test_sma_crossover_rising_is_long():
    signal = signals.sma_crossover(_series(np.linspace(50.0, 100.0, 30)), 5, 20)
    assert (signal.iloc[19:] == 1.0).all()


######### zscore_band #############################################################################
def test_zscore_band_by_hand():
    """ entry 2, exit 0.5: long below -2 until above -0.5, short above 2 until below 0.5 """
    z = _series([0.0, -2.5, -1.5, -0.6, -0.4, 0.3, 2.1, 1.0, 0.6, 0.4, -3.0])
    expected = [0, 1, 1, 1, 0, 0, -1, -1, -1, 0, 1]
    np.testing.assert_array_equal(signals.zscore_band(z, 2.0, 0.5), expected)


def test_zscore_band_long_only():
    z = _series([0.0, -2.5, -0.4, 2.1, 0.4, -3.0])
    np.testing.assert_array_equal(signals.zscore_band(z, 2.0, 0.5, long_only=True), [0, 1, 0, 0, 0, 1])


def test_zscore_band_reverses_in_one_step():
    np.testing.assert_array_equal(signals.zscore_band(_series([-2.5, 2.5, -2.5]), 2.0, 0.5), [1, -1, 1])


def test_zscore_band_exit_past_the_band():
    """ From long to between exit and entry on the other side: flat, not short """
    np.testing.assert_array_equal(signals.zscore_band(_series([-2.5, 1.0]), 2.0, 0.5), [1, 0])


def test_zscore_band_nan_during_warm_up():
    """ Undefined until the z-score first is, flat on a later NaN """
    z = _series([np.nan, np.nan, 0.0, -2.5, np.nan, -1.5])
    for long_only in (False, True):
        np.testing.assert_array_equal(signals.zscore_band(z, 2.0, 0.5, long_only), [np.nan, np.nan, 0, 1, 0, 0])


def test_zscore_band_flat_on_nan():
    """ NaN closes the position, and it is not reopened until the next entry """
    z = _series([-2.5, np.nan, -1.5, -2.5, np.nan, 2.5])
    np.testing.assert_array_equal(signals.zscore_band(z, 2.0, 0.5), [1, 0, 0, 1, 0, -1])


def test_zscore_band_zero_exit_holds_to_the_mean():
    z = _series([-2.5, -0.01, 0.0, 2.5, 0.01, 0.0])
    np.testing.assert_array_equal(signals.zscore_band(z, 2.0, 0.0), [1, 1, 0, -1, -1, 0])


def test_zscore_band_on_the_entry_level_does_not_enter():
    np.testing.assert_array_equal(signals.zscore_band(_series([-2.0, 2.0]), 2.0, 0.5), [0, 0])


@pytest.mark.parametrize("entry, exit", [(2.0, 2.0), (2.0, 3.0), (2.0, -0.5)])
def test_zscore_band_invalid_bands(entry, exit):
    with pytest.raises(ValueError, match="Expected 0 <= exit < entry"):
        signals.zscore_band(_series([0.0]), entry, exit)


def test_zscore_band_random_path_is_consistent():
    """ On a random path: positions in {-1, 0, 1}, long only below -exit, short only above exit,
        and every change of position happens on a crossing of a band """
    rng = np.random.default_rng(0)
    z = _series(np.cumsum(rng.normal(0.0, 0.5, 2000)) % 6.0 - 3.0)
    entry, exit = 1.5, 0.3
    s = signals.zscore_band(z, entry, exit)
    assert set(s.unique()) <= {-1.0, 0.0, 1.0}
    assert (z[s == 1.0] < -exit).all() and (z[s == -1.0] > exit).all()
    changed = s.diff().fillna(s.iloc[0]) != 0.0
    at_band = (z < -entry) | (z > entry) | (z >= -exit) | (z <= exit)
    assert at_band[changed].all()
    np.testing.assert_array_equal(signals.zscore_band(z, entry, exit, long_only=True), s.clip(lower=0.0))


######### latch ###################################################################################
def test_latch():
    enter = _series([0, 1, 0, 0, 1, 1, 0]).astype(bool)
    leave = _series([1, 0, 0, 1, 1, 0, 0]).astype(bool)
    np.testing.assert_array_equal(signals.latch(enter, leave), [0, 1, 1, 0, 1, 1, 1])
