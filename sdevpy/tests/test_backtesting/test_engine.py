import numpy as np
import pandas as pd
import pytest
from sdevpy.backtesting import engine, metrics


def _series(values, start='2024-01-01'):
    return pd.Series(values, index=pd.bdate_range(start, periods=len(values)), dtype=float)


######### daily_rate ##############################################################################
def test_daily_rate_compounds_to_yearly():
    d = engine.daily_rate(0.05)
    assert (1.0 + d) ** 252 == pytest.approx(1.05, rel=1e-14)
    assert engine.daily_rate(0.0) == 0.0
    assert (1.0 + engine.daily_rate(0.05, yearly_days=365)) ** 365 == pytest.approx(1.05, rel=1e-14)


def test_daily_rate_series():
    rates = _series([0.0, 0.05])
    np.testing.assert_allclose(engine.daily_rate(rates), [0.0, engine.daily_rate(0.05)], rtol=1e-15)


######### run_backtest ############################################################################
def test_position_is_previous_signal():
    """ Signal observed at t's close, held from t+1 """
    close = _series([100.0, 110.0, 99.0, 99.0])
    bt = engine.run_backtest(close, _series([1.0, 0.0, -1.0, 1.0]))
    np.testing.assert_array_equal(bt['Position'], [0.0, 1.0, 0.0, -1.0])


def test_long_one_day_earns_that_day():
    """ Long from day 0's close to day 1's close: +10%, then flat """
    close = _series([100.0, 110.0, 99.0, 99.0])
    bt = engine.run_backtest(close, _series([1.0, 0.0, 0.0, 0.0]), initial_capital=1000.0)
    assert np.isnan(bt['Strategy_Return'].iloc[0])
    np.testing.assert_allclose(bt['Strategy_Return'].iloc[1:], [0.1, 0.0, 0.0], atol=1e-15)
    np.testing.assert_allclose(bt['Strategy_Equity'], [1000.0, 1100.0, 1100.0, 1100.0], rtol=1e-15)


def test_last_signal_not_used():
    """ No look-ahead: the last date's signal is never held """
    close = _series([100.0, 105.0, 95.0, 120.0])
    bt1 = engine.run_backtest(close, _series([1.0, -1.0, 0.0, 1.0]), 0.02, 0.001)
    bt2 = engine.run_backtest(close, _series([1.0, -1.0, 0.0, -1.0]), 0.02, 0.001)
    pd.testing.assert_series_equal(bt1['Strategy_Equity'], bt2['Strategy_Equity'])


def test_first_date():
    close = _series([100.0, 101.0, 102.0])
    bt = engine.run_backtest(close, _series([1.0, 1.0, 1.0]), 0.03, 0.001, initial_capital=500.0)
    first = bt.iloc[0]
    assert first['Position'] == 0.0 and first['Trades'] == 0.0
    assert np.isnan(first['Market_Return']) and np.isnan(first['Strategy_Return'])
    assert first['Strategy_Equity'] == 500.0 and first['Benchmark_Equity'] == 500.0
    assert first['Drawdown'] == 0.0


def test_flat_earns_risk_free():
    rf = 0.04
    close = _series([100.0, 90.0, 120.0, 80.0, 100.0])
    bt = engine.run_backtest(close, _series([0.0] * 5), rf)
    drf = engine.daily_rate(rf)
    np.testing.assert_allclose(bt['Strategy_Return'].iloc[1:], drf, rtol=1e-15)
    assert bt['Strategy_Equity'].iloc[-1] == pytest.approx((1.0 + drf) ** 4, rel=1e-14)


def test_long_without_cost_is_benchmark():
    close = _series([100.0, 90.0, 120.0, 80.0, 100.0])
    bt = engine.run_backtest(close, _series([1.0] * 5), 0.04, initial_capital=10.0)
    np.testing.assert_allclose(bt['Strategy_Equity'], bt['Benchmark_Equity'], rtol=1e-15)
    assert bt['Benchmark_Equity'].iloc[-1] == pytest.approx(10.0, rel=1e-14)


def test_short_earns_minus_market_plus_twice_rate():
    """ Short: -market return, plus the rate on the cash and on the short sale proceeds """
    rf = 0.04
    close = _series([100.0, 90.0, 120.0])
    bt = engine.run_backtest(close, _series([-1.0] * 3), rf)
    drf = engine.daily_rate(rf)
    expected = -bt['Market_Return'].iloc[1:] + 2.0 * drf
    np.testing.assert_allclose(bt['Strategy_Return'].iloc[1:], expected, rtol=1e-14)


def test_commission_on_traded_notional():
    """ Flat -> long trades 1, long -> short trades 2, short -> short trades 0 """
    c = 0.001
    close = _series([100.0] * 5)
    bt = engine.run_backtest(close, _series([1.0, -1.0, -1.0, 0.0, 0.0]), commission=c)
    np.testing.assert_array_equal(bt['Trades'], [0.0, 1.0, 2.0, 0.0, 1.0])
    np.testing.assert_allclose(bt['Strategy_Return'].iloc[1:], [-c, -2.0 * c, 0.0, -c], atol=1e-18)


def test_fractional_position():
    """ Half invested: half the market return, the rate on the other half """
    rf = 0.04
    close = _series([100.0, 110.0])
    bt = engine.run_backtest(close, _series([0.5, 0.5]), rf)
    assert bt['Strategy_Return'].iloc[1] == pytest.approx(0.5 * 0.1 + 0.5 * engine.daily_rate(rf), rel=1e-14)


def test_time_dependent_rate():
    rf = _series([0.0, 0.0, 0.10])
    bt = engine.run_backtest(_series([100.0] * 3), _series([0.0] * 3), rf)
    np.testing.assert_allclose(bt['Strategy_Return'].iloc[1:], [0.0, engine.daily_rate(0.10)], rtol=1e-15)


def test_drawdown_column():
    close = _series([100.0, 120.0, 90.0, 130.0, 117.0])
    bt = engine.run_backtest(close, _series([1.0] * 5))
    pd.testing.assert_series_equal(bt['Drawdown'], metrics.drawdown(bt['Strategy_Equity']), check_names=False)
    assert (bt['Drawdown'] <= 0.0).all()


######### Evaluation window #######################################################################
def test_window_starts_at_first_defined_signal():
    """ Warm-up dates are dropped for strategy and benchmark: both start from the capital on 2nd date """
    close = _series([100.0, 50.0, 100.0, 110.0])
    bt = engine.run_backtest(close, _series([np.nan, 1.0, 1.0, 1.0]), initial_capital=10.0)
    pd.testing.assert_index_equal(bt.index, close.index[1:])
    assert bt['Benchmark_Equity'].iloc[0] == 10.0 and bt['Strategy_Equity'].iloc[0] == 10.0
    assert bt['Benchmark_Equity'].iloc[-1] == pytest.approx(22.0, rel=1e-14)


def test_window_start_end_included():
    close = _series(np.linspace(100.0, 110.0, 10))
    bt = engine.run_backtest(close, _series([1.0] * 10), start=close.index[2], end=close.index[6])
    assert bt.index[0] == close.index[2] and bt.index[-1] == close.index[6]
    assert len(bt) == 5


def test_window_accepts_date_strings():
    close = _series(np.linspace(100.0, 110.0, 10))  # 2024-01-01 to 2024-01-12, business days
    bt = engine.run_backtest(close, _series([1.0] * 10), start='2024-01-03', end='2024-01-09')
    assert bt.index[0] == pd.Timestamp('2024-01-03') and bt.index[-1] == pd.Timestamp('2024-01-09')


def test_window_is_backtest_of_the_slice():
    """ Same as backtesting the sliced data, whatever came before start """
    rng = np.random.default_rng(2)
    close = _series(100.0 * np.exp(np.cumsum(rng.normal(0.0, 0.01, 50))))
    signal = _series(rng.choice([-1.0, 0.0, 1.0], 50))
    signal.iloc[:10] = np.nan
    rf = _series(rng.uniform(0.0, 0.05, 50))
    start, end = close.index[15], close.index[40]
    bt = engine.run_backtest(close, signal, rf, 0.001, 100.0, start=start, end=end)
    ref = engine.run_backtest(close[start:end], signal[start:end], rf[start:end], 0.001, 100.0)
    pd.testing.assert_frame_equal(bt, ref)


def test_window_inception_trade():
    """ In cash at the close of start, trades into Signal[start] there: commission on the next date """
    c = 0.001
    close = _series([100.0, 100.0, 100.0, 110.0])
    bt = engine.run_backtest(close, _series([1.0, 1.0, 1.0, 1.0]), commission=c, start=close.index[1])
    np.testing.assert_array_equal(bt['Position'], [0.0, 1.0, 1.0])
    np.testing.assert_array_equal(bt['Trades'], [0.0, 1.0, 0.0])
    np.testing.assert_allclose(bt['Strategy_Return'].iloc[1:], [-c, 0.1], rtol=1e-14)


def test_window_undefined_signal_raises():
    close = _series([100.0] * 5)
    with pytest.raises(ValueError, match="Signal undefined on 2024-01-02"):
        engine.run_backtest(close, _series([np.nan, np.nan, 1.0, 1.0, 1.0]), start=close.index[1])
    with pytest.raises(ValueError, match="Signal undefined on 2024-01-04"):
        engine.run_backtest(close, _series([1.0, 1.0, 1.0, np.nan, 1.0]))
    with pytest.raises(ValueError, match="Signal is never defined"):
        engine.run_backtest(close, _series([np.nan] * 5))


def test_window_empty_raises():
    close = _series([100.0] * 5)
    with pytest.raises(ValueError, match="No dates in the evaluation window"):
        engine.run_backtest(close, _series([1.0] * 5), start='2025-01-01')
