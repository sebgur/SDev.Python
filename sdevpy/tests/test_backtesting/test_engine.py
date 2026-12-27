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




######### run_units_backtest ######################################################################
def _random_book(n_assets, n_dates=60):
    """ Random prices and units (long, short and flat), changing every 5 dates """
    rng = np.random.default_rng(4)
    index, names = pd.bdate_range('2024-01-01', periods=n_dates), list('ABC')[:n_assets]
    prices = 50.0 * np.exp(np.cumsum(rng.normal(0.0, 0.02, (n_dates, n_assets)), axis=0))
    units = np.repeat(rng.integers(-3, 4, (n_dates // 5, n_assets)), 5, axis=0).astype(float)
    return pd.DataFrame(prices, index, names), pd.DataFrame(units, index, names)


def test_units_by_hand():
    """ Long 2 A, short 4 B at the 2nd close: P&L 2 x 1 + 4 x 1 = 6, then -4 x 2 = -8. Commission 1% of
        the 42 traded on entry and of the 48 traded on exit """
    prices = pd.DataFrame({'A': _series([10.0, 11.0, 12.0, 12.0]), 'B': _series([5.0, 5.0, 4.0, 6.0])})
    units = pd.DataFrame({'A': _series([0.0, 2.0, 2.0, 0.0]), 'B': _series([0.0, -4.0, -4.0, 0.0])})
    bt = engine.run_units_backtest(prices, units, commission=0.01, initial_capital=100.0)
    np.testing.assert_allclose(bt['Strategy_Equity'], [100.0, 99.58, 105.58, 97.10], rtol=1e-14)
    np.testing.assert_allclose(bt['Traded'], [0.0, 42.0, 0.0, 48.0], rtol=1e-15)
    np.testing.assert_allclose(bt['Gross'], [0.0, 42.0, 40.0, 0.0], rtol=1e-15)
    np.testing.assert_allclose(bt['Net'], [0.0, 2.0, 8.0, 0.0], rtol=1e-15)
    np.testing.assert_allclose(bt['Cash'], [100.0, 97.58, 97.58, 97.10], rtol=1e-14)


@pytest.mark.parametrize('n_assets', [2, 3])
def test_units_cash_recursion(n_assets):
    """ Same as rolling the cash account date by date, with time-dependent rate and commission """
    prices, units = _random_book(n_assets)
    rf = pd.Series(np.linspace(0.0, 0.05, len(prices)), index=prices.index)
    bt = engine.run_units_backtest(prices, units, rf, 0.001, 1000.0)
    drf, cash, held, expected = engine.daily_rate(rf), 1000.0, np.zeros(n_assets), []
    for i in range(len(prices)):
        price, trade = prices.iloc[i].to_numpy(), units.iloc[i].to_numpy() - held
        interest = cash * drf.iloc[i] if i > 0 else 0.0
        cash += interest - trade @ price - 0.001 * np.abs(trade) @ price
        held = units.iloc[i].to_numpy()
        expected.append(cash + held @ price)

    np.testing.assert_allclose(bt['Strategy_Equity'], expected, rtol=1e-12)
    pd.testing.assert_series_equal(bt['Strategy_Return'], bt['Strategy_Equity'].pct_change(), check_names=False)
    pd.testing.assert_series_equal(bt['Drawdown'], metrics.drawdown(bt['Strategy_Equity']), check_names=False)


def test_units_match_run_backtest():
    """ Long / flat on one asset, all the equity invested at each entry: same as run_backtest. Not true for
        shorts: run_backtest keeps the exposure at -1 x equity every day, here the units are constant """
    prices, _ = _random_book(2)
    close = prices['A']
    signal = pd.Series(np.repeat([0.0, 1.0, 0.0, 1.0], 15), index=close.index)
    ref = engine.run_backtest(close, signal, 0.03, initial_capital=100.0)
    entries = signal != signal.shift(1)
    units = signal * (ref['Strategy_Equity'] / close).where(entries).ffill()
    bt = engine.run_units_backtest(close.to_frame(), units.to_frame('A'), 0.03, initial_capital=100.0)
    np.testing.assert_allclose(bt['Strategy_Equity'], ref['Strategy_Equity'], rtol=1e-13)


def test_units_cash_earns_risk_free():
    """ No holdings: the capital grows at the rate from the 2nd date on """
    prices, units = _random_book(2, 5)
    bt = engine.run_units_backtest(prices, 0.0 * units, 0.04, initial_capital=10.0)
    drf = engine.daily_rate(0.04)
    np.testing.assert_allclose(bt['Strategy_Equity'], 10.0 * (1.0 + drf) ** np.arange(5), rtol=1e-14)
    assert np.isnan(bt['Strategy_Return'].iloc[0])


def test_units_inception_trade():
    """ In cash before start: trades into units[start] at that close and pays the commission there """
    prices = pd.DataFrame({'A': _series([80.0, 100.0, 110.0]), 'B': _series([40.0, 50.0, 50.0])})
    units = pd.DataFrame({'A': _series([1.0] * 3), 'B': _series([-1.0] * 3)})
    bt = engine.run_units_backtest(prices, units, commission=0.01, initial_capital=100.0, start=prices.index[1])
    pd.testing.assert_index_equal(bt.index, prices.index[1:])
    np.testing.assert_allclose(bt['Traded'], [150.0, 0.0], rtol=1e-15)
    np.testing.assert_allclose(bt['Strategy_Equity'], [98.5, 108.5], rtol=1e-14)


def test_units_window_is_backtest_of_the_slice():
    prices, units = _random_book(3)
    start, end = prices.index[12], prices.index[40]
    bt = engine.run_units_backtest(prices, units, 0.02, 0.001, 1000.0, start=start, end=end)
    ref = engine.run_units_backtest(prices[start:end], units[start:end], 0.02, 0.001, 1000.0)
    pd.testing.assert_frame_equal(bt, ref)
    assert bt.index[0] == start and bt.index[-1] == end


def test_units_raises():
    prices, units = _random_book(2, 5)
    with pytest.raises(ValueError, match="No dates in the evaluation window"):
        engine.run_units_backtest(prices, units, start='2025-01-01')
    with pytest.raises(ValueError, match="different dates or assets"):
        engine.run_units_backtest(prices, units.iloc[1:])
    with pytest.raises(ValueError, match="different dates or assets"):
        engine.run_units_backtest(prices, units[['B', 'A']])
    for undefined in (prices, units):
        saved, undefined.iloc[2, 1] = undefined.iloc[2, 1], np.nan
        with pytest.raises(ValueError, match="undefined in the evaluation window from 2024-01-01"):
            engine.run_units_backtest(prices, units)
        undefined.iloc[2, 1] = saved
