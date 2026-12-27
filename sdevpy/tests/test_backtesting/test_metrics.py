import numpy as np
import pandas as pd
import pytest
from sdevpy.backtesting import engine, metrics


def _series(values):
    return pd.Series(values, index=pd.bdate_range('2024-01-01', periods=len(values)), dtype=float)


######### annualized_sharpe #######################################################################
def test_sharpe_by_hand():
    """ Returns 1% and 3%: mean 2%, sample stdev sqrt(2)%, Sharpe sqrt(2) a day """
    returns = _series([0.01, 0.03])
    assert metrics.annualized_sharpe(returns) == pytest.approx(np.sqrt(2.0) * np.sqrt(252.0), rel=1e-12)
    assert metrics.annualized_sharpe(returns, yearly_days=1) == pytest.approx(np.sqrt(2.0), rel=1e-12)


def test_sharpe_on_excess_returns():
    rng = np.random.default_rng(1)
    returns = _series(rng.normal(0.001, 0.01, 500))
    drf = _series(rng.uniform(0.0, 0.0002, 500))
    excess = returns - drf
    assert metrics.annualized_sharpe(returns, drf) == pytest.approx(metrics.annualized_sharpe(excess), rel=1e-12)
    assert metrics.annualized_sharpe(returns + 0.0005, 0.0005) == pytest.approx(metrics.annualized_sharpe(returns),
                                                                               rel=1e-10)


def test_sharpe_skips_nan():
    returns = _series([np.nan, 0.01, 0.03])
    assert metrics.annualized_sharpe(returns) == pytest.approx(metrics.annualized_sharpe(returns.iloc[1:]),
                                                               rel=1e-15)


######### drawdown ################################################################################
def test_drawdown_by_hand():
    equity = _series([1.0, 2.0, 1.5, 3.0, 2.4])
    np.testing.assert_allclose(metrics.drawdown(equity), [0.0, 0.0, -0.25, 0.0, -0.2], atol=1e-15)


######### summary #################################################################################
@pytest.fixture
def bt():
    """ Long on days 1-2 (+10%, then -10%), flat on days 3-4, no rate, 0.1% commission per unit traded """
    close = _series([100.0, 110.0, 99.0, 99.0, 108.9])
    return engine.run_backtest(close, _series([1.0, 1.0, 0.0, 0.0, 0.0]), commission=0.001,
                               initial_capital=1000.0)


def test_summary(bt):
    c = 0.001
    final = 1000.0 * (1.1 - c) * 0.9 * (1.0 - c)  # Entry and exit commissions
    stats = metrics.summary(bt)
    assert stats['Final Equity'] == pytest.approx(final, rel=1e-14)
    assert stats['Strategy Return'] == pytest.approx(final / 1000.0 - 1.0, rel=1e-12)
    assert stats['Benchmark Return'] == pytest.approx(0.089, rel=1e-12)
    assert stats['Max Drawdown'] == pytest.approx(0.9 * (1.0 - c) - 1.0, rel=1e-12)
    assert stats['Exposure'] == pytest.approx(2.0 / 4.0)
    assert stats['Trades'] == 2 and isinstance(stats['Trades'], int)
    assert stats['Strategy Sharpe'] == pytest.approx(metrics.annualized_sharpe(bt['Strategy_Return']), rel=1e-14)
    assert stats['Benchmark Sharpe'] == pytest.approx(metrics.annualized_sharpe(bt['Market_Return']), rel=1e-14)


def test_print_summary(bt, capsys):
    metrics.print_summary(metrics.summary(bt), "Test")
    out = capsys.readouterr().out.splitlines()
    assert out[0] == "<><><><> Test <><><><>"
    lines = {line.split(':')[0]: line.split(':', 1)[1].strip() for line in out[1:]}
    assert lines['Final Equity'] == "988.11"
    assert lines['Benchmark Return'] == "8.90%"
    assert lines['Exposure'] == "50.00%"
    assert lines['Trades'] == "2"
    assert lines['Strategy Sharpe'].count('.') == 1 and len(lines['Strategy Sharpe'].split('.')[1]) == 4


def test_summary_without_benchmark():
    """ Units backtest: holdings after the 2nd and 3rd closes, so 2 of the 3 periods are invested """
    prices = pd.DataFrame({'A': _series([10.0, 11.0, 12.0, 12.0]), 'B': _series([5.0, 5.0, 4.0, 6.0])})
    units = pd.DataFrame({'A': _series([0.0, 2.0, 2.0, 0.0]), 'B': _series([0.0, -4.0, -4.0, 0.0])})
    bt = engine.run_units_backtest(prices, units, 0.0, 0.01, 100.0)
    stats = metrics.summary(bt)
    assert list(stats) == ['Final Equity', 'Strategy Return', 'Strategy Sharpe', 'Max Drawdown', 'Exposure', 'Trades']
    assert stats['Final Equity'] == pytest.approx(97.10, rel=1e-14)
    assert stats['Strategy Return'] == pytest.approx(-0.029, rel=1e-12)
    assert stats['Strategy Sharpe'] == pytest.approx(metrics.annualized_sharpe(bt['Strategy_Return']), rel=1e-14)
    assert stats['Max Drawdown'] == pytest.approx(97.10 / 105.58 - 1.0, rel=1e-12)
    assert stats['Exposure'] == pytest.approx(2.0 / 3.0)
    assert stats['Trades'] == 2
