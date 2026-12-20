import pandas as pd
import pytest
from sdevpy.backtesting import engine, plotting


@pytest.fixture(autouse=True)
def _no_display(monkeypatch):
    plotting.plt.switch_backend("Agg")
    monkeypatch.setattr(plotting.plt, "show", lambda: None)
    yield
    plotting.plt.close('all')


@pytest.fixture
def bt():
    idx = pd.bdate_range('2024-01-01', periods=5)
    close = pd.Series([100.0, 110.0, 99.0, 105.0, 108.0], index=idx)
    return engine.run_backtest(close, pd.Series([1.0, 0.0, 1.0, 1.0, 0.0], index=idx))


def test_plot_equity_new_axes(bt):
    ax = plotting.plot_equity(bt, "My Strategy", "My Title")
    assert ax.get_title() == "My Title"
    assert [line.get_label() for line in ax.get_lines()] == ["Buy & Hold (Benchmark)", "My Strategy"]
    assert list(ax.get_lines()[1].get_ydata()) == bt['Strategy_Equity'].tolist()
    assert ax.get_legend() is not None


def test_plot_equity_on_given_axes(bt):
    _, axes = plotting.plt.subplots(2, 1)
    ax = plotting.plot_equity(bt, ax=axes[1])
    assert ax is axes[1]
    assert len(axes[1].get_lines()) == 2 and len(axes[0].get_lines()) == 0
