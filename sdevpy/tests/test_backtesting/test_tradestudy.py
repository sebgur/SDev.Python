import numpy as np
import pandas as pd
import pytest
from sdevpy.backtesting.tradestudy import backtest_one_trade


EXPECTED_KEYS = [
    '2D Realized Rtns from Trade Date in SD',
    '5D Realized Rtns from Trade Date in SD',
    '10D Realized Rtns from Trade Date in SD',
    '2D max draw down in SD',
    '5D max draw down in SD',
    '10D max draw down in SD',
    'basket stdev on Trade Date',
]


def _make_df(from_date, now_date):
    """ Linear drift + constant second asset. """
    dates = pd.bdate_range(from_date, now_date)
    n = len(dates)
    col1 = np.arange(n, dtype=float)
    col2 = np.ones(n, dtype=float)
    df = pd.DataFrame({'A': col1, 'B': col2}, index=dates.strftime('%Y-%m-%d'))
    return df


def test_return_keys():
    from_date, trade_date, now_date = '2022-01-03', '2022-03-01', '2022-06-01'
    df = _make_df(from_date, now_date)
    result = backtest_one_trade(from_date, trade_date, now_date, df, [1.0, 0.0], 1)
    assert set(result.keys()) == set(EXPECTED_KEYS)


def test_short_flips_returns():
    from_date, trade_date, now_date = '2022-01-03', '2022-03-01', '2022-06-01'
    df = _make_df(from_date, now_date)
    r_buy = backtest_one_trade(from_date, trade_date, now_date, df, [1.0, 0.0], 1)
    r_sell = backtest_one_trade(from_date, trade_date, now_date, df, [1.0, 0.0], -1)
    for key in ['2D Realized Rtns from Trade Date in SD',
                '5D Realized Rtns from Trade Date in SD',
                '10D Realized Rtns from Trade Date in SD']:
        assert np.isclose(r_buy[key], -r_sell[key])


def test_draw_down_nonpositive():
    from_date, trade_date, now_date = '2022-01-03', '2022-03-01', '2022-06-01'
    df = _make_df(from_date, now_date)
    for direction in [1, -1]:
        result = backtest_one_trade(from_date, trade_date, now_date, df, [1.0, 0.0], direction)
        for key in ['2D max draw down in SD', '5D max draw down in SD', '10D max draw down in SD']:
            assert result[key] <= 0.0


def test_stdev_is_positive():
    from_date, trade_date, now_date = '2022-01-03', '2022-03-01', '2022-06-01'
    df = _make_df(from_date, now_date)
    result = backtest_one_trade(from_date, trade_date, now_date, df, [1.0, 0.0], 1)
    assert result['basket stdev on Trade Date'] > 0.0


def test_drawdown_by_direction():
    """ Rising basket: a long never loses (drawdown 0), a short's worst point is the basket's high, which is
        the end of each horizon here, so its drawdown equals its realized return """
    from_date, trade_date, now_date = '2022-01-03', '2022-03-01', '2022-06-01'
    df = _make_df(from_date, now_date)
    r_buy = backtest_one_trade(from_date, trade_date, now_date, df, [1.0, 0.0], 1)
    r_sell = backtest_one_trade(from_date, trade_date, now_date, df, [1.0, 0.0], -1)
    for days in (2, 5, 10):
        drawdown = r_sell[f'{days}D max draw down in SD']
        assert r_buy[f'{days}D max draw down in SD'] == 0.0
        assert drawdown < 0.0
        assert np.isclose(drawdown, r_sell[f'{days}D Realized Rtns from Trade Date in SD'])


@pytest.mark.parametrize("direction", [0, 2, -0.5])
def test_rejects_invalid_direction(direction):
    df = _make_df('2022-01-03', '2022-06-01')
    with pytest.raises(ValueError, match="Expected direction"):
        backtest_one_trade('2022-01-03', '2022-03-01', '2022-06-01', df, [1.0, 0.0], direction)
