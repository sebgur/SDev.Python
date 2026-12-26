""" Vectorized daily backtest of one asset against cash.
Evaluation window
    Strategy and benchmark are both evaluated on [start, end] only. Inception is the close of start:
    the portfolio is in cash, trades into Signal[start] and pays its commission. The history before
    start is only there to warm up the signal, which must be defined (not NaN) from start on.
Timing
    The signal is observed at the close of date t and traded at that same close (idealized
    market-on-close fill), so the position earns from t+1: Position[t] = Signal[t-1].
Returns
    Strategy return = Position * Market return + (1 - Position) * daily risk-free rate
                      - |change in Position| * commission.
    Cash earns the risk-free rate, so flat days have zero excess return. A short position
    (Position < 0) also earns the rate on the short sale proceeds; borrow fees are ignored.
    The benchmark is buy-and-hold.
"""
import pandas as pd
from sdevpy.backtesting import metrics


def daily_rate(yearly_rate: float|pd.Series, yearly_days: int=252) -> float|pd.Series:
    """ Daily compounded equivalent of a yearly rate """
    return (1.0 + yearly_rate) ** (1.0 / yearly_days) - 1.0


def run_backtest(close: pd.Series, signal: pd.Series, rf: float|pd.Series=0.0, commission: float=0.0,
                 initial_capital: float=1.0, yearly_days: int=252, start=None, end=None) -> pd.DataFrame:
    """ Backtest a target position signal (see module docstring). rf: yearly risk-free rate, constant
        or per date. commission: cost per unit of traded notional. start, end: evaluation window, both
        included. start defaults to the first date where the signal is defined, end to the last date.
        Returns per-date columns on [start, end]: Position, Market/Strategy_Return, Trades,
        Benchmark/Strategy_Equity, Drawdown """
    df = pd.DataFrame({'Close': close, 'Signal': signal})
    if start is None:
        start = df['Signal'].first_valid_index()
        if start is None:
            raise ValueError("Signal is never defined")

    df = df.loc[start:end].copy()
    if df.empty:
        raise ValueError(f"No dates in the evaluation window [{start}, {end}]")

    undefined = df.index[df['Signal'].isna()]
    if len(undefined) > 0:
        raise ValueError(f"Signal undefined on {undefined[0]}, in the evaluation window from {start}: "
                         "start later or load more history")

    df['drf'] = daily_rate(rf, yearly_days)
    df['Position'] = df['Signal'].shift(1).fillna(0.0)
    df['Trades'] = df['Position'].diff().abs().fillna(0.0)
    df['Market_Return'] = df['Close'].pct_change()  # NaN on the first date
    df['Strategy_Return'] = (df['Position'] * df['Market_Return'] + (1.0 - df['Position']) * df['drf']
                            - df['Trades'] * commission)
    df['Benchmark_Equity'] = initial_capital * (1.0 + df['Market_Return'].fillna(0.0)).cumprod()
    df['Strategy_Equity'] = initial_capital * (1.0 + df['Strategy_Return'].fillna(0.0)).cumprod()
    df['Drawdown'] = metrics.drawdown(df['Strategy_Equity'])
    return df


def run_units_backtest(prices: pd.DataFrame, units: pd.DataFrame, rf: float|pd.Series=0.0, commission: float=0.0,
                       initial_capital: float=1.0, yearly_days: int=252, start=None, end=None) -> pd.DataFrame:
    """ Backtest of units held in several assets (columns of prices and units). units[t] is decided and traded
        at the close of t. Equity = cash + value of the holdings; trades and commissions are paid from cash, which
        earns rf (also on short sale proceeds, no borrow fee). start, end: evaluation window, both included.
        Returns per-date columns: Strategy_Equity, Strategy_Return, drf, Drawdown, Cash, Gross, Net, Traded """
    prices, units = prices.loc[start:end], units.loc[start:end]
    if prices.empty:
        raise ValueError(f"No dates in the evaluation window [{start}, {end}]")

    if not (prices.index.equals(units.index) and prices.columns.equals(units.columns)):
        raise ValueError("Prices and units have different dates or assets")

    if prices.isna().any(axis=None) or units.isna().any(axis=None):
        raise ValueError(f"Prices or units undefined in the evaluation window from {prices.index[0]}")

    trades = units.diff().fillna(units)  # Inception: from cash into units[start]
    traded = (trades.abs() * prices).sum(axis=1)
    flow = -(trades * prices).sum(axis=1) - commission * traded

    # Cash[t] = Cash[t-1] * (1 + drf[t]) + flow[t], solved in units of the money market account
    df = pd.DataFrame({'drf': daily_rate(rf, yearly_days)}, index=prices.index)
    growth = (1.0 + df['drf']).cumprod()
    growth = growth / growth.iloc[0]
    df['Cash'] = growth * (initial_capital + (flow / growth).cumsum())
    df['Net'] = (units * prices).sum(axis=1)
    df['Gross'] = (units.abs() * prices).sum(axis=1)
    df['Traded'] = traded
    df['Strategy_Equity'] = df['Cash'] + df['Net']
    df['Strategy_Return'] = df['Strategy_Equity'].pct_change()
    df['Drawdown'] = metrics.drawdown(df['Strategy_Equity'])
    return df
