""" Vectorized daily backtest of one asset against cash.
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
                 initial_capital: float=1.0, yearly_days: int=252) -> pd.DataFrame:
    """ Backtest a target position signal (see module docstring). rf: yearly risk-free rate, constant
        or per date. commission: cost per unit of traded notional. Returns per-date columns
        Position, Market/Strategy_Return, Trades, Benchmark/Strategy_Equity, Drawdown """
    df = pd.DataFrame({'Close': close, 'Signal': signal})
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
