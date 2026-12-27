import numpy as np
import pandas as pd


def annualized_sharpe(returns: pd.Series, rf_daily: float|pd.Series=0.0, yearly_days: int=252) -> float:
    """ Sharpe ratio of daily excess returns, annualized by sqrt(yearly_days) (assumes i.i.d. returns) """
    excess = (returns - rf_daily).dropna()
    return excess.mean() / excess.std() * np.sqrt(yearly_days)


def drawdown(equity: pd.Series) -> pd.Series:
    """ Relative distance below the running maximum (<= 0) """
    return equity / equity.cummax() - 1.0


def summary(bt: pd.DataFrame, yearly_days: int=252) -> dict:
    """ Headline metrics of a run_backtest or run_units_backtest result. The benchmark metrics are
        left out if bt has no benchmark. Returns are measured from the equity at the close of the first
        date, so after the commission of a trade on that date in run_units_backtest """
    def total(equity):
        return equity.iloc[-1] / equity.iloc[0] - 1.0

    if 'Position' in bt:  # run_backtest: held over the period ending on each date
        held, traded = bt['Position'].iloc[1:], bt['Trades']
    else:  # run_units_backtest: Gross is after the trades of each date, so held over the next period
        held, traded = bt['Gross'].iloc[:-1], bt['Traded']

    stats = {'Final Equity': bt['Strategy_Equity'].iloc[-1],
             'Strategy Return': total(bt['Strategy_Equity']),
             'Strategy Sharpe': annualized_sharpe(bt['Strategy_Return'], bt['drf'], yearly_days),
             'Max Drawdown': bt['Drawdown'].min(),
             'Exposure': (held != 0.0).mean(),  # Fraction of periods invested
             'Trades': int((traded > 0.0).sum())}  # Dates with a trade
    if 'Benchmark_Equity' in bt:
        stats['Benchmark Return'] = total(bt['Benchmark_Equity'])
        stats['Benchmark Sharpe'] = annualized_sharpe(bt['Market_Return'], bt['drf'], yearly_days)
    return stats


def print_summary(stats: dict, title: str="Backtest Results") -> None:
    """ Print the output of summary() """
    pct = {'Strategy Return', 'Benchmark Return', 'Max Drawdown', 'Exposure'}
    print(f"<><><><> {title} <><><><>")
    for key, value in stats.items():
        if key == 'Final Equity':
            text = f"{value:,.2f}"
        elif key in pct:
            text = f"{value * 100:.2f}%"
        elif isinstance(value, float):
            text = f"{value:.4f}"
        else:
            text = str(value)
        print(f"{key + ':':<18}{text}")
