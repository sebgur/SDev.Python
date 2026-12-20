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
    """ Headline metrics of a run_backtest result """
    def total(equity):
        return equity.iloc[-1] / equity.iloc[0] - 1.0

    position = bt['Position'][bt['Market_Return'].notna()]  # Periods with a return: all dates but the first
    return {'Final Equity': bt['Strategy_Equity'].iloc[-1],
            'Strategy Return': total(bt['Strategy_Equity']),
            'Benchmark Return': total(bt['Benchmark_Equity']),
            'Strategy Sharpe': annualized_sharpe(bt['Strategy_Return'], bt['drf'], yearly_days),
            'Benchmark Sharpe': annualized_sharpe(bt['Market_Return'], bt['drf'], yearly_days),
            'Max Drawdown': bt['Drawdown'].min(),
            'Exposure': (position != 0.0).mean(),  # Fraction of days invested
            'Trades': int((bt['Trades'] > 0.0).sum())}  # Position changes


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
