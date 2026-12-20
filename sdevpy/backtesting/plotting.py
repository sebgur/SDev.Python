import matplotlib.pyplot as plt
import pandas as pd


def plot_equity(bt: pd.DataFrame, label: str="Strategy", title: str="", ax=None):
    """ Strategy equity against the buy-and-hold benchmark """
    if ax is None:
        _, ax = plt.subplots(figsize=(12, 6))
    ax.plot(bt.index, bt['Benchmark_Equity'], label="Buy & Hold (Benchmark)", alpha=0.7)
    ax.plot(bt.index, bt['Strategy_Equity'], label=label, linewidth=2)
    ax.set_title(title)
    ax.set_ylabel("Portfolio Value")
    ax.legend()
    ax.grid(True, alpha=0.3)
    return ax
