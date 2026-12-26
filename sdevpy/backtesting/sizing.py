""" Position sizing: from a signal (view on an asset or basket) to units held of each asset """
import pandas as pd


def basket_units(signal: pd.Series, prices: pd.DataFrame, weights, notional: float) -> pd.DataFrame:
    """ Units of each asset to hold signal (1, 0, -1) x a basket of fixed weights (in units). Scaled at
        each entry so that the gross value of the legs is `notional`, then constant until the signal changes """
    gross = (prices * weights).abs().sum(axis=1)  # Gross value of one basket
    changed = signal != signal.shift(1)
    n_baskets = signal * (notional / gross).where(changed).ffill()
    return pd.DataFrame({name: n_baskets * w for name, w in zip(prices.columns, weights, strict=True)})
