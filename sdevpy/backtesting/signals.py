""" Trading signals: target position decided at the close of each date, in units of the asset
    (1 long, -1 short, 0 flat). The engine holds it from the next date on. NaN until the signal is first
    defined (warm-up of its indicators), so that the engine can tell missing history from a flat view. """
import numpy as np
import pandas as pd


def sma_crossover(close: pd.Series, short_window: int, long_window: int, long_only: bool=True) -> pd.Series:
    """ 1 when the short SMA is above the long SMA, else 0 (long_only) or -1. NaN where the long SMA is
        undefined: warm-up, and long_window dates after a missing close. """
    sma_short = close.rolling(short_window).mean()
    sma_long = close.rolling(long_window).mean()
    low = 0.0 if long_only else -1.0
    signal = pd.Series(np.where(sma_short > sma_long, 1.0, low), index=close.index)
    return signal.where(sma_long.notna())


def zscore_band(zscore: pd.Series, entry: float, exit: float, long_only: bool=False) -> pd.Series:
    """ Mean reversion signal with hysteresis. Long when the z-score falls below -entry, held until it
        rises back above -exit. Short when it rises above entry, held until it falls back below exit.
        NaN until the z-score is first defined (warm-up), flat where it is NaN afterwards (e.g. filtered
        out by the caller). """
    if not 0.0 <= exit < entry:
        raise ValueError(f"Expected 0 <= exit < entry, got exit={exit}, entry={entry}")

    nan = zscore.isna()
    signal = latch(zscore < -entry, (zscore >= -exit) | nan)
    if not long_only:  # Legs are disjoint: long needs z < -exit, short needs z > exit
        signal = signal - latch(zscore > entry, (zscore <= exit) | nan)
    return signal.where(zscore.notna().cummax())


def drop_reversal(close: pd.Series, drop: float, target: float) -> pd.Series:
    """ Buy the dip: long from the close of a one-day fall of more than drop (return < -drop), held until
        the close reaches (1 + target) x the entry close, sold at that close. One trade at a time: falls
        during a trade are ignored. drop, target: fractions, e.g. 0.02, 0.025. NaN until the first return
        is defined. No stop: a trade is held for as long as the target is not reached. """
    if drop <= 0.0 or target <= 0.0:
        raise ValueError(f"Expected drop > 0 and target > 0, got drop={drop}, target={target}")

    ret = close.pct_change()
    signal = np.zeros(len(close))
    entry_level = np.nan  # Close at entry, NaN when flat
    for i, (c, r) in enumerate(zip(close.to_numpy(), ret.to_numpy(), strict=True)):
        if np.isnan(entry_level):
            if r < -drop:
                entry_level = c
        elif c >= entry_level * (1.0 + target):
            entry_level = np.nan
        signal[i] = 0.0 if np.isnan(entry_level) else 1.0

    return pd.Series(signal, index=close.index).where(ret.notna().cummax())


def latch(enter: pd.Series, leave: pd.Series) -> pd.Series:
    """ 1 from each date where enter is True up to the next date where leave is True (excluded), else 0.
        enter wins when both are True. """
    state = pd.Series(np.nan, index=enter.index)
    state[leave] = 0.0
    state[enter] = 1.0
    return state.ffill().fillna(0.0)
