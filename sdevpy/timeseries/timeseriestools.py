import numpy as np
import pandas as pd
from collections.abc import Callable, Sequence


def _fixed_weights(w: list[float]) -> Callable[[int], np.ndarray]:
    """ Weights builder for combinations with a fixed number of legs """
    def builder(n: int) -> np.ndarray:
        if n != len(w):
            raise ValueError(f"Expected {len(w)} columns, got {n}")
        return np.asarray(w, dtype=float)
    return builder


# Weighted sums: name -> default weights given the number of columns (overridable with weights=)
LINEAR_COMBINERS: dict[str, Callable[[int], np.ndarray]] = {
    'sum': lambda n: np.ones(n),
    'average': lambda n: np.full(n, 1.0 / n),
    'spread': _fixed_weights([-1.0, 1.0]),  # cols[1] - cols[0], e.g. [2Y, 10Y] -> 2s10s
    'butterfly': _fixed_weights([-1.0, 2.0, -1.0]),  # 2 x belly - wings, cols = [wing, belly, wing]
}

# Row-by-row non-linear functions of the columns, no weights
REDUCERS: dict[str, Callable[[pd.DataFrame], pd.Series]] = {
    'max': lambda d: d.max(axis=1, skipna=False),
    'min': lambda d: d.min(axis=1, skipna=False),
    'median': lambda d: d.median(axis=1, skipna=False),
    'std': lambda d: d.std(axis=1, skipna=False),
}


def last_daily_hist_normal_vol(series, period=15):
    """ Stdev of the last `period` daily changes """
    subset_series = series.iloc[-(period + 1):]
    returns = subset_series.diff()
    return returns.std()


def combine_series(df: pd.DataFrame, columns: Sequence[str]|None=None, func: str|Callable='sum',
                   weights: Sequence[float]|None=None, scale: float=1.0, name: str|None=None,
                   **params) -> pd.Series:
    """ New series as a row-by-row function of some columns of df.
        func: a name in LINEAR_COMBINERS (default weights from the name, or weights= to override),
        a name in REDUCERS, or a callable f(data, **params) -> pd.Series on the selected columns.
        scale: e.g. 100 for % -> bp """
    data = df if columns is None else df[list(columns)]
    if callable(func):
        out = func(data, **params)
    elif func in LINEAR_COMBINERS:
        w = LINEAR_COMBINERS[func](data.shape[1]) if weights is None else np.asarray(weights, dtype=float)
        if len(w) != data.shape[1]:
            raise ValueError(f"{len(w)} weights for {data.shape[1]} columns")
        out = data @ w
    elif func in REDUCERS:
        if weights is not None:
            raise ValueError(f"'{func}' takes no weights")
        out = REDUCERS[func](data)
    else:
        known = sorted(LINEAR_COMBINERS | REDUCERS)
        raise ValueError(f"Unknown func '{func}', expected one of {known} or a callable")

    func_name = func if isinstance(func, str) else getattr(func, '__name__', 'func')
    return (scale * out).rename(name or f"{func_name}({','.join(data.columns)})")
