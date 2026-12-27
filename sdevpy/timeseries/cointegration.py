""" Johansen cointegration test: weights of the cointegrated basket and test statistics """
import pandas as pd
import numpy as np
import numpy.typing as npt
from statsmodels.tsa.vector_ar.vecm import coint_johansen


def johansen_test(df_data: pd.DataFrame, det_order: int=0, k_ar_diff: int=1) -> dict:
    """ Johansen test on the columns of df_data. Returns the weights of the first cointegrating vector
        (first asset at 1), whether the trace and eigen tests reject 'no cointegration' at 5% and 10%, and
        the statsmodels result ('_raw') """
    res_jo = coint_johansen(df_data, det_order, k_ar_diff)

    # Check the trace and eigenvalue test of Johansen
    trace_5pct, trace_10pct, eigen_5pct, eigen_10pct = check_johansen_stats_fast(res_jo)

    # Get the normalized lst eigenvector which is the weights
    weights = norm_1st_eigvec(res_jo)

    return {'weights': weights, 'trace (5%)': trace_5pct, 'eigen (5%)': eigen_5pct,
            'trace (10%)': trace_10pct, 'eigen (10%)': eigen_10pct, '_raw': res_jo}


def check_johansen_stats_fast(res_jo) -> tuple[bool, bool, bool, bool]:
    """ Rejection of r = 0 (no cointegration): trace at 5%, trace at 10%, eigen at 5%, eigen at 10% """
    trace, trace_crit = res_jo.lr1[0], res_jo.cvt[0]  # Critical values at 10%, 5%, 1%
    eigen, eigen_crit = res_jo.lr2[0], res_jo.cvm[0]
    return (bool(trace > trace_crit[1]), bool(trace > trace_crit[0]),
            bool(eigen > eigen_crit[1]), bool(eigen > eigen_crit[0]))


def trace_stats(res_jo) -> pd.DataFrame:
    """ Trace statistic and critical values per rank tested """
    return _stats_table('trace', res_jo.lr1, res_jo.cvt)


def eigen_stats(res_jo) -> pd.DataFrame:
    """ Maximum eigenvalue statistic and critical values per rank tested """
    return _stats_table('eigen', res_jo.lr2, res_jo.cvm)


def _stats_table(name: str, stats, critical_values) -> pd.DataFrame:
    """ One row per rank r = 0, r <= 1, ..., with the statistic and its critical values """
    index = ['r=0'] + [f'r<={i}' for i in range(1, len(stats))]
    return pd.DataFrame(np.column_stack([stats, critical_values]), columns=[name, '10%', '5%', '1%'], index=index)


def norm_1st_eigvec(res_jo) -> npt.NDArray[np.float64]:
    """ First eigenvector of the Johansen test, normalized to 1 on the first asset: the weights of the
        cointegrated basket """
    # evec can come back complex128 (tiny spurious imaginary part from LAPACK's general eigensolver,
    # platform-dependent e.g. Accelerate vs OpenBLAS) even though the true eigenvector is real
    first_eigvec = np.real(res_jo.evec[:, 0])
    return first_eigvec / first_eigvec[0]
