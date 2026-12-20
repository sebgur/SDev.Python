import pandas as pd
import numpy as np
import numpy.typing as npt
from statsmodels.tsa.vector_ar.vecm import coint_johansen


def johansen_test(df_data: pd.DataFrame, det_order: int=0, k_ar_diff: int=1) -> dict:
    """ Estimate the weights and test statistics """
    # Run Johansen test
    res_jo = coint_johansen(df_data, det_order, k_ar_diff)

    # Check the trace and eigenvalue test of Johansen
    trace_5pct, trace_10pct, eigen_5pct, eigen_10pct = check_johansen_stats_fast(res_jo)

    # Get the normalized lst eigenvector which is the weights
    weights = norm_1st_eigvec(res_jo)

    return {'weights': weights, 'trace (5%)': trace_5pct, 'eigen (5%)': eigen_5pct,
            'trace (10%)': trace_10pct, 'eigen (10%)': eigen_10pct, '_raw': res_jo}


def check_johansen_stats_fast(res_jo):
    """ Extract test stats for trace/eigen at 5% and 10% confident intervals """
    # Trace_stats
    trace_test_stats = res_jo.lr1[0]
    trace_10_pct = res_jo.cvt[0][0]
    trace_5_pct = res_jo.cvt[0][1]
    #trace_1_pct = res_jo.cvt[0][2]

    bool_trace_5pct = False
    if trace_test_stats > trace_5_pct:
        bool_trace_5pct = True

    bool_trace_10pct = False
    if trace_test_stats > trace_10_pct:
        bool_trace_10pct = True

   # Eigen stats
    eigen_test_stats = res_jo.lr2[0]
    eigen_10_pct = res_jo.cvm[0][0]
    eigen_5_pct = res_jo.cvm[0][1]
    #eigen_1_pct = res_jo.cvm[0][2]

    bool_eigen_5pct = False
    if eigen_test_stats > eigen_5_pct:
        bool_eigen_5pct = True

    bool_eigen_10pct = False
    if eigen_test_stats > eigen_10_pct:
        bool_eigen_10pct = True

    return bool_trace_5pct, bool_trace_10pct, bool_eigen_5pct, bool_eigen_10pct


def trace_stats(res_jo):
    """ Retrieve the trace test statistics from the result of Johansen test in a pretty format """
    # Find out the size of the vector. This is the number of assets.
    n = len(res_jo.lr1)

    data = np.zeros((n, 4))

    # create the row labels
    index_list = ['r=0']
    for i in range(1, n):
        index_list.append('r<=' + str(i))

    # populate the data in the desired format
    for i in range(n):
        data[i][0] = res_jo.lr1[i]
        for j in range(3):
            data[i][j+1] = res_jo.cvt[i][j]

    res_df = pd.DataFrame(data, columns = ['trace', '10%', '5%', '1%'], index = index_list)
    return res_df


def eigen_stats(res_jo):
    """ Retrieve the eigen test statistics from the result of Johansen test in a pretty format """
    # Find out the size of the vector. This is the number of assets.
    n = len(res_jo.lr2)

    data = np.zeros((n, 4))

    # create the row labels
    index_list = ['r=0']
    for i in range(1, n):
        index_list.append('r<=' + str(i))

    # populate the data in the desired format
    for i in range(n):
        data[i][0] = res_jo.lr2[i]
        for j in range(3):
            data[i][j+1] = res_jo.cvm[i][j]

    res_df = pd.DataFrame(data, columns = ['eigen', '10%', '5%', '1%'], index = index_list)
    return res_df


def norm_1st_eigvec(res_jo) -> npt.NDArray[np.float64]:
    """ Retrieve the normalized first eigen vector from the result of Johansen test.
        The normalized vector are the weights of the cointegrated basket """
    # Size of the eigenvector
    n = len(res_jo.evec)
    first_eigvec = []
    for i in range(n):
        first_eigvec.append(res_jo.evec[i][0])

    # evec can come back complex128 (tiny spurious imaginary part from LAPACK's
    # general eigensolver, platform-dependent e.g. Accelerate vs OpenBLAS) even
    # though the true eigenvector is real — discard the noise before normalizing.
    first_eigvec = np.real(first_eigvec)

    # Normalized with respect to the first element
    return first_eigvec / np.real(res_jo.evec[0][0])
