import numpy as np
import pytest
from sdevpy.maths import metrics


Y_TRUE, Y_REF = [1.0, 2.0, 3.0], [1.0, 4.0, 2.0]  # errors 0, -2, 1: mse = 5/3


def test_mse_and_rmse():
    assert metrics.mse(Y_TRUE, Y_REF) == pytest.approx(5.0 / 3.0)
    assert metrics.rmse(Y_TRUE, Y_REF) == pytest.approx(np.sqrt(5.0 / 3.0))


def test_weighted_rmse():
    assert metrics.rmsew(Y_TRUE, Y_REF, [1.0, 1.0, 1.0]) == pytest.approx(metrics.rmse(Y_TRUE, Y_REF))
    assert metrics.rmsew(Y_TRUE, Y_REF, [2.0, 1.0, 1.0]) == pytest.approx(np.sqrt(5.0 / 4.0))


def test_bps_rmse():
    """ Errors of 1bp and 2bp: rmse = sqrt(2.5) bp """
    assert metrics.bps_rmse([0.0100, 0.0200], [0.0101, 0.0198]) == pytest.approx(np.sqrt(2.5))
