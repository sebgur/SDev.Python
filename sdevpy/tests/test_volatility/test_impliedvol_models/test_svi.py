import numpy as np
import pytest
from sdevpy.volatility.impliedvol.models import svi
from sdevpy.maths import constants


def test_svi_formula():
    t = 0.5
    params = svi.sample_params(t)
    params[1] = 0.1 # b
    params[2] = -0.30 # rho
    params[4] = 0.2 # sigma
    m = np.asarray([0.5, 1.0, 2.0]) # Moneyness
    log_m = np.log(m) # Log-moneyness

    test = svi.svi_formula(t, log_m, params)
    ref = np.asarray([0.49837104, 0.32015621, 0.40644314])
    assert np.allclose(test, ref, rtol=0.0, atol=1e-8)


SVI_PARAMS = [0.04, 0.1, -0.3, 0.0, 0.2]


@pytest.mark.parametrize('func', [svi.svi_formula, svi.taylor_dlog_x])
def test_svi_wrong_parameter_count_raises(func):
    with pytest.raises(ValueError, match="Incorrect parameter size in SVI: 4"):
        func(0.5, np.array([0.0]), SVI_PARAMS[:4])


@pytest.mark.parametrize('func', [svi.svi_formula, svi.taylor_dlog_x])
@pytest.mark.parametrize('params', [[0.04, -0.1, -0.3, 0.0, 0.2],   # b < 0
                                    [0.04, 0.1, 1.0, 0.0, 0.2],     # |rho| >= 1
                                    [0.04, 0.1, -0.3, 0.0, -0.2],   # sigma < 0
                                    [-0.1, 0.1, -0.3, 0.0, 0.2]])   # min variance a + b.sigma.sqrt(1-rho^2) < 0
def test_svi_invalid_parameters_raise(func, params):
    with pytest.raises(ValueError, match="Invalid SVI parameters"):
        func(0.5, np.array([0.0]), params)


def test_svi_check_params():
    assert svi.svi_check_params(SVI_PARAMS) == (True, 0.0)
    assert svi.svi_check_params([-0.1, 0.1, -0.3, 0.0, 0.2]) == (False, constants.FLOAT_INFTY)
    steep = [0.04, 3.0, 0.5, 0.0, 0.2]  # b (1 + |rho|) = 4.5 >= 4: only rejected with the butterfly check
    assert svi.svi_check_params(steep)[0]
    assert svi.svi_check_params(steep, check_butterfly=True) == (False, constants.FLOAT_INFTY)
