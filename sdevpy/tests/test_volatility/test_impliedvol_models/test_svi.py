import numpy as np
from sdevpy.volatility.impliedvol.models import svi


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
