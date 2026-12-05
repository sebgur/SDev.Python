import numpy as np
from sdevpy.volatility.impliedvol.models import sabr


def test_sabr():
    # Test near ATM
    expiry = 0.5
    fwd = 0.04
    params = {'LnVol': 0.25, 'Beta': 0.4, 'Nu': 0.50, 'Rho': -0.25}
    strikes = np.asarray([0.01, 0.04, 0.06])
    test = sabr.sabr_from_dict(expiry, strikes, fwd, params)
    ref = np.asarray([0.54225604, 0.25208659, 0.22711695])
    assert np.allclose(test, ref, rtol=0.0, atol=1e-8)
