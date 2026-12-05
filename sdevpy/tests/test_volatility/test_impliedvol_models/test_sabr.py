import numpy as np
import pytest
from scipy.stats import norm
from sdevpy.analytics import black, bachelier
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


@pytest.mark.parametrize("beta", [0.0, 0.5, 1.0])
@pytest.mark.parametrize("rho", [-0.5, 0.3])
def test_alpha_from_atm_nvol_reprices_atm_normal_vol(beta, rho):
    # Hagan ATM Black vol at that alpha gives the same ATM price as Bachelier at the normal vol
    t, f, nvol, nu = 2.0, 0.03, 0.008, 0.4
    alpha = sabr.alpha_from_atm_nvol(t, f, nvol, beta, nu, rho)
    assert alpha > 0.0
    bs_vol = sabr.implied_vol(t, np.array([f]), f, alpha, beta, nu, rho)[0]
    assert black.price(t, f, True, f, bs_vol) == pytest.approx(bachelier.price(t, f, True, f, nvol), abs=1e-15)


def test_alpha_from_atm_nvol_lognormal_limit():
    # beta = 1, nu = 0: Black model, alpha is the ATM Black vol (cubic degenerates to linear)
    t, f, nvol = 1.0, 0.04, 0.008
    alpha = sabr.alpha_from_atm_nvol(t, f, nvol, 1.0, 0.0, 0.0)
    assert black.price(t, f, True, f, alpha) == pytest.approx(bachelier.price(t, f, True, f, nvol), abs=1e-15)


def test_alpha_from_atm_nvol_increasing_in_nvol():
    alphas = [sabr.alpha_from_atm_nvol(1.0, 0.03, nvol, 0.5, 0.4, -0.3) for nvol in (0.004, 0.008, 0.012)]
    assert alphas[0] < alphas[1] < alphas[2]


@pytest.mark.parametrize('t, f, nvol, beta, nu, rho', [(1.0, 0.04, 0.008, 0.5, 0.40, -0.30),
                                                       (0.25, 0.03, 0.010, 0.0, 0.60, 0.20),
                                                       (5.0, 0.05, 0.007, 0.8, 0.25, -0.60),
                                                       (10.0, 0.02, 0.012, 0.3, 0.90, 0.50)])
def test_alpha_from_atm_nvol_reproduces_the_atm_normal_vol(t, f, nvol, beta, nu, rho):
    """ Hagan's ATM vol at the returned alpha prices the ATM option at the Bachelier ATM price """
    alpha = sabr.alpha_from_atm_nvol(t, f, nvol, beta, nu, rho)
    assert alpha > 0.0
    bs_vol = float(sabr.implied_vol(t, f, f, alpha, beta, nu, rho))
    black_atm = f * (2.0 * norm.cdf(0.5 * bs_vol * np.sqrt(t)) - 1.0)
    bachelier_atm = nvol * np.sqrt(t / (2.0 * np.pi))
    assert black_atm == pytest.approx(bachelier_atm, rel=1e-12)
