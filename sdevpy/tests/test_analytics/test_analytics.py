import pytest
import numpy as np
import logging
from sdevpy.analytics import black
from sdevpy.analytics import bachelier
from sdevpy.utilities.tools import isequal

############ Black ################################################################################

def test_black_price_straddle():
    """ Straddle = Call + Put """
    expiry, fwd, strike, vol = 1.0, 100.0, 105.0, 0.25
    call = black.price(expiry, strike, True, fwd, vol)
    put = black.price(expiry, strike, False, fwd, vol)
    test = call + put
    ref = 20.77769151258871
    assert isequal(test, ref)


def test_black_price_atm():
    """ Check things are ok at ATM """
    expiry, fwd, strike, vol = 1.0, 100.0, 100.0, 0.25
    test = black.price(expiry, strike, True, fwd, vol)
    ref = 9.94764496602258
    assert isequal(test, ref)


def test_black_price_vectorized():
    """ Check price is fully vectorized """
    expiry = np.asarray([0.5, 1.0, 1.5])
    fwd = np.asarray([100.0, 100.0, 100.0])
    strike = np.asarray([95, 100, 105])
    vol = np.asarray([0.22, 0.25, 0.30])
    is_call = np.asarray([True, True, True])
    test = black.price(expiry, strike, is_call, fwd, vol)
    ref = np.asarray([8.86974195, 9.94764497, 12.57046567])
    assert np.allclose(test, ref, rtol=0.0, atol=1e-8)


def test_black_roundtrip():
    """ Round trip via Brent (semi-vectorized on strike) """
    expiry, fwd, vol = 0.5, 100.0,  0.25
    strikes = np.asarray([95, 100.0, 105.0])
    p = black.price(expiry, strikes, True, fwd, vol)
    test = black.implied_vol(expiry, strikes, True, fwd, p)
    # test = black.implied_vols(expiry, strikes, True, fwd, p)
    ref = np.asarray([0.25, 0.25, 0.25])
    # ref = np.asarray([0.25000382, 0.24999664, 0.25000281])
    assert np.allclose(test, ref, rtol=0.0, atol=1e-6)


def test_black_roundtrip_newton():
    """ Round trip via Newton (vectorized on strike) """
    expiry, fwd, vol = 0.5, 100.0, 0.25
    strikes = np.asarray([95, 100.0, 105.0])
    p = black.price(expiry, strikes, True, fwd, vol)
    test = black.implied_vol_newton(expiry, strikes, True, fwd, p)
    ref = np.asarray([0.25, 0.25, 0.25])
    assert np.allclose(test, ref, rtol=0.0, atol=1e-6)


def test_implied_vol_brent_round_trip():
    for strike, vol in [(200.0, 0.30), (100.0, 0.30), (50.0, 0.30), (100.0, 2.5)]:
        is_call = strike >= 100.0 # OTM/ATM only: deep ITM prices carry no recoverable time value
        p = black.price(0.1, strike, is_call, 100.0, vol)
        assert black.implied_vol_brent(0.1, strike, is_call, 100.0, p) == pytest.approx(vol, abs=1e-6)


def test_implied_vol_brent_infeasible_price():
    with pytest.raises(ValueError):
        black.implied_vol_brent(1.0, 100.0, True, 100.0, 150.0)  # Call above the forward


############ Bachelier ############################################################################

def test_bachelier_straddle_function():
    """ Straddle prices through straddle function """
    expiry = np.array([0.5, 1.0])
    strike = np.array([[0.03, 0.04, 0.05],
                       [0.035, 0.045, 0.055]])
    fwd = 0.04
    vol = np.full((2, 3), 0.05)

    test = bachelier.price_straddles(expiry, strike, fwd, vol)
    ref = np.asarray([[0.0293304, 0.02820948, 0.0293304], [0.04009353, 0.04009353, 0.04167612]])
    # print(test)
    assert np.allclose(test, ref, rtol=0.0, atol=1e-8)


def test_bachelier_price_straddle():
    """ Straddle = Call + Put """
    expiry, fwd, strike, vol = 1.0, 0.04, 0.045, 0.05
    call = bachelier.price(expiry, strike, True, fwd, vol)
    put = bachelier.price(expiry, strike, False, fwd, vol)
    test = call + put
    ref = 0.040093533120471
    assert isequal(test, ref)


def test_bachelier_price_atm():
    """ Check things are ok at ATM """
    expiry, fwd, strike, vol = 1.0, 0.04, 0.04, 0.05
    test = bachelier.price(expiry, strike, True, fwd, vol)
    ref = 0.019947114020071637
    assert isequal(test, ref)


def test_bachelier_price_vectorized():
    """ Check price is fully vectorized """
    expiry = np.asarray([0.5, 1.5, 2.5])
    vol = np.asarray([0.05, 0.05, 0.05])
    fwd = np.asarray([0.04, 0.04, 0.04])
    strike = np.asarray([0.035, 0.04, 0.045])
    is_call = np.asarray([True, True, False])
    test = bachelier.price(expiry, strike, is_call, fwd, vol)
    ref = np.asarray([0.01674555, 0.02443013, 0.03410221])
    assert np.allclose(test, ref, rtol=0.0, atol=1e-8)


def test_bachelier_roundtrip():
    """ Round-trip via Jaeckel (vectorized) """
    expiry = np.asarray([2.0, 1.5, 2.0, 2.0])
    fwd = np.asarray([0.04, 0.04, 0.04, 0.04])
    vol = np.asarray([0.06, 0.06, 0.05, 0.06])
    strikes = np.asarray([0.02, 0.03, 0.04, 0.05])
    is_call = np.asarray([True, True, True, False])
    prices = bachelier.price(expiry, strikes, is_call, fwd, vol)
    test = bachelier.implied_vol(expiry, strikes, is_call, fwd, prices)
    ref = np.asarray([0.06, 0.06, 0.05, 0.06])
    assert np.allclose(test, ref, rtol=0.0, atol=1e-8)


def test_bachelier_roundtrip_jaeckel():
    """ Round-trip via Jaeckel (non-vectorized) """
    expiry, fwd, vol = 2.0, 0.04, 0.06
    strikes = np.asarray([0.02, 0.03, 0.04, 0.05])
    prices = bachelier.price(expiry, strikes, True, fwd, vol)
    test = []
    for strike, price in zip(strikes, prices, strict=True):
        test.append(bachelier.implied_vol_jaeckel(expiry, strike, True, fwd, price))

    test = np.asarray(test)
    ref = np.asarray([0.06, 0.06, 0.06, 0.06])
    assert np.allclose(test, ref, rtol=0.0, atol=1e-10)


def test_bachelier_roundtrip_brent():
    """ Round-trip via Brent (non-vectorized) """
    expiry, fwd, vol = 2.0, 0.04, 0.06
    strikes = np.asarray([0.02, 0.03, 0.04, 0.05])
    prices = bachelier.price(expiry, strikes, True, fwd, vol)
    test = []
    for strike, price in zip(strikes, prices, strict=True):
        test.append(bachelier.implied_vol_solve(expiry, strike, True, fwd, price))

    test = np.asarray(test)
    ref = np.asarray([0.06000024396, 0.05999898432, 0.05999999999, 0.05999898432])
    assert np.allclose(test, ref, rtol=0.0, atol=1e-10)


def test_implied_vol_newton_deep_itm_uses_brent_fallback():
    expiry, fwd, vol = 0.5, 100.0, 0.25
    strikes = np.asarray([95.0, 100.0, 105.0, 1.0]) # last strike: deep ITM call -> vega underflows to 0
    p = black.price(expiry, strikes, True, fwd, vol)

    test = black.implied_vol_newton(expiry, strikes, True, fwd, p)

    assert np.all(np.isfinite(test[:3]))
    assert np.allclose(test[:3], [vol] * 3, rtol=0.0, atol=1e-4)
    assert np.isnan(test[3]) # Deep ITM: price equals intrinsic, vol not identifiable


############ Black helpers ########################################################################

def test_black_price_straddles_vectorized():
    expiry, fwd, vol = 1.0, 100.0, 0.25
    strikes = np.array([90.0, 100.0, 110.0])
    test = black.price_straddles(expiry, strikes, fwd, vol)
    ref = black.price(expiry, strikes, True, fwd, vol) + black.price(expiry, strikes, False, fwd, vol)
    assert np.allclose(test, ref, rtol=1e-15)


def test_black_implied_vols_brent_scalar_and_vector():
    expiry, fwd, vol = 1.0, 100.0, 0.25
    p = black.price(expiry, 110.0, True, fwd, vol)
    assert black.implied_vols_brent(expiry, 110.0, True, fwd, p) == pytest.approx(vol, abs=1e-10)
    strikes = np.array([90.0, 110.0])
    prices = black.price(expiry, strikes, True, fwd, vol)
    assert np.allclose(black.implied_vols_brent(expiry, strikes, True, fwd, prices), vol, atol=1e-10)


def test_black_implied_vols_brent_shape_mismatch_raises():
    with pytest.raises(ValueError, match="Incompatible shapes"):
        black.implied_vols_brent(1.0, np.array([90.0, 110.0]), True, 100.0, 5.0)


def test_black_implied_vol_newton_warns_without_convergence(caplog):
    expiry, fwd = 1.0, 100.0
    strikes = np.array([80.0, 120.0])
    prices = black.price(expiry, strikes, True, fwd, 0.6)
    with caplog.at_level(logging.WARNING):
        vol = black.implied_vol_newton(expiry, strikes, True, fwd, prices, max_iter=1)
    assert "max_iter reached" in caplog.text
    assert not np.allclose(vol, 0.6, atol=1e-6)
    assert np.allclose(black.implied_vol_newton(expiry, strikes, True, fwd, prices), 0.6, atol=1e-8)
