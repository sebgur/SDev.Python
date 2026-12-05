import numpy as np
import pytest
from scipy.stats import invgauss
from sdevpy.analytics import black
from sdevpy.analytics import schadner as sc


FWD = 100.0
STRIKES = np.array([60.0, 80.0, 95.0, 99.0, 101.0, 105.0, 120.0, 160.0])


############ Inverse Gaussian helpers #############################################################

@pytest.mark.parametrize("mu, lam", [(0.5, 1.0), (2.0, 1.0), (10.0, 1.0), (2.0, 3.0)])
def test_ig_cdf_and_pdf_match_scipy(mu, lam):
    x = np.linspace(0.01, 5.0 * mu, 50)
    # scipy's invgauss(mu') with scale s is IG(mean=mu' s, shape=s)
    ref_cdf = invgauss.cdf(x, mu=mu / lam, scale=lam)
    ref_pdf = invgauss.pdf(x, mu=mu / lam, scale=lam)
    assert np.allclose(sc.ig_cdf(x, mu, lam), ref_cdf, rtol=1e-10, atol=1e-14)
    assert np.allclose(sc.ig_pdf(x, mu, lam), ref_pdf, rtol=1e-10, atol=1e-14)
    assert np.allclose(np.exp(sc.ig_logpdf(x, mu, lam)), ref_pdf, rtol=1e-10, atol=1e-14)


@pytest.mark.parametrize("mu", [0.05, 1.0, 20.0, 400.0])
def test_ig_ppf_inverts_cdf(mu):
    q = np.array([1e-10, 1e-4, 0.05, 0.3, 0.5, 0.7, 0.95, 0.999])
    x = sc.ig_ppf(q, mu)
    assert np.all(np.isfinite(x)) and np.all(x > 0.0)
    assert np.allclose(sc.ig_cdf(x, mu), q, rtol=1e-9, atol=1e-15)


def test_ig_ppf_is_increasing():
    q = np.linspace(0.01, 0.99, 99)
    assert np.all(np.diff(sc.ig_ppf(q, 2.0)) > 0.0)


def test_ig_ppf_degenerate_probabilities():
    x = sc.ig_ppf(np.array([-0.1, 0.0, 0.5, 1.0, 1.5]), 2.0)
    assert x[0] == 0.0 and x[1] == 0.0
    assert np.isinf(x[3]) and np.isinf(x[4])
    assert np.isclose(sc.ig_cdf(x[2], 2.0), 0.5, rtol=1e-12)


def test_ig_ppf_all_degenerate_returns_early():
    x = sc.ig_ppf(np.array([0.0, 1.0]), 2.0)
    assert x[0] == 0.0 and np.isinf(x[1])


def test_ig_ppf_scalar_in_scalar_out():
    x = sc.ig_ppf(0.3, 2.0)
    assert np.ndim(x) == 0
    assert np.isclose(sc.ig_cdf(x, 2.0), 0.3, rtol=1e-12)


@pytest.mark.parametrize("mu", [0.05, 2.0, 400.0])
def test_ig_ppf_scipy_seed_gives_same_quantile(mu):
    q = np.array([1e-6, 0.1, 0.5, 0.9, 0.999])
    x_own = sc.ig_ppf(q, mu)
    x_sci = sc.ig_ppf(q, mu, use_scipy_seed=True)
    assert np.allclose(x_sci, x_own, rtol=1e-10)


def test_scipy_seed_falls_back_to_mean_on_failure(monkeypatch):
    def bad_ppf(*args, **kwargs):
        raise RuntimeError("scipy failure")
    monkeypatch.setattr(sc.invgauss, "ppf", bad_ppf)
    q = np.array([0.1, 0.5, 0.9])
    x = sc.ig_ppf(q, 2.0, use_scipy_seed=True)
    assert np.allclose(sc.ig_cdf(x, 2.0), q, rtol=1e-10)


def test_scipy_seed_replaces_non_finite_values(monkeypatch):
    monkeypatch.setattr(sc.invgauss, "ppf", lambda q, mu, scale: np.full_like(q, np.nan))
    q = np.array([0.1, 0.5, 0.9])
    x = sc.ig_ppf(q, 2.0, use_scipy_seed=True)
    assert np.allclose(sc.ig_cdf(x, 2.0), q, rtol=1e-10)


def test_ig_ppf_tiny_quantile_expands_lower_bracket():
    # Seed at the mean is far above the quantile: the lower bracket has to be halved repeatedly.
    # ig_cdf is 1 - survival, so below ~1e-12 only absolute accuracy (~1e-16) is meaningful.
    q = np.array([1e-12, 1e-10])
    x = sc.ig_ppf(q, 1.0)
    assert np.all(x > 0.0) and np.all(x < 0.05)
    assert np.allclose(sc.ig_cdf(x, 1.0), q, rtol=0.0, atol=1e-15)


############ Implied vol: round trips #############################################################

@pytest.mark.parametrize("expiry", [0.1, 1.0, 10.0])
@pytest.mark.parametrize("vol", [0.05, 0.2, 0.8])
def test_call_round_trip_otm(expiry, vol):
    strikes = STRIKES[STRIKES > FWD]
    price = black.price(expiry, strikes, True, FWD, vol)
    # Documented accuracy range: OTM normalized price above ~1e-6
    strikes, price = strikes[price / FWD > 1e-6], price[price / FWD > 1e-6]
    assert np.allclose(sc.implied_vol_call(price, strikes, FWD, expiry), vol, rtol=1e-10)


@pytest.mark.parametrize("expiry", [0.1, 1.0, 10.0])
@pytest.mark.parametrize("vol", [0.05, 0.2, 0.8])
def test_put_round_trip_otm(expiry, vol):
    strikes = STRIKES[STRIKES < FWD]
    price = black.price(expiry, strikes, False, FWD, vol)
    # Documented accuracy range: OTM normalized price above ~1e-6
    strikes, price = strikes[price / FWD > 1e-6], price[price / FWD > 1e-6]
    assert np.allclose(sc.implied_vol_put(price, strikes, FWD, expiry), vol, rtol=1e-10)


@pytest.mark.parametrize("is_call", [True, False])
def test_direct_inversion_of_moderately_itm_options(is_call):
    # Without rerouting, ITM inversion still works when the time value is not swamped by intrinsic
    expiry, vol = 1.0, 0.3
    strikes = np.array([90.0, 110.0])
    price = black.price(expiry, strikes, is_call, FWD, vol)
    func = sc.implied_vol_call if is_call else sc.implied_vol_put
    assert np.allclose(func(price, strikes, FWD, expiry), vol, rtol=1e-8)


@pytest.mark.parametrize("is_call", [True, False])
@pytest.mark.parametrize("reroute_itm", [True, False])
def test_schadner_round_trip_all_strikes(is_call, reroute_itm):
    expiry, vol = 1.0, 0.25
    strikes = np.array([80.0, 95.0, 100.0, 105.0, 120.0])
    price = black.price(expiry, strikes, is_call, FWD, vol)
    iv = sc.implied_vol_schadner(expiry, strikes, is_call, FWD, price, reroute_itm=reroute_itm)
    assert np.allclose(iv, vol, rtol=1e-8)


@pytest.mark.parametrize("is_call", [True, False])
def test_rerouting_agrees_with_direct_inversion(is_call):
    # For ITM strikes the direct formula already maps to the OTM mirror (q = (1-c)/(K/F) for calls),
    # so rerouting through parity gives the same q up to rounding of the parity price
    expiry, vol = 0.25, 0.2
    strikes = np.array([80.0, 90.0]) if is_call else np.array([110.0, 125.0])
    price = black.price(expiry, strikes, is_call, FWD, vol)
    iv_reroute = sc.implied_vol_schadner(expiry, strikes, is_call, FWD, price)
    iv_direct = sc.implied_vol_schadner(expiry, strikes, is_call, FWD, price, reroute_itm=False)
    assert np.allclose(iv_reroute, iv_direct, rtol=1e-10)
    assert np.allclose(iv_reroute, vol, rtol=1e-10)


def test_wing_below_documented_range_is_nan():
    # Normalized OTM price below machine epsilon: q = 1 - c rounds to 1, outside (0, 1)
    price = black.price(1.0, 160.0, True, FWD, 0.05)
    assert price / FWD < 1e-16
    assert np.isnan(sc.implied_vol_call(price, 160.0, FWD, 1.0))


def test_black_implied_vol_uses_schadner():
    expiry, vol = 2.0, 0.35
    price = black.price(expiry, STRIKES, True, FWD, vol)
    assert np.allclose(black.implied_vol(expiry, STRIKES, True, FWD, price), vol, rtol=1e-8)


def test_vector_expiries_and_vols():
    expiries = np.array([0.25, 1.0, 5.0])
    vols = np.array([0.1, 0.3, 0.6])
    strikes = np.array([110.0, 120.0, 150.0])
    price = black.price(expiries, strikes, True, FWD, vols)
    assert np.allclose(sc.implied_vol_call(price, strikes, FWD, expiries), vols, rtol=1e-10)


############ Implied vol: ATM, bounds, shapes, invariances ########################################

@pytest.mark.parametrize("is_call", [True, False])
def test_atm_closed_form(is_call):
    expiry, vol = 1.5, 0.3
    price = black.price(expiry, FWD, is_call, FWD, vol)
    func = sc.implied_vol_call if is_call else sc.implied_vol_put
    assert np.isclose(func(price, FWD, FWD, expiry), vol, rtol=1e-12)


def test_near_atm_inside_tolerance_uses_atm_formula():
    expiry, vol = 1.0, 0.2
    strike = FWD * np.exp(1e-13)  # |k| < ATM tolerance
    price = black.price(expiry, strike, True, FWD, vol)
    assert np.isclose(sc.implied_vol_call(price, strike, FWD, expiry), vol, rtol=1e-10)


def test_call_prices_outside_no_arbitrage_bounds_are_nan():
    strikes = np.array([110.0, 110.0, 90.0, 90.0])
    # 0 price OTM, price >= forward, below intrinsic ITM, at intrinsic ITM
    prices = np.array([0.0, 100.0, 5.0, 10.0])
    assert np.all(np.isnan(sc.implied_vol_call(prices, strikes, FWD, 1.0)))


def test_put_prices_outside_no_arbitrage_bounds_are_nan():
    strikes = np.array([90.0, 90.0, 110.0, 110.0])
    # 0 price OTM, price >= strike, below intrinsic ITM, at intrinsic ITM
    prices = np.array([0.0, 90.0, 5.0, 10.0])
    assert np.all(np.isnan(sc.implied_vol_put(prices, strikes, FWD, 1.0)))


def test_nan_only_where_invalid():
    strikes = np.array([110.0, 120.0])
    prices = np.array([black.price(1.0, 110.0, True, FWD, 0.2), 0.0])
    iv = sc.implied_vol_call(prices, strikes, FWD, 1.0)
    assert np.isclose(iv[0], 0.2, rtol=1e-10)
    assert np.isnan(iv[1])


def test_call_scalar_in_scalar_out():
    price = black.price(1.0, 110.0, True, FWD, 0.2)
    iv = sc.implied_vol_call(price, 110.0, FWD, 1.0)
    assert np.ndim(iv) == 0
    assert np.isclose(iv, 0.2, rtol=1e-10)


def test_put_keeps_input_shape():
    strikes = np.array([[70.0, 80.0], [90.0, 95.0]])
    price = black.price(1.0, strikes, False, FWD, 0.25)
    iv = sc.implied_vol_put(price, strikes, FWD, 1.0)
    assert iv.shape == (2, 2)
    assert np.allclose(iv, 0.25, rtol=1e-10)


def test_homogeneity_in_forward_scale():
    expiry, vol, scale = 1.0, 0.3, 37.0
    price = black.price(expiry, STRIKES, True, FWD, vol)
    iv1 = sc.implied_vol_schadner(expiry, STRIKES, True, FWD, price)
    iv2 = sc.implied_vol_schadner(expiry, STRIKES * scale, True, FWD * scale, price * scale)
    assert np.allclose(iv1, iv2, rtol=1e-10)


def test_implied_vol_increasing_in_price():
    expiry, strike = 1.0, 115.0
    vols = np.linspace(0.05, 1.0, 20)
    prices = black.price(expiry, strike, True, FWD, vols)
    iv = sc.implied_vol_call(prices, strike, FWD, expiry)
    assert np.all(np.diff(iv) > 0.0)


@pytest.mark.xfail(strict=True, raises=TypeError,
                   reason="Bug #23: implied_vol_schadner compares strike >= fwd before converting inputs to arrays")
def test_schadner_accepts_list_strikes():
    strikes = [90.0, 110.0]
    price = black.price(1.0, np.array(strikes), True, FWD, 0.2)
    iv = sc.implied_vol_schadner(1.0, strikes, True, FWD, list(price))
    assert np.allclose(iv, 0.2, rtol=1e-8)
