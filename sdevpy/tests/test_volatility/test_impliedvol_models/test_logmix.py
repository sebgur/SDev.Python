import datetime as dt
import numpy as np
import pytest
from scipy.integrate import quad
from scipy.stats import norm as scipy_norm
from sdevpy.maths import constants
from sdevpy.pricingcontext import default_calibration_repository
from sdevpy.utilities.tools import isequal
from sdevpy.volatility.impliedvol.impliedvol_calib import TsIvObjectiveBuilder
from sdevpy.volatility.impliedvol.models.logmix import (
    LogMix,
    LogMixMean,
    LogMixNorm,
    LogMixVar,
    LogMixWeight,
    get_logmix_parameters,
    logmix_df,
    logmix_f,
)

# n_mix=1, flat vol term structure: beta=1, a=b=0.2, c=0, d=1 → stdev(t=1)=0.2
_LOGMIX_PARAMS_1 = [1.0, 0.2, 0.2, 0.0, 1.0]


def make_logmix1():
    """ Quick LogMix maker """
    m = LogMix(n_mix=1)
    m.update_params(_LOGMIX_PARAMS_1)
    return m


def test_logmix_f():
    # t=1, beta=1: tmp=2, result = 1 - 2/5 = 0.6
    assert abs(logmix_f(1.0, 1.0) - 0.6) < 1e-12
    with pytest.raises(ValueError):
        logmix_f(1.0, 0.0)

    # t=1, beta=1: tmp1=2, tmp2=5, result = (4*2/1)/25 = 0.32
    assert abs(logmix_df(1.0, 1.0) - 0.32) < 1e-12
    with pytest.raises(ValueError):
        logmix_df(1.0, 0.0)


def test_logmix_mean():
    m = LogMixMean(mu0=0.5, beta=1.0)
    assert abs(m.value(1.0) - 0.5 * 0.6) < 1e-12  # 0.3
    assert abs(m.diff(1.0) - 0.5 * 0.32) < 1e-12  # 0.16


def test_logmix_var():
    # a=b=0.2, c=0, d=1: s=0.2 for all t → value(1) = 0.04
    v = LogMixVar(a=0.2, b=0.2, c=0.0, d=1.0)
    assert abs(v.value(1.0) - 0.04) < 1e-12

    # flat vol: ds=0, so diff = s*(0 + s) = s^2 = 0.04
    v = LogMixVar(a=0.2, b=0.2, c=0.0, d=1.0)
    assert abs(v.diff(1.0) - 0.04) < 1e-12

    # d=0 is floored to 1e-8; result must be finite and positive
    v = LogMixVar(a=0.2, b=0.2, c=0.0, d=0.0)
    assert np.isfinite(v.value(1.0)) and v.value(1.0) > 0.0


def test_logmix_norm():
    with pytest.raises(ValueError):
        LogMixNorm(w0=[0.6, 0.4], beta=[1.0])  # beta length mismatch

    # n_mix=1: norm = w0/logmix_f(1, 1) = 1.0/0.6
    n = LogMixNorm(w0=[1.0], beta=[1.0])
    assert abs(n.value(1.0) - 1.0 / 0.6) < 1e-12

    # n_mix=1: dnorm = -w0/f^2 * df = -1.0/0.36 * 0.32
    n = LogMixNorm(w0=[1.0], beta=[1.0])
    expected = -1.0 / (0.6 * 0.6) * 0.32
    assert abs(n.diff(1.0) - expected) < 1e-12


def test_logmix_weight():
    with pytest.raises(ValueError):
        LogMixWeight(component=0, w0=[0.6, 0.4], beta=[1.0])

    # n_mix=1: weight always equals 1.0
    wt = LogMixWeight(component=0, w0=[1.0], beta=[1.0])
    assert abs(wt.value(1.0) - 1.0) < 1e-12

    n = wt.norm.value(1.0)
    n_diff = wt.norm.diff(1.0)
    with pytest.raises(ValueError):
        wt.diff_given_norm(0.0, n, n_diff)  # t <= 0

    # For n_mix=1, weight=1 for all t, so diff=0
    wt = LogMixWeight(component=0, w0=[1.0], beta=[1.0])
    assert abs(wt.diff(1.0)) < 1e-12


def test_get_logmix_parameters_n_mix2():
    # n_mix=2, second component weight=0.3
    p = [0.2, 0.2, 0.2, 0.0, 1.0,   # component 0
         0.3, 0.1,                    # w1, shift1
         0.2, 0.2, 0.2, 0.0, 1.0]    # component 1
    d, is_ok = get_logmix_parameters(2, p)
    assert is_ok
    assert abs(d['w'][1] - 0.3) < 1e-12
    assert abs(d['w'][0] - 0.7) < 1e-12

def test_get_logmix_parameters_checks():
    with pytest.raises(ValueError):
        get_logmix_parameters(1, [0.2, 0.2])  # expects 5, got 2

    with pytest.raises(ValueError):
        get_logmix_parameters(0, [])

    # w1=1.5 → tmp_w = -0.5 < weight_floor → is_ok=False
    p = [0.2, 0.2, 0.2, 0.0, 1.0,
         1.5, 0.0,
         0.2, 0.2, 0.2, 0.0, 1.0]
    d, is_ok = get_logmix_parameters(2, p)
    assert not is_ok


def test_logmix_raises():
    m = LogMix(n_mix=1)
    with pytest.raises(RuntimeError):
        m.price(1.0, np.asarray([1.0]), True, 1.0)
    with pytest.raises(RuntimeError):
        m.pdf(1.0, np.asarray([1.0]), 1.0)
    with pytest.raises(ValueError):
        make_logmix1().pdf(0.0, np.asarray([1.0]), 1.0)
    with pytest.raises(RuntimeError):
        m.cdf(1.0, np.asarray([1.0]), 1.0)
    with pytest.raises(ValueError):
        make_logmix1().cdf(0.0, np.asarray([1.0]), 1.0)
    with pytest.raises(RuntimeError):
        m.check_params()
    with pytest.raises(RuntimeError):
        m.dump_data()


def test_logmix_n_params():
    assert LogMix(n_mix=1).n_params == 5
    assert LogMix(n_mix=2).n_params == 12
    assert LogMix(n_mix=3).n_params == 19
    assert len(LogMix(n_mix=1).initial_point()) == 5
    assert len(LogMix(n_mix=2).initial_point()) == 12
    b = LogMix(n_mix=1).bounds()
    assert len(b.lb) == 5
    b = LogMix(n_mix=2).bounds()
    assert len(b.lb) == 12
    m = make_logmix1()
    is_ok, penalty = m.check_params()
    assert is_ok
    assert penalty == 0.0
    m = LogMix(n_mix=2)
    # w1=1.5 → first weight negative → is_ok=False
    p = [0.2, 0.2, 0.2, 0.0, 1.0,  1.5, 0.0,  0.2, 0.2, 0.2, 0.0, 1.0]
    m.update_params(p)
    is_ok, penalty = m.check_params()
    assert not is_ok
    assert penalty == constants.FLOAT_INFTY
    m = LogMix(n_mix=1, check_fwd_var=True)
    m.update_params(_LOGMIX_PARAMS_1)  # flat 20% vol → fwd var always positive
    is_ok, penalty = m.check_params()
    assert is_ok
    m = make_logmix1()
    d = m.dump_data()
    assert d['type'] == 'LogMix1'
    assert len(d['params']) == 5


def test_logmix_black_call_atm_value():
    # ATM: f=k=1, stdev=0.2; Black ATM call = f*(2*N(stdev/2)-1)
    m = make_logmix1()
    test = m.black(1.0, True, 1.0, 0.2)
    # d1=0.1, d2=-0.1: call = N(0.1) - N(-0.1)
    expected = scipy_norm.cdf(0.1) - scipy_norm.cdf(-0.1)
    assert abs(test - expected) < 1e-12

    # ATM CDF for lognormal with mu=0: N(stdev/2) = N(0.1)
    test = m.cdf(1.0, np.asarray([1.0]), 1.0)
    expected = scipy_norm.cdf(0.1)
    assert abs(test - expected) < 1e-8


def test_logmix_taylor_parameters():
    m = make_logmix1()
    w, w_d, mu, mu_d, v, v_d = m.taylor_parameters(1.0)
    assert len(w) == 1 and len(v) == 1
    assert abs(w_d[0]) < 1e-12


def test_logmix_local_vol():
    # t < 5/365 → recursive call; result must still be positive
    m = make_logmix1()
    lv = m.local_vol(0.001, np.asarray([1.0]))
    assert np.all(lv >= 0.0)

    # ts=0 (< 5/365): uses te-based stdev; flat vol → result = 0.2
    lv = m.local_vol_step(0.0, 1.0, np.asarray([1.0]))
    assert abs(lv[0] - 0.2) < 1e-6

    # ts=0.5 >= 5/365; flat vol → result = 0.2
    m = make_logmix1()
    lv = m.local_vol_step(0.5, 1.0, np.asarray([1.0]))
    assert abs(lv[0] - 0.2) < 1e-6


def test_logmix_pdf():
    model = make_logmix1()
    expiry = 1.0
    fwd = 0.04
    strikes = np.asarray([0.03, 0.04, 0.05])
    test = model.pdf(expiry, strikes, fwd)
    ref = np.asarray([27.15024656, 49.61906844, 19.05342396])
    assert np.allclose(test, ref, rtol=0.0, atol=1e-8)


def test_logmix_pdf_integrates_to_one():
    """Integral of pdf over (0, ∞) must be ≈ 1."""
    model = make_logmix1()
    integral, _ = quad(lambda k: model.pdf(1.0, k, 1.0), 0.2, 6.0)
    assert abs(integral - 1.0) < 1e-8


def test_logmix_cdf_consistent_with_pdf():
    """CDF(b) - CDF(a) must equal ∫_a^b pdf(k) dk"""
    model = make_logmix1()
    t, fwd, a, b = 1.0, 1.0, 0.8, 1.2

    cdf_diff = model.cdf(t, b, fwd) - model.cdf(t, a, fwd)
    integral, _ = quad(lambda k: model.pdf(t, k, fwd), a, b)
    assert abs(cdf_diff - integral) < 1e-5


def test_logmix_objective():
    surface = LogMix(2)
    t = np.asarray([0.5, 1.5, 2.5])
    k = np.asarray([90., 100., 110.])
    f = np.asarray([95., 105., 115.])
    mkt_vols = np.asarray([0.30, 0.25, 0.20])
    mkt_prices = np.asarray([10.30, 8.25, 5.20])
    params = surface.initial_point()
    builder = TsIvObjectiveBuilder(surface, t, k, f, mkt_vols, mkt_prices)
    test = builder.objective(params)
    assert isequal(test, 7.268371270480672)


def test_logmix():
    surface = LogMix(3)
    params = surface.initial_point()
    surface.update_params(params)

    t = np.asarray([0.5, 1.5, 2.5])
    k = np.asarray([90, 100, 110])
    f = np.asarray([95, 105, 115])
    is_call = True
    test = surface.calculate(t, k, is_call, f)
    ref = np.asarray([8.09016928, 12.68788175, 16.77192795])
    assert np.allclose(test, ref, rtol=0.0, atol=1e-8)


def test_logmix_from_file():
    name, date = 'ABC', dt.datetime(2025, 12, 15)
    calib = default_calibration_repository()[date]
    ivol = calib.get_impliedvol(name, 'LogMix3')
    n_mix = ivol.n_mix
    params = ivol.params
    assert n_mix == 3
    assert len(params) == 19


_FLAT_VAR = [1.0, 0.2, 0.2, 0.0, 1.0]        # beta, a, b, c, d: flat 20% vol
_DECREASING_VAR = [1.0, 0.5, 0.1, 0.0, 0.5]  # vol falls from 50% to 10% fast enough for total variance to fall


def test_logmix_density_is_the_pdf():
    m = make_logmix1()
    k = np.array([80.0, 100.0, 120.0])
    np.testing.assert_array_equal(m.density(1.0, 100.0, k), m.pdf(1.0, k, 100.0))


def test_logmix_check_params_first_shift_below_minus_one():
    m = LogMix(n_mix=2)
    m.update_params(_FLAT_VAR + [0.5, 3.0] + _FLAT_VAR)  # shift0 = -w1.n1 / w0 = -3
    assert m.check_params() == (False, constants.FLOAT_INFTY)


def test_logmix_check_params_negative_forward_variance():
    """ The first component fails, so the scan stops early in both loops """
    params = _DECREASING_VAR + [0.3, 0.0] + _FLAT_VAR
    m = LogMix(n_mix=2, check_fwd_var=True)
    m.update_params(params)
    assert m.check_params() == (False, constants.FLOAT_INFTY)
    m = LogMix(n_mix=2)  # The same parameters pass without the forward variance check
    m.update_params(params)
    assert m.check_params() == (True, 0.0)
