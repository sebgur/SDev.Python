import numpy as np
import datetime as dt
import pytest
from scipy.stats import norm
from sdevpy.volatility.impliedvol.models import biexp


def test_biexp_formula():
    t = 0.5
    params = biexp.sample_params(t)
    m = np.asarray([0.5, 1.0, 2.0]) # Moneyness
    log_m = np.log(m) # Log-moneyness

    test = biexp.biexp_formula(t, log_m, params)
    ref = np.asarray([0.29982632, 0.25, 0.27999992])
    assert np.allclose(test, ref, rtol=0.0, atol=1e-8)


PARAMS = [0.20, 0.35, 0.28, 0.15, 0.10, -0.3]  # f0, fl, fr, taul, taur, fp
CONFIG = dict(zip(['f0', 'fl', 'fr', 'taul', 'taur', 'fp'], PARAMS, strict=True))


def test_biexp_junction_is_c1():
    """ Value f0 and slope fp at the centre, from both sides """
    h = 1e-6
    assert float(biexp.biexp(0.0, *PARAMS)) == pytest.approx(0.20, abs=1e-15)
    right = (biexp.biexp(h, *PARAMS) - biexp.biexp(0.0, *PARAMS)) / h
    left = (biexp.biexp(0.0, *PARAMS) - biexp.biexp(-h, *PARAMS)) / h
    assert float(right) == pytest.approx(-0.3, abs=1e-5)
    assert float(left) == pytest.approx(-0.3, abs=1e-5)


def test_biexp_asymptotes():
    assert float(biexp.biexp(-20.0, *PARAMS)) == pytest.approx(0.35, abs=1e-12)
    assert float(biexp.biexp(20.0, *PARAMS)) == pytest.approx(0.28, abs=1e-12)


def test_biexp_closed_form():
    f0, fl, fr, taul, taur, fp = PARAMS
    x = np.array([-0.4, -0.05, 0.05, 0.4])
    ar, al = fp + (f0 - fr) / taur, fp - (f0 - fl) / taul
    expected = np.where(x >= 0, fr + (ar * x + f0 - fr) * np.exp(-x / taur),
                        fl + (al * x + f0 - fl) * np.exp(x / taul))
    np.testing.assert_allclose(biexp.biexp(x, *PARAMS), expected, rtol=0, atol=1e-15)


def test_biexp_wrong_param_count_raises():
    with pytest.raises(ValueError, match="Incorrect parameter size in BiExp: 5"):
        biexp.biexp(0.0, *PARAMS[:5])


@pytest.mark.parametrize("idx, value", [(0, -0.1), (1, 0.1), (2, -0.1), (3, -0.1), (4, -0.1)])
def test_biexp_invalid_params_raise(idx, value):
    params = list(PARAMS)
    params[idx] = value  # negative vol/tau, or fl < f0
    with pytest.raises(ValueError, match="Invalid BiExp parameters"):
        biexp.biexp(0.0, *params)


@pytest.mark.parametrize("idx, name", [(3, "taul"), (4, "taur")])
def test_biexp_zero_tau_raises(idx, name):
    params = list(PARAMS)
    params[idx] = 0.0  # passes biexp_check_params (tau >= 0), caught before dividing
    with pytest.raises(ValueError, match=f"{name}=0 is not an acceptable parameter"):
        biexp.biexp(0.0, *params)


@pytest.mark.parametrize("params, is_ok", [(PARAMS, True), (PARAMS[:5], False),
                                           ([0.2, 0.15, 0.28, 0.15, 0.1, 0.0], False),  # fl < f0
                                           ([0.2, 0.35, 0.28, 0.15, -0.1, 0.0], False),
                                           ([0.2, 0.35, 0.28, 0.15, 0.1, -5.0], True)])  # fp unconstrained
def test_biexp_check_params(params, is_ok):
    assert biexp.biexp_check_params(params) == (is_ok, 0.0 if is_ok else biexp.DEATH_PENALTY)


def test_create_section_from_config():
    section = biexp.create_section(0.5, CONFIG)
    assert isinstance(section, biexp.BiExpSection) and section.model == 'BiExp' and section.time == 0.5
    assert section.dump_params() == CONFIG
    assert section.dump() == {'time': 0.5, 'model': 'BiExp', 'params': CONFIG}
    assert section.check_params() == (True, 0.0)
    x = np.array([-0.2, 0.0, 0.3])
    np.testing.assert_array_equal(section.value(x), biexp.biexp(x, *PARAMS))


def test_create_section_sample():
    section = biexp.create_section(0.5)
    np.testing.assert_array_equal(section.params, biexp.sample_params(0.5))
    assert section.check_params() == (True, 0.0)


def test_sample_params():
    f0, fl, fr, taul, taur, fp = biexp.sample_params(4.0, vol=0.2)
    assert (f0, fl, fr, fp) == pytest.approx((0.2, 0.25, 0.23, 0.0), abs=1e-15)
    assert (taul, taur) == pytest.approx((0.2, 0.1), abs=1e-15)  # 0.5 vol sqrt(t), 0.25 vol sqrt(t)
    np.testing.assert_array_equal(biexp.sample_params(0.0), biexp.sample_params(1 / 365))  # time floored at 1D


def test_constraints():
    bounds = biexp.BiExpSection(1.0).constraints()
    np.testing.assert_array_equal(bounds.lb, [0.01, 0.01, 0.01, 0.01, 0.01, -2.0])
    np.testing.assert_array_equal(bounds.ub, [1.0, 1.0, 1.0, 2.0, 2.0, 2.0])
    p = biexp.sample_params(1.0)
    assert np.all(p >= bounds.lb) and np.all(p <= bounds.ub)


def test_generate_sample_data():
    valdate = dt.datetime(2025, 12, 15)
    terms = [0.25, 1.0, 2.0]
    expiries, fwds, strikes, vols = biexp.generate_sample_data(valdate, terms, base_vol=0.2)
    assert strikes.shape == vols.shape == (3, len(biexp.DFLT_PERCENTS))
    assert expiries.tolist() == [valdate + dt.timedelta(days=int(t * 365.25)) for t in terms]
    np.testing.assert_allclose(fwds, 100.0 * np.exp(0.02 * np.asarray(terms)), rtol=1e-15)
    assert np.all(np.diff(strikes, axis=1) > 0)  # increasing with the percentile
    for t, f, k, v in zip(terms, fwds, strikes, vols, strict=True):
        std = 0.2 * np.sqrt(t)
        np.testing.assert_allclose(np.log(k / f), -0.5 * std ** 2 + std * norm.ppf(biexp.DFLT_PERCENTS), rtol=1e-13)
        np.testing.assert_allclose(v, biexp.biexp(np.log(k / f), *biexp.sample_params(t, 0.2)), rtol=1e-13)
