import numpy as np
import datetime as dt
import pytest
import scipy.optimize as opt
from scipy.stats import norm
from sdevpy.maths import constants
from sdevpy.volatility.impliedvol.models import vsvi


def test_vsvi_formula():
    t = 1.5
    vstar, b, rho, xstar, lambda_ = 0.25, 0.1 / t, -0.25, 0.0, 0.25 * t
    mx = np.asarray([0.5, 1.0, 2.0]) # Moneyness
    log_m = np.log(mx) # Log-moneyness

    test = vsvi.vsvi(log_m, vstar, b, rho, xstar, lambda_)
    # print(test)
    ref = np.asarray([0.28327209, 0.25, 0.27122271])
    assert np.allclose(test, ref, rtol=0.0, atol=1e-8)


_PARAMS = [0.20, 0.30, -0.40, 0.05, 0.10]  # vstar, b, rho, xstar, lambda
_CONFIG = {'vstar': 0.20, 'b': 0.30, 'rho': -0.40, 'xstar': 0.05, 'lambda': 0.10}


# ---------------------------------------------------------------------------------------------------------------
# vsvi formula: shape
# ---------------------------------------------------------------------------------------------------------------
def test_vsvi_closed_form():
    x = np.linspace(-1.0, 1.0, 11)
    vstar, b, rho, xstar, lambda_ = _PARAMS
    xm = x - xstar
    expected = vstar + b * (rho * xm + np.sqrt(xm**2 - 2.0 * rho * lambda_ * xm + lambda_**2) - lambda_)
    np.testing.assert_allclose(vsvi.vsvi(x, *_PARAMS), expected, rtol=1e-14)


def test_vsvi_minimum_is_vstar_at_xstar():
    vstar, xstar = _PARAMS[0], _PARAMS[3]
    assert vsvi.vsvi(xstar, *_PARAMS) == pytest.approx(vstar, abs=1e-15)
    res = opt.minimize_scalar(lambda x: vsvi.vsvi(x, *_PARAMS), bounds=(-2.0, 2.0), method='bounded',
                              options={'xatol': 1e-10})
    assert res.x == pytest.approx(xstar, abs=1e-6)
    assert res.fun == pytest.approx(vstar, abs=1e-12)


def test_vsvi_never_below_vstar():
    x = np.linspace(-5.0, 5.0, 2001)
    assert np.all(vsvi.vsvi(x, *_PARAMS) >= _PARAMS[0] - 1e-15)


def test_vsvi_asymptotic_slopes():
    _, b, rho, _, _ = _PARAMS
    h = 1.0
    right = (vsvi.vsvi(1e4 + h, *_PARAMS) - vsvi.vsvi(1e4, *_PARAMS)) / h
    left = (vsvi.vsvi(-1e4 - h, *_PARAMS) - vsvi.vsvi(-1e4, *_PARAMS)) / h
    assert right == pytest.approx(b * (1.0 + rho), rel=1e-6)
    assert left == pytest.approx(b * (1.0 - rho), rel=1e-6)


def test_vsvi_translation_in_xstar():
    x = np.linspace(-0.5, 0.5, 7)
    shifted = list(_PARAMS)
    shifted[3] += 0.2
    np.testing.assert_allclose(vsvi.vsvi(x + 0.2, *shifted), vsvi.vsvi(x, *_PARAMS), rtol=1e-14)


def test_vsvi_flat_when_b_zero():
    x = np.linspace(-1.0, 1.0, 5)
    np.testing.assert_allclose(vsvi.vsvi(x, 0.2, 0.0, -0.4, 0.0, 0.1), 0.2)


def test_vsvi_lambda_zero_is_hockey_stick():
    x = np.array([-0.4, -0.1, 0.0, 0.2, 0.6])
    vstar, b, rho = 0.2, 0.3, -0.4
    expected = vstar + b * (rho * x + np.abs(x))
    np.testing.assert_allclose(vsvi.vsvi(x, vstar, b, rho, 0.0, 0.0), expected, rtol=1e-14)


def test_vsvi_scalar_and_array_inputs():
    x = np.array([-0.3, 0.0, 0.4])
    out = vsvi.vsvi(x, *_PARAMS)
    assert out.shape == (3,)
    for xi, oi in zip(x, out, strict=True):
        assert vsvi.vsvi(xi, *_PARAMS) == pytest.approx(oi, rel=1e-15)


@pytest.mark.parametrize("n_params", [4, 6])
def test_vsvi_wrong_parameter_count(n_params):
    with pytest.raises(ValueError, match=f"Incorrect parameter size in vSVI: {n_params}"):
        vsvi.vsvi(0.0, *([0.1] * n_params))


@pytest.mark.parametrize("idx, value", [(0, -0.01), (1, -0.01), (2, 1.0), (2, -1.0), (4, -0.01)])
def test_vsvi_invalid_params_raise(idx, value):
    params = list(_PARAMS)
    params[idx] = value
    with pytest.raises(ValueError, match="Invalid vSVI parameters"):
        vsvi.vsvi(0.0, *params)


# ---------------------------------------------------------------------------------------------------------------
# vsvi_check_params / vsvi_formula / sample_params
# ---------------------------------------------------------------------------------------------------------------
def test_check_params_valid():
    assert vsvi.vsvi_check_params(_PARAMS) == (True, 0.0)


@pytest.mark.parametrize("params", [[0.0, 0.0, 0.0, 0.0, 0.0], [0.2, 0.3, 0.999, -10.0, 0.1],
                                    [0.2, 0.3, -0.999, 10.0, 0.1]])
def test_check_params_boundaries_accepted(params):
    assert vsvi.vsvi_check_params(params)[0]  # vstar, b, lambda >= 0, |rho| < 1, xstar free


@pytest.mark.parametrize("idx, value", [(0, -1e-8), (1, -1e-8), (2, 1.0), (2, -1.0), (2, 1.5), (4, -1e-8)])
def test_check_params_invalid(idx, value):
    params = list(_PARAMS)
    params[idx] = value
    assert vsvi.vsvi_check_params(params) == (False, constants.FLOAT_INFTY)


def test_vsvi_formula_wrapper_ignores_time():
    x = np.linspace(-0.5, 0.5, 5)
    expected = vsvi.vsvi(x, *_PARAMS)
    for t in [0.1, 1.0, 10.0]:
        np.testing.assert_array_equal(vsvi.vsvi_formula(t, x, _PARAMS), expected)


@pytest.mark.parametrize("t", [0.25, 1.0, 5.0])
def test_sample_params(t):
    params = vsvi.sample_params(t)
    np.testing.assert_allclose(params, [0.25, 0.1, -0.25, 0.0, 0.05 * t])
    assert vsvi.vsvi_check_params(params)[0]
    np.testing.assert_allclose(vsvi.sample_params(t, vol=0.4)[0], 0.4)


# ---------------------------------------------------------------------------------------------------------------
# VSviSection / create_section
# ---------------------------------------------------------------------------------------------------------------
def test_create_section_from_sample():
    section = vsvi.create_section(2.0)
    assert isinstance(section, vsvi.VSviSection)
    assert section.time == 2.0 and section.model == 'VSVI'
    np.testing.assert_allclose(section.params, vsvi.sample_params(2.0))


def test_create_section_from_config():
    section = vsvi.create_section(1.0, _CONFIG)
    np.testing.assert_allclose(section.params, _PARAMS)
    x = np.linspace(-0.5, 0.5, 5)
    np.testing.assert_allclose(section.value(x), vsvi.vsvi(x, *_PARAMS))


def test_create_section_config_takes_precedence_over_sample():
    section = vsvi.create_section(1.0, _CONFIG, fill_sample=True)
    np.testing.assert_allclose(section.params, _PARAMS)


def test_create_section_missing_key():
    config = dict(_CONFIG)
    del config['lambda']
    with pytest.raises(KeyError, match="lambda"):
        vsvi.create_section(1.0, config)


def test_section_dump_roundtrip():
    section = vsvi.create_section(1.5, _CONFIG)
    data = section.dump()
    assert data == {'time': 1.5, 'model': 'VSVI', 'params': _CONFIG}
    rebuilt = vsvi.create_section(data['time'], data['params'])
    np.testing.assert_allclose(rebuilt.params, section.params)


def test_section_check_params():
    section = vsvi.create_section(1.0, _CONFIG)
    assert section.check_params() == (True, 0.0)
    section.update_params(np.array([0.2, -0.1, 0.0, 0.0, 0.1]))
    assert section.check_params() == (False, constants.FLOAT_INFTY)


def test_section_update_params_copies():
    section = vsvi.create_section(1.0, _CONFIG)
    new = np.array([0.3, 0.2, 0.1, 0.0, 0.05])
    section.update_params(new)
    new[0] = 99.0
    assert section.params[0] == 0.3


def test_section_constraints():
    bounds = vsvi.VSviSection(1.0).constraints()
    assert isinstance(bounds, opt.Bounds)
    np.testing.assert_array_equal(bounds.lb, [0.0, -1.0, -1.0, -2.0, 0.0])
    np.testing.assert_array_equal(bounds.ub, [1.0, 4.0, 1.0, 2.0, 1.0])
    assert np.all(bounds.lb <= vsvi.sample_params(1.0)) and np.all(vsvi.sample_params(1.0) <= bounds.ub)


# ---------------------------------------------------------------------------------------------------------------
# generate_sample_data
# ---------------------------------------------------------------------------------------------------------------
_VALDATE = dt.datetime(2025, 3, 14)
_TERMS = [0.25, 1.0, 2.0]


def test_generate_sample_data_shapes():
    expiries, fwds, strikes, vols = vsvi.generate_sample_data(_VALDATE, _TERMS)
    n = len(vsvi.DFLT_PERCENTS)
    assert expiries.shape == (3,) and fwds.shape == (3,)
    assert strikes.shape == (3, n) and vols.shape == (3, n)


def test_generate_sample_data_expiries_and_forwards():
    expiries, fwds, _, _ = vsvi.generate_sample_data(_VALDATE, _TERMS)
    assert list(expiries) == [_VALDATE + dt.timedelta(days=int(t * 365.25)) for t in _TERMS]
    np.testing.assert_allclose(fwds, 100.0 * np.exp(0.02 * np.asarray(_TERMS)))


def test_generate_sample_data_strikes_and_vols():
    base_vol, percents = 0.3, [0.2, 0.5, 0.8]
    _, fwds, strikes, vols = vsvi.generate_sample_data(_VALDATE, _TERMS, base_vol=base_vol, percents=percents)
    for k, t in enumerate(_TERMS):
        std = base_vol * np.sqrt(t)
        logm = -0.5 * std**2 + std * norm.ppf(percents)
        np.testing.assert_allclose(np.log(strikes[k] / fwds[k]), logm, rtol=1e-12)
        np.testing.assert_allclose(vols[k], vsvi.vsvi(logm, base_vol, 0.1 / t, -0.25, 0.0, 0.25 * t), rtol=1e-14)
        assert np.all(np.diff(strikes[k]) > 0.0)
        assert np.all(vols[k] >= base_vol)
