import datetime as dt
import numpy as np
import json
import pytest
import scipy.optimize as opt
from scipy.integrate import quad
from sdevpy.pricingcontext import default_calibration_repository, default_market_repository
from sdevpy.utilities.tools import isequal
from sdevpy.volatility.impliedvol.impliedvol_calib import TsIvCalibrator, TsIvObjectiveBuilder
from sdevpy.volatility.impliedvol.models.tssvi1 import TsSvi1
from sdevpy.volatility.impliedvol.models.tssvi2 import TsSvi2
from sdevpy.maths import constants
from sdevpy.volatility.impliedvol.models import svi


_CALIB_NAME   = "ABC"
_CALIB_DATE   = dt.datetime(2025, 12, 15)
_CALIB_CONFIG = {'optimizer': 'SLSQP', 'tol': 1e-6}


def test_tssvi2_objective():
    surface = TsSvi2()
    t = np.asarray([0.5, 1.5, 2.5])
    k = np.asarray([90., 100., 110.])
    f = np.asarray([95., 105., 115.])
    mkt_vols = np.asarray([0.30, 0.25, 0.20])
    mkt_prices = None
    params = surface.initial_point()
    # params = [0.20, 0.25, 0.10, 2.5, 0.1, 0.1, 0.1, 0.1, 0.1, 0.1, 0.1]
    builder = TsIvObjectiveBuilder(surface, t, k, f, mkt_vols, mkt_prices)
    test = builder.objective(params)
    assert isequal(test, 0.04752866204709)
    # assert isequal(test, 0.065354183239)


def test_tssvi2():
    surface = TsSvi2()
    params = surface.initial_point()
    # params = [0.20, 0.25, 0.10, 2.5, 0.1, 0.1, 0.1, 0.1, 0.1, 0.1, 0.1]
    surface.update_params(params)

    t = np.asarray([0.5, 1.5, 2.5])
    k = np.asarray([90, 100, 110])
    f = np.asarray([95, 105, 115])
    is_call = True
    test = surface.calculate(t, k, is_call, f)
    ref = np.asarray([0.28002666, 0.27620326, 0.27544121])
    assert np.allclose(test, ref, rtol=0.0, atol=1e-8)


def test_tssvi1_objective():
    surface = TsSvi1()
    t = np.asarray([0.5, 1.5, 2.5])
    k = np.asarray([90., 100., 110.])
    f = np.asarray([95., 105., 115.])
    mkt_vols = np.asarray([0.30, 0.25, 0.20])
    mkt_prices = None
    params = [0.20, 0.25, 0.10, 2.5, 0.1, 0.1, 0.1, 0.1, 0.1, 0.1, 0.1]
    builder = TsIvObjectiveBuilder(surface, t, k, f, mkt_vols, mkt_prices)
    test = builder.objective(params)
    assert isequal(test, 0.0997965850768)


def test_tssvi1():
    surface = TsSvi1()
    params = [0.20, 0.25, 0.10, 2.5, 0.1, 0.1, 0.1, 0.1, 0.1, 0.1, 0.1]
    surface.update_params(params)

    t = np.asarray([0.5, 1.5, 2.5])
    k = np.asarray([90, 100, 110])
    f = np.asarray([95, 105, 115])
    is_call = True
    test = surface.calculate(t, k, is_call, f)
    ref = np.asarray([0.28683819, 0.32803753, 0.35367168])
    assert np.allclose(test, ref, rtol=0.0, atol=1e-8)


def test_tssvi1_calibrate():
    """ Full round-trip: load market data → calibrate → check RMSE and validity """
    mkt = default_market_repository()[_CALIB_DATE]
    calib = default_calibration_repository()[_CALIB_DATE]
    fwd_curve = calib.get_eqforwardcurves([_CALIB_NAME], mkt)[0]
    option_data = mkt.get_eqvoldata(_CALIB_NAME)
    mkt_data = {'option_data': option_data, 'forward_curve': fwd_curve}

    model = TsSvi1()
    calibrator = TsIvCalibrator(model, _CALIB_CONFIG)
    calibrator.calibrate(mkt_data)

    # Model must be set at the optimum after calibrate()
    assert model.params is not None

    # Cross-strike RMSE must be under 50 bps
    assert calibrator.result.fun < 0.005

    # All model vols must be finite and positive at the calibrated params
    vols = model.calculate(calibrator.times, calibrator.strikes, True, calibrator.fwds)
    assert np.all(np.isfinite(vols))
    assert np.all(vols > 0)


_MODELS = [TsSvi1, TsSvi2]


def _model(cls, params=None):
    m = cls()
    m.update_params(m.initial_point() if params is None else params)
    return m


def _with(cls, **changes):
    """ Initial point with some parameters replaced, by name """
    names = {TsSvi1: ['s0', 'sinf', 'chi', 'tau', 'alpha', 'beta', 'r', 'x0star', 'lambda0', 'gamma', 'delta'],
             TsSvi2: ['v0', 'vinf', 'chi', 'tau_v', 'alpha', 'beta', 'rho0', 'rhoinf', 'tau_rho', 'm0', 'minf',
                      'tau_m', 's0', 'sinf', 'tau_s']}[cls]
    params = list(cls().initial_point())
    for k, v in changes.items():
        params[names.index(k)] = v
    return params


def _total_variance(model, t, log_x):
    a, b, r, m, s = model.smile_parameters(np.asarray(t, dtype=float), model.params)
    xm = log_x - m
    return a + b * (r * xm + np.sqrt(xm**2 + s**2))


def _inst_var(cls, params, u):
    """ Instantaneous variance f(u) = d wstar / du, Rebonato-like (plus the TsSvi1 lambda term) """
    if cls is TsSvi1:
        s0, sinf, chi, tau, alpha, beta, r, _, _, gamma, delta = params
        extra = alpha * gamma * (1.0 - r * r) * u ** (beta + delta)
        return sinf**2 + (s0**2 - sinf**2 + chi * u) * np.exp(-u / tau) + extra
    v0, vinf, chi, tau_v = params[:4]
    return vinf**2 + (v0**2 - vinf**2 + chi * u) * np.exp(-u / tau_v)


# ---------------------------------------------------------------------------------------------------------------
# Construction, parameters, bounds, dump
# ---------------------------------------------------------------------------------------------------------------
@pytest.mark.parametrize("cls, n", [(TsSvi1, 11), (TsSvi2, 15)])
def test_construction(cls, n):
    m = cls()
    assert m.n_params == n and m.calculable_at_zero is False and m.tmax == 42 and m.params is None
    assert cls(tmax=10).tmax == 10
    assert len(m.initial_point()) == n


@pytest.mark.parametrize("cls, n", [(TsSvi1, 11), (TsSvi2, 15)])
def test_get_parameters_wrong_size(cls, n):
    with pytest.raises(ValueError, match=f"The number of parameters should be {n} for {cls.__name__}"):
        cls().get_parameters([0.1] * (n - 1))


@pytest.mark.parametrize("cls", _MODELS)
def test_update_params_stores_float_array(cls):
    m = cls()
    m.update_params(list(m.initial_point()))
    assert isinstance(m.params, np.ndarray) and m.params.dtype == float


@pytest.mark.parametrize("cls", _MODELS)
@pytest.mark.parametrize("keep_feasible", [False, True])
def test_bounds_contain_initial_point(cls, keep_feasible):
    m = cls()
    bounds = m.bounds(keep_feasible=keep_feasible)
    assert isinstance(bounds, opt.Bounds)
    assert len(bounds.lb) == len(bounds.ub) == m.n_params
    assert np.all(bounds.keep_feasible == keep_feasible)
    x0 = m.initial_point()
    assert np.all(bounds.lb <= x0) and np.all(x0 <= bounds.ub)


@pytest.mark.parametrize("cls", _MODELS)
def test_initial_point_is_valid(cls):
    assert _model(cls).check_params() == (True, 0.0)


@pytest.mark.parametrize("cls", _MODELS)
def test_dump(cls, tmp_path):
    m = _model(cls)
    assert m.dump_data() == {'type': cls.__name__, 'params': list(m.initial_point())}
    file = tmp_path / "iv.json"
    m.dump(file)
    assert json.loads(file.read_text()) == m.dump_data()


@pytest.mark.parametrize("cls", _MODELS)
def test_dump_without_params(cls):
    with pytest.raises(RuntimeError, match="Call update_params"):
        cls().dump_data()


# ---------------------------------------------------------------------------------------------------------------
# Smile parameters: structure common to both models
# ---------------------------------------------------------------------------------------------------------------
@pytest.mark.parametrize("cls", _MODELS)
@pytest.mark.parametrize("t", [0.0, -0.5, 1e-12])
def test_smile_parameters_not_calculable_at_zero(cls, t):
    m = _model(cls)
    with pytest.raises(ValueError, match=f"{cls.__name__} is not calculable at t = 0"):
        m.smile_parameters(np.asarray([0.5, t]), m.params)


@pytest.mark.parametrize("cls", _MODELS)
def test_smile_parameters_vectorized(cls):
    m = _model(cls)
    t = np.asarray([0.01, 0.25, 1.0, 5.0, 30.0])
    vec = m.smile_parameters(t, m.params)
    for i, ti in enumerate(t):
        sca = m.smile_parameters(np.asarray(ti), m.params)
        for v, s in zip(vec, sca, strict=True):
            assert np.asarray(v)[i] == pytest.approx(float(s), rel=1e-14, abs=1e-15)


@pytest.mark.parametrize("cls", _MODELS)
@pytest.mark.parametrize("t", [0.05, 0.5, 2.0, 10.0])
def test_minimum_total_variance_is_wstar(cls, t):
    """ Both models are built so that the smile's minimum total variance is wstar(t) = int_0^t f(u) du """
    m = _model(cls)
    a, b, r, mm, s = [float(np.asarray(z)) for z in m.smile_parameters(np.asarray(t), m.params)]
    wmin = a + b * s * np.sqrt(1.0 - r * r)
    wstar = quad(lambda u: _inst_var(cls, m.params, u), 0.0, t, epsabs=1e-14, epsrel=1e-12)[0]
    assert wmin == pytest.approx(wstar, rel=1e-9)
    xmin = mm - r * s / np.sqrt(1.0 - r * r)  # Location of the SVI minimum
    res = opt.minimize_scalar(lambda x: float(_total_variance(m, t, x)), bracket=(xmin - 0.5, xmin + 0.5))
    assert res.fun == pytest.approx(wmin, rel=1e-9)
    assert res.x == pytest.approx(xmin, abs=1e-4)


@pytest.mark.parametrize("cls", _MODELS)
def test_short_end_variance_rate_is_v0(cls):
    m = _model(cls)
    t = 1e-6
    a, b, r, _, s = [float(np.asarray(z)) for z in m.smile_parameters(np.asarray(t), m.params)]
    assert (a + b * s * np.sqrt(1.0 - r * r)) / t == pytest.approx(m.params[0] ** 2, rel=1e-4)


@pytest.mark.parametrize("cls", _MODELS)
def test_b_is_power_law(cls):
    m = _model(cls)
    alpha, beta = m.params[4], m.params[5]
    t = np.asarray([0.1, 1.0, 7.0])
    np.testing.assert_allclose(m.smile_parameters(t, m.params)[1], alpha * t**beta, rtol=1e-14)


@pytest.mark.parametrize("cls", _MODELS)
def test_minimum_total_variance_increases_with_time(cls):
    m = _model(cls)
    t = np.linspace(0.01, 40.0, 400)
    a, b, r, _, s = m.smile_parameters(t, m.params)
    assert np.all(np.diff(a + b * s * np.sqrt(1.0 - r * r)) > 0.0)


# ---------------------------------------------------------------------------------------------------------------
# Model-specific term structures
# ---------------------------------------------------------------------------------------------------------------
def test_tssvi1_smile_parameter_formulas():
    m = _model(TsSvi1)
    s0, sinf, chi, tau, alpha, beta, r, x0star, lambda0, gamma, delta = m.params
    t = np.asarray([0.2, 1.5, 6.0])
    _, _, rr, mm, s = m.smile_parameters(t, m.params)
    lam = lambda0 + gamma / (delta + 1.0) * t ** (delta + 1.0)
    np.testing.assert_array_equal(rr, np.full_like(t, r))  # Constant correlation, broadcast to t
    np.testing.assert_allclose(s, lam * np.sqrt(1.0 - r * r), rtol=1e-14)
    np.testing.assert_allclose(mm - r * lam, x0star - r * (lam - lambda0), rtol=1e-12)  # Minimum at xstar


def test_tssvi2_term_structure_limits():
    m = _model(TsSvi2)
    v0, vinf, chi, tau_v, alpha, beta, rho0, rhoinf, tau_rho, m0, minf, tau_m, s0, sinf, tau_s = m.params
    _, _, r, mm, s = m.smile_parameters(np.asarray([1e-10, 1e4]), m.params)
    np.testing.assert_allclose(r, [rho0, rhoinf], rtol=1e-8)
    np.testing.assert_allclose(mm, [m0, minf], rtol=1e-6, atol=1e-12)
    np.testing.assert_allclose(s, [s0, sinf], rtol=1e-3)


def test_tssvi2_long_end_variance_rate_is_vinf():
    m = _model(TsSvi2, _with(TsSvi2, chi=0.0))
    t1, t2 = 300.0, 400.0
    a, b, r, _, s = m.smile_parameters(np.asarray([t1, t2]), m.params)
    w = a + b * s * np.sqrt(1.0 - r * r)
    assert (w[1] - w[0]) / (t2 - t1) == pytest.approx(m.params[1] ** 2, rel=1e-10)


# ---------------------------------------------------------------------------------------------------------------
# calculate / volatility / taylor_dx
# ---------------------------------------------------------------------------------------------------------------
@pytest.mark.parametrize("cls", _MODELS)
def test_calculate_requires_params(cls):
    with pytest.raises(RuntimeError, match="No parameters set in model yet"):
        cls().calculate(1.0, np.asarray([100.0]), True, 100.0)


@pytest.mark.parametrize("cls", _MODELS)
def test_calculate_is_the_svi_formula(cls):
    m = _model(cls)
    t, f = 1.25, 100.0
    k = np.asarray([70.0, 90.0, 100.0, 115.0, 140.0])
    expected = svi.svi_formula(t, np.log(k / f), m.smile_parameters(np.asarray(t), m.params))
    np.testing.assert_allclose(m.calculate(t, k, True, f), expected, rtol=1e-14)
    np.testing.assert_allclose(m.calculate(t, k, True, f), np.sqrt(_total_variance(m, t, np.log(k / f)) / t),
                               rtol=1e-13)


@pytest.mark.parametrize("cls", _MODELS)
def test_calculate_depends_on_moneyness_only(cls):
    m = _model(cls)
    k = np.asarray([80.0, 100.0, 125.0])
    np.testing.assert_allclose(m.calculate(0.8, k, True, 100.0), m.calculate(0.8, 2.0 * k, False, 200.0),
                               rtol=1e-14)
    np.testing.assert_allclose(m.volatility(0.8, k / 100.0), m.calculate(0.8, k, True, 100.0), rtol=1e-14)


@pytest.mark.parametrize("cls, changes", [(TsSvi1, {'r': 1.5}), (TsSvi1, {'delta': -1.0}),
                                          (TsSvi2, {'rho0': -1.2}), (TsSvi2, {'rhoinf': 1.1})])
def test_calculate_invalid_global_params_returns_nan(cls, changes):
    m = _model(cls, _with(cls, **changes))
    out = m.calculate(1.0, np.asarray([90.0, 100.0]), True, 100.0)
    assert out.shape == (2,) and np.all(np.isnan(out))


@pytest.mark.parametrize("cls", _MODELS)
@pytest.mark.parametrize("t", [0.1, 1.0, 5.0])
def test_taylor_dx_matches_finite_differences(cls, t):
    m = _model(cls)
    x = np.asarray([0.7, 0.9, 1.0, 1.1, 1.4])
    vol, d1, d2 = m.taylor_dx(t, x)
    h = 1e-4 * x
    up, mid, dn = m.volatility(t, x + h), m.volatility(t, x), m.volatility(t, x - h)
    np.testing.assert_allclose(vol, mid, rtol=1e-13)
    np.testing.assert_allclose(d1, (up - dn) / (2.0 * h), rtol=1e-5, atol=1e-10)
    np.testing.assert_allclose(d2, (up + dn - 2.0 * mid) / h**2, rtol=1e-4, atol=1e-6)


# ---------------------------------------------------------------------------------------------------------------
# Parameter checks
# ---------------------------------------------------------------------------------------------------------------
@pytest.mark.parametrize("cls", _MODELS)
def test_check_without_params(cls):
    assert cls().check_global_params() == (False, constants.FLOAT_INFTY)
    assert cls().check_params() == (False, constants.FLOAT_INFTY)


@pytest.mark.parametrize("cls, changes", [
    (TsSvi1, {'r': -1.01}), (TsSvi1, {'r': 1.01}), (TsSvi1, {'delta': -1.0}),
    (TsSvi1, {'alpha': 2.0, 'beta': 0.5}),                              # alpha * tmax^beta > 4 / (1 + |r|)
    (TsSvi1, {'chi': -0.05, 'tau': 1e-8}),                              # chi != 0 needs tau > 0
    (TsSvi1, {'s0': 0.3, 'sinf': 0.01, 'chi': -0.5, 'tau': 1.0}),       # Instantaneous variance goes negative
    (TsSvi2, {'rho0': -1.01}), (TsSvi2, {'rhoinf': 1.01}),
    (TsSvi2, {'alpha': 2.0, 'beta': 0.5}),
    (TsSvi2, {'chi': -0.05, 'tau_v': 1e-8}),
    (TsSvi2, {'v0': 0.3, 'vinf': 0.01, 'chi': -0.5, 'tau_v': 1.0})])
def test_check_global_params_invalid(cls, changes):
    m = _model(cls, _with(cls, **changes))
    assert m.check_global_params() == (False, constants.FLOAT_INFTY)
    assert m.check_params() == (False, constants.FLOAT_INFTY)


def test_negative_instantaneous_variance_case_is_really_negative():
    params = _with(TsSvi1, s0=0.3, sinf=0.01, chi=-0.5, tau=1.0)
    u = np.linspace(0.0, 20.0, 2001)
    assert _inst_var(TsSvi1, params, u).min() < 0.0


@pytest.mark.parametrize("cls", _MODELS)
def test_tmax_drives_the_rogers_tehranchi_check(cls):
    params = _with(cls, alpha=1.0, beta=0.5)  # alpha * t^beta crosses 4 / (1 + |rho|) around t = 9
    m_short, m_long = cls(tmax=5), cls(tmax=42)
    m_short.update_params(params)
    m_long.update_params(params)
    assert m_short.check_global_params()[0] and not m_long.check_global_params()[0]


def test_tssvi2_rogers_tehranchi_uses_the_largest_correlation():
    params = _with(TsSvi2, alpha=2.5, beta=0.01, rho0=-0.2, rhoinf=-0.9)  # 2.5 * 42^0.01 ~ 2.60 > 4 / 1.9
    assert not _model(TsSvi2, params).check_global_params()[0]
    params = _with(TsSvi2, alpha=2.5, beta=0.01, rho0=-0.2, rhoinf=-0.2)  # < 4 / 1.2
    assert _model(TsSvi2, params).check_global_params()[0]


@pytest.mark.parametrize("cls, changes", [(TsSvi1, {'chi': 0.0}), (TsSvi2, {'chi': 0.0}),
                                          (TsSvi1, {'chi': 0.05}), (TsSvi2, {'chi': 0.05})])
def test_check_global_params_no_minimum_to_check(cls, changes):
    """ chi = 0: no extremum. chi > 0: the extremum is a maximum, nothing to check """
    assert _model(cls, _with(cls, **changes)).check_global_params() == (True, 0.0)


@pytest.mark.xfail(strict=True, reason="check_global_params calls isequal(chi, tol), i.e. tests chi == 1e-6 instead "
                   "of chi ~ 0 (signature isequal(a, b, tol)): chi = 0 still goes through the tau < tol rejection")
@pytest.mark.parametrize("cls, changes", [(TsSvi1, {'chi': 0.0, 'tau': 1e-8}), (TsSvi2, {'chi': 0.0, 'tau_v': 1e-8})])
def test_zero_chi_skips_the_extremum_check(cls, changes):
    """ chi = 0: f(u) = vinf + (v0 - vinf) exp(-u / tau) > 0 for any tau > 0, short tau included """
    assert _model(cls, _with(cls, **changes)).check_global_params() == (True, 0.0)


@pytest.mark.parametrize("cls, changes", [(TsSvi1, {'r': 1.0}), (TsSvi2, {'rho0': 1.0, 'rhoinf': 1.0}),
                                          (TsSvi2, {'rho0': -1.0, 'rhoinf': -1.0})])
def test_check_params_local_failure(cls, changes):
    """ |rho| = 1 passes the global check but fails the SVI check on the sampled expiries """
    m = _model(cls, _with(cls, **changes))
    assert m.check_global_params()[0]
    assert m.check_params() == (False, constants.FLOAT_INFTY)


@pytest.mark.xfail(strict=True, reason="The chi < 0 check evaluates the instantaneous variance at its turning point "
                   "t* = tau - (v0 - vinf) / chi without checking t* > 0: with v0 < vinf the turning point is in the "
                   "past, the variance is monotone and positive on [0, inf), but the parameters are rejected")
@pytest.mark.parametrize("cls, changes", [(TsSvi1, {'s0': 0.1, 'sinf': 0.2, 'chi': -0.01, 'tau': 1.0}),
                                          (TsSvi2, {'v0': 0.1, 'vinf': 0.2, 'chi': -0.01, 'tau_v': 1.0})])
def test_negative_chi_with_turning_point_in_the_past_is_valid(cls, changes):
    params = _with(cls, **changes)
    u = np.linspace(0.0, 50.0, 5001)
    assert _inst_var(cls, params, u).min() > 0.009  # Monotone from v0^2 = 0.01 up to vinf^2
    assert _model(cls, params).check_global_params() == (True, 0.0)
