import numpy as np
import pytest
import scipy.optimize as opt
from sdevpy.maths.constants import DEATH_PENALTY
from sdevpy.volatility.impliedvol.models import cubicvol
from sdevpy.volatility.impliedvol.models.cubicvol import (
    calculate_epsilon,
    create_section,
    cubicvol_check_params,
    is_valid_left,
    is_valid_right,
)

_PARAMS = [0.25, 0.1, 0.25, 0.30, 0.28]  # atm, skew, kurt, vl, vr
_CONFIG = {'atm': 0.25, 'skew': 0.1, 'kurt': 0.25, 'vl': 0.30, 'vr': 0.28}
# Valid parameter sets covering vr above, at and below atm, zero skew, a floored right wing and steep wings
_VALID = [(0.25, 0.1, 0.25, 0.30, 0.28), (0.25, 0.1, 0.25, 0.30, 0.25), (0.25, 0.1, 0.25, 0.30, 0.24),
          (0.25, 0.0, 0.25, 0.30, 0.28), (0.05, 0.5, 0.5, 0.30, 0.10), (0.25, 0.3, 1.0, 0.50, 0.90)]


def test_cubicvol_create_section():
    config = {'atm': 0.25, 'skew': 0.1, 'kurt': 0.25, 'vl': 0.30, 'vr': 0.28}
    section = create_section(1.0, param_config=config)
    assert section.params[0] == 0.25

    section = create_section(1.0)
    d = section.dump_params()
    assert set(d.keys()) == {'atm', 'skew', 'kurt', 'vl', 'vr'}


def test_cubicvol_check_params():
    section = create_section(1.0)
    is_ok, penalty = section.check_params()
    assert is_ok
    assert penalty == 0.0

    section.params = np.array([-0.1, 0.1, 0.25, 0.30, 0.28])  # negative atm
    is_ok, penalty = section.check_params()
    assert not is_ok

    is_ok, penalty, epsl, epsr = cubicvol_check_params([0.25, 0.1])  # only 2 params
    assert not is_ok


def test_cubicvol_is_valid():
    # vl < atm → invalid
    assert not is_valid_left(atm=0.25, skew=0.1, kurt=0.25, vl=0.20)
    assert not is_valid_right(atm=0.25, skew=-0.1, kurt=0.25, vr=0.28)


def test_cubicvol_calculate_epsilon():
    # delta_v=0 and is_right=True, skew != 0 → returns kurt^2 / (4*skew)
    atm, skew, kurt, vr = 0.25, 0.1, 0.25, 0.25
    eps = calculate_epsilon(atm, skew, kurt, vr, is_right=True)
    expected = kurt * kurt / (4.0 * skew)
    assert abs(eps - expected) < 1e-10

    with pytest.raises(RuntimeError):
        calculate_epsilon(0.25, 0.1, 0.25, 0.20, is_right=False)  # vl < atm


def test_cubicvol_formula():
    t = 1.5
    atm, skew, kurt, vl, vr = 0.25, 0.1, 0.25, 0.30, 0.27
    m = np.asarray([0.5, 1.0, 2.0]) # Moneyness
    log_m = np.log(m) # Log-moneyness

    test = cubicvol.cubicvol(t, log_m, atm, skew, kurt, vl, vr)
    ref = np.asarray([0.3, 0.25, 0.249886])
    assert np.allclose(test, ref, rtol=0.0, atol=1e-8)


# ---------------------------------------------------------------------------------------------------------------
# cubicvol formula: shape
# ---------------------------------------------------------------------------------------------------------------
def _slope(f, x, h=1e-5):
    return (f(x + h) - f(x - h)) / (2.0 * h)


@pytest.mark.parametrize("params", _VALID)
def test_atm_value(params):
    assert cubicvol.cubicvol(1.0, 0.0, *params) == pytest.approx(params[0], abs=1e-15)


@pytest.mark.parametrize("params", _VALID)
def test_flat_wings_reach_vl_and_vr(params):
    vl, vr = params[3], params[4]
    vols = cubicvol.cubicvol(1.0, np.array([-50.0, -10.0, 10.0, 50.0]), *params)
    np.testing.assert_allclose(vols, [vl, vl, vr, vr], rtol=1e-12)


@pytest.mark.parametrize("params", _VALID)
def test_smooth_at_atm(params):
    """ Both cubics share value, slope (-skew in x) and curvature (2 kurt in x) at ATM """
    atm, skew, kurt = params[:3]
    f = lambda x: cubicvol.cubicvol(1.0, x, *params)  # noqa: E731
    h = 1e-4
    left_slope = (f(0.0) - f(-h)) / h
    right_slope = (f(h) - f(0.0)) / h
    assert left_slope == pytest.approx(-skew, abs=2.0 * kurt * h + 1e-8)
    assert right_slope == pytest.approx(-skew, abs=2.0 * kurt * h + 1e-8)
    left_curv = (f(0.0) - 2.0 * f(-h) + f(-2.0 * h)) / h**2
    right_curv = (f(2.0 * h) - 2.0 * f(h) + f(0.0)) / h**2
    assert left_curv == pytest.approx(2.0 * kurt, abs=1e-3)
    assert right_curv == pytest.approx(2.0 * kurt, abs=1e-3)


def test_smooth_at_wing_junctions():
    """ The cubic is capped at its turning point, so the slope goes continuously to 0 """
    atm, skew, kurt, vl, vr = _PARAMS
    epsl, epsr = calculate_epsilon(atm, skew, kurt, vl, False), calculate_epsilon(atm, skew, kurt, vr, True)
    soll = (kurt + np.sqrt(kurt**2 + 3.0 * epsl * skew)) / (3.0 * epsl)
    solr = (-kurt - np.sqrt(kurt**2 - 3.0 * epsr * skew)) / (3.0 * epsr)
    f = lambda x: cubicvol.cubicvol(1.0, x, *_PARAMS)  # noqa: E731
    xl, xr = -soll, -solr  # Junctions in log-moneyness (x_ = -x / sqrt(t))
    assert f(xl) == pytest.approx(vl, rel=1e-12) and f(xr) == pytest.approx(vr, rel=1e-12)
    assert abs(_slope(f, xl)) < 1e-4 and abs(_slope(f, xr)) < 1e-4  # C1 only: O(h) error across the junction
    assert abs(_slope(f, xl + 1e-2)) > 1e-3 and abs(_slope(f, xr - 1e-2)) > 1e-3  # Not flat inside


def test_wings_monotone_towards_flat_levels():
    x = np.linspace(-3.0, 0.0, 301)
    left = cubicvol.cubicvol(1.0, x, *_PARAMS)
    assert np.all(np.diff(left) <= 1e-15)  # Decreasing from vl down to atm


@pytest.mark.parametrize("t", [0.25, 2.0, 10.0])
def test_time_scaling(t):
    x = np.linspace(-1.0, 1.0, 9)
    np.testing.assert_allclose(cubicvol.cubicvol(t, x, *_PARAMS), cubicvol.cubicvol(1.0, x / np.sqrt(t), *_PARAMS),
                               rtol=1e-14)


@pytest.mark.parametrize("t", [0.0, 1e-8, -1e-8])
def test_tiny_time_is_floored(t):
    x = np.array([-1e-4, 0.0, 1e-4])
    np.testing.assert_allclose(cubicvol.cubicvol(t, x, *_PARAMS), cubicvol.cubicvol(1e-6, x, *_PARAMS), rtol=1e-14)


def test_scalar_and_array_inputs():
    x = np.array([-0.5, 0.0, 0.3])
    out = cubicvol.cubicvol(1.0, x, *_PARAMS)
    assert out.shape == (3,)
    for xi, oi in zip(x, out, strict=True):
        assert float(cubicvol.cubicvol(1.0, xi, *_PARAMS)) == pytest.approx(oi, rel=1e-15)


def test_vol_floored_at_zero():
    params = (0.05, 0.5, 0.5, 0.30, 0.10)  # Right cubic dips below zero before turning up to vr
    x = np.linspace(-1.0, 3.0, 401)
    vols = cubicvol.cubicvol(1.0, x, *params)
    assert np.all(vols >= 0.0)
    assert np.any(vols == 0.0)


def test_cubicvol_equals_cubicvoleps_with_epsilons():
    atm, skew, kurt, vl, vr = _PARAMS
    epsl, epsr = calculate_epsilon(atm, skew, kurt, vl, False), calculate_epsilon(atm, skew, kurt, vr, True)
    x = np.linspace(-2.0, 2.0, 21)
    np.testing.assert_array_equal(cubicvol.cubicvol(1.5, x, *_PARAMS),
                                  cubicvol.cubicvoleps(1.5, x, atm, skew, kurt, epsl, epsr))
    np.testing.assert_array_equal(cubicvol.cubicvoleps_formula(1.5, x, [atm, skew, kurt, epsl, epsr]),
                                  cubicvol.cubicvoleps(1.5, x, atm, skew, kurt, epsl, epsr))


def test_cubicvoleps_zero_epsilons_are_uncapped_quadratics():
    atm, skew, kurt = 0.25, 0.1, 0.25
    x = np.array([-3.0, -1.0, 0.5, 2.0])
    xs = -x
    expected = np.maximum(atm + xs * (skew + xs * kurt), 0.0)
    np.testing.assert_allclose(cubicvol.cubicvoleps(1.0, x, atm, skew, kurt, 0.0, 0.0), expected, rtol=1e-14)


def test_cubicvoleps_negative_discriminant_is_uncapped():
    atm, skew, kurt, epsl, epsr = 0.25, 0.1, 0.1, -0.5, 0.5  # kurt^2 + 3 epsl skew < 0, kurt^2 - 3 epsr skew < 0
    x = np.array([-2.0, 2.0])
    xs = -x
    expected_l = atm + xs[0] * (skew + xs[0] * (kurt - epsl * xs[0]))
    expected_r = max(atm + xs[1] * (skew + xs[1] * (kurt + epsr * xs[1])), 0.0)
    np.testing.assert_allclose(cubicvol.cubicvoleps(1.0, x, atm, skew, kurt, epsl, epsr), [expected_l, expected_r])


@pytest.mark.xfail(strict=True, reason="kurt=0 passes is_valid_right (the threshold check is skipped), but "
                   "calculate_epsilon then returns epsr=0, so the right wing never flattens at vr and falls "
                   "linearly to the 0 floor")
def test_zero_kurt_right_wing_reaches_vr():
    params = [0.25, 0.1, 0.0, 0.30, 0.28]
    is_ok = cubicvol_check_params(params)[0]
    assert not is_ok or cubicvol.cubicvol(1.0, 50.0, *params) == pytest.approx(params[4])


# ---------------------------------------------------------------------------------------------------------------
# Validity checks and epsilons
# ---------------------------------------------------------------------------------------------------------------
@pytest.mark.parametrize("params", _VALID)
def test_check_params_valid_returns_epsilons(params):
    atm, skew, kurt, vl, vr = params
    is_ok, penalty, epsl, epsr = cubicvol_check_params(list(params))
    assert is_ok and penalty == 0.0
    assert epsl == calculate_epsilon(atm, skew, kurt, vl, False)
    assert epsr == calculate_epsilon(atm, skew, kurt, vr, True)


@pytest.mark.parametrize("params", [[-0.1, 0.1, 0.25, 0.30, 0.28], [0.25, -0.1, 0.25, 0.30, 0.28],
                                    [0.25, 0.1, 0.25, -0.30, 0.28], [0.25, 0.1, 0.25, 0.30, -0.28],
                                    [0.25, 0.1, 0.25, 0.20, 0.28],   # vl < atm
                                    [0.25, 0.1, 0.25, 0.30, 0.22],   # vr below the right-wing minimum
                                    [0.25, 0.1, -0.1, 0.30, 0.28],   # Negative kurt rejected on the right
                                    [0.25, 0.1, 0.25, 0.30], [0.25, 0.1, 0.25, 0.30, 0.28, 0.0]])
def test_check_params_invalid(params):
    is_ok, penalty, epsl, epsr = cubicvol_check_params(params)
    assert not is_ok and penalty == DEATH_PENALTY
    assert epsl is None or epsr is None


def test_is_valid_left():
    assert is_valid_left(0.25, 0.1, 0.25, 0.30)
    assert is_valid_left(0.25, 0.1, -0.5, 0.30)  # Negative kurt allowed on the left
    assert not is_valid_left(0.25, 0.1, 0.25, 0.25)  # vl must be strictly above atm
    assert not is_valid_left(0.25, 0.1, 0.25, 0.25 + 5e-8)
    assert not is_valid_left(-0.1, -0.1, -0.1, -0.05)  # All negative


def test_is_valid_right():
    atm, skew, kurt = 0.25, 0.1, 0.25
    floor = atm - skew**2 / (3.0 * kurt)
    assert is_valid_right(atm, skew, kurt, 0.28)
    assert is_valid_right(atm, skew, kurt, floor + 1e-6)
    assert not is_valid_right(atm, skew, kurt, floor)
    assert not is_valid_right(atm, skew, -0.1, 0.28)
    assert not is_valid_right(atm, skew, kurt, -0.01)
    assert not is_valid_right(atm, 0.0, 0.0, atm)  # Degenerate: flat with nothing to fit
    assert is_valid_right(atm, 0.1, 0.0, 0.10)  # kurt = 0 skips the floor check


def test_calculate_epsilon_left_closed_form():
    atm, skew, kurt, vl = _PARAMS[:4]
    dv = vl - atm
    expected = (2.0 * skew**3 + 9.0 * skew * kurt * dv + 2.0 * (skew**2 + 3.0 * kurt * dv) ** 1.5) / (27.0 * dv**2)
    assert calculate_epsilon(atm, skew, kurt, vl, False) == pytest.approx(expected, rel=1e-14)


def test_calculate_epsilon_right_closed_form():
    atm, skew, kurt, vr = _PARAMS[0], _PARAMS[1], _PARAMS[2], _PARAMS[4]
    dv = vr - atm
    expected = (-2.0 * skew**3 - 9.0 * skew * kurt * dv + 2.0 * (skew**2 + 3.0 * kurt * dv) ** 1.5) / (27.0 * dv**2)
    assert calculate_epsilon(atm, skew, kurt, vr, True) == pytest.approx(expected, rel=1e-14)


def test_calculate_epsilon_errors():
    with pytest.raises(RuntimeError, match="Invalid CubicVol left parameters"):
        calculate_epsilon(0.25, 0.1, 0.25, 0.25, False)
    with pytest.raises(RuntimeError, match="Invalid CubicVol right parameters"):
        calculate_epsilon(0.25, 0.1, 0.25, 0.20, True)
    with pytest.raises(RuntimeError, match="Discrimant is negative"):
        calculate_epsilon(0.25, 0.1, -0.5, 0.30, False)  # skew^2 + 3 kurt (vl - atm) < 0


def test_check_params_catches_negative_discriminant():
    # Left side fails on the discriminant (right side alone would also reject the negative kurt)
    assert cubicvol_check_params([0.25, 0.1, -0.5, 0.30, 0.28])[:2] == (False, DEATH_PENALTY)


def test_sample_params():
    params = cubicvol.sample_params(1.0)
    np.testing.assert_allclose(params, [0.25, 0.1, 0.25, 0.30, 0.28])
    np.testing.assert_allclose(cubicvol.sample_params(3.0, vol=0.4), [0.4, 0.1, 0.25, 0.45, 0.43])
    assert cubicvol_check_params(params)[0]


# ---------------------------------------------------------------------------------------------------------------
# CubicVolSection
# ---------------------------------------------------------------------------------------------------------------
def test_section_value_uses_epsilons():
    section = create_section(1.5, _CONFIG)
    assert section.model == 'CubicVol' and section.time == 1.5
    _, _, epsl, epsr = cubicvol_check_params(_PARAMS)
    np.testing.assert_allclose(section.eff_params, [0.25, 0.1, 0.25, epsl, epsr])
    assert section.params == _PARAMS  # Original parameters kept
    x = np.linspace(-1.0, 1.0, 11)
    np.testing.assert_allclose(section.value(x), cubicvol.cubicvol(1.5, x, *_PARAMS), rtol=1e-14)


def test_section_invalid_params_value_raises():
    section = create_section(1.0, _CONFIG)
    section.update_params(np.array([0.25, 0.1, 0.25, 0.20, 0.28]))  # vl < atm
    assert section.eff_params is None
    assert section.check_params() == (False, DEATH_PENALTY)
    with pytest.raises(ValueError, match="Invalid CubicVol parameters"):
        section.value(0.0)


def test_section_recovers_after_valid_update():
    section = create_section(1.0, _CONFIG)
    section.update_params(np.array([0.25, 0.1, 0.25, 0.20, 0.28]))
    section.update_params(np.array([0.30, 0.1, 0.25, 0.35, 0.33]))
    assert section.value(0.0) == pytest.approx(0.30)


def test_section_update_params_copies():
    section = create_section(1.0, _CONFIG)
    new = np.array([0.30, 0.1, 0.25, 0.35, 0.33])
    section.update_params(new)
    new[:] = 0.0
    np.testing.assert_allclose(section.params, [0.30, 0.1, 0.25, 0.35, 0.33])
    assert section.value(0.0) == pytest.approx(0.30)


def test_section_dump_roundtrip():
    section = create_section(2.0, _CONFIG)
    data = section.dump()
    assert data == {'time': 2.0, 'model': 'CubicVol', 'params': _CONFIG}
    rebuilt = create_section(data['time'], data['params'])
    x = np.linspace(-1.0, 1.0, 7)
    np.testing.assert_array_equal(rebuilt.value(x), section.value(x))


def test_create_section_missing_key():
    config = dict(_CONFIG)
    del config['vr']
    with pytest.raises(KeyError, match="vr"):
        create_section(1.0, config)


def test_section_constraints():
    bounds = cubicvol.CubicVolSection(1.0).constraints()
    assert isinstance(bounds, opt.Bounds)
    np.testing.assert_array_equal(bounds.lb, [0.01, 0.0, -0.5, 0.01, 0.01])
    np.testing.assert_array_equal(bounds.ub, [1.5, 1.0, 3.0, 2.0, 2.0])
    sample = cubicvol.sample_params(1.0)
    assert np.all(bounds.lb <= sample) and np.all(sample <= bounds.ub)
