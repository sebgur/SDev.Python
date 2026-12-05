""" Tests for sdevpy.calibration.eq.eqforward """
import datetime as dt

import numpy as np
import pytest

from sdevpy.calibration.eq.eqforward import EqForwardCurve
from sdevpy.market.eq.eqforwarddata import EqForwardData
from sdevpy.utilities import timegrids

VALDATE = dt.datetime(2025, 12, 15)
SPOT = 100.0
RATE = 0.04
EXPIRIES = [dt.datetime(2026, 3, 16), dt.datetime(2026, 6, 15), dt.datetime(2026, 12, 15), dt.datetime(2027, 12, 15)]
TIMES = np.asarray([timegrids.model_time(VALDATE, e) for e in EXPIRIES])
DIV_YIELDS = np.asarray([0.010, 0.015, 0.020, 0.018])  # Term structure of dividend yields
FWDS = SPOT * np.exp((RATE - DIV_YIELDS) * TIMES)


class FlatYieldCurve:
    """ Test double: flat continuously-compounded discount curve, vectorized on dates and times """
    def __init__(self, valdate, rate):
        self.valdate, self.rate = valdate, rate

    def discount(self, dates):
        return np.exp(-self.rate * timegrids.model_time(self.valdate, dates))

    def discount_float(self, t):
        return np.exp(-self.rate * np.asarray(t))


class SlopedYieldCurve(FlatYieldCurve):
    """ Test double: zero rate a + b t """
    def __init__(self, valdate, a, b):
        super().__init__(valdate, a)
        self.a, self.b = a, b

    def discount(self, dates):
        return self.discount_float(timegrids.model_time(self.valdate, dates))

    def discount_float(self, t):
        t = np.asarray(t)
        return np.exp(-(self.a + self.b * t) * t)


_YIELD_REASON = ("'yield' mode stores log(S * DF / F) / t = q - 2r instead of the dividend yield q, and rebuilds "
                 "with S * DF instead of S / DF: pillars round-trip, but interpolation/extrapolation act on q - 2r(t)")


def _data(expiries=EXPIRIES, fwds=FWDS):
    return EqForwardData(VALDATE, [{'expiry': e, 'forward': f} for e, f in zip(expiries, fwds, strict=True)])


def _curve(interp_var='yield', interp_type='cubicspline', data=None, yieldcurve='flat'):
    curve = EqForwardCurve(valdate=VALDATE, interp_var=interp_var, interp_type=interp_type)
    yc = FlatYieldCurve(VALDATE, RATE) if yieldcurve == 'flat' else yieldcurve
    curve.calibrate(_data() if data is None else data, SPOT, yc)
    return curve


# ---------------------------------------------------------------------------------------------------------------
# Construction
# ---------------------------------------------------------------------------------------------------------------
def test_defaults():
    curve = EqForwardCurve(valdate=VALDATE)
    assert curve.snapdate == VALDATE and curve.name == ''
    assert (curve.interp_var, curve.interp_type) == ('yield', 'cubicspline')
    assert curve.dates is None and curve.fwds is None and curve.spot is None and curve.interp is None


def test_kwargs_are_lower_cased():
    snapdate = dt.datetime(2025, 12, 15, 17, 0)
    curve = EqForwardCurve(valdate=VALDATE, snapdate=snapdate, name='ABC', interp_var='Forward', interp_type='PCHIP')
    assert (curve.snapdate, curve.name, curve.interp_var, curve.interp_type) == (snapdate, 'ABC', 'forward', 'pchip')


def test_calibrate_stores_inputs():
    yc = FlatYieldCurve(VALDATE, RATE)
    curve = _curve(yieldcurve=yc)
    assert curve.spot == SPOT and curve.yieldcurve is yc
    assert list(curve.dates) == EXPIRIES
    np.testing.assert_array_equal(curve.fwds, FWDS)


def test_calibrate_on_unsorted_data_uses_sorted_pillars():
    order = [2, 0, 3, 1]
    data = _data([EXPIRIES[i] for i in order], FWDS[order])
    np.testing.assert_allclose(_curve(data=data).value(EXPIRIES), FWDS, rtol=1e-14)


# ---------------------------------------------------------------------------------------------------------------
# Yield interpolation
# ---------------------------------------------------------------------------------------------------------------
@pytest.mark.parametrize("interp_type", ['cubicspline', 'linear', 'pchip', 'akima'])
def test_yield_reproduces_pillar_forwards(interp_type):
    curve = _curve('yield', interp_type)
    np.testing.assert_allclose(curve.value(EXPIRIES), FWDS, rtol=1e-13)
    np.testing.assert_allclose(curve.value_float(TIMES), FWDS, rtol=1e-13)


@pytest.mark.xfail(strict=True, reason=_YIELD_REASON)
def test_yield_nodes_are_the_dividend_yields():
    curve = _curve('yield')
    np.testing.assert_allclose(curve.interp.x_grid, TIMES, rtol=1e-15)
    np.testing.assert_allclose(curve.interp.y_grid, DIV_YIELDS, rtol=1e-12)


@pytest.mark.parametrize("interp_type", ['cubicspline', 'linear', 'pchip'])
def test_yield_flat_dividend_yield_is_exact_everywhere(interp_type):
    q = 0.02
    data = _data(EXPIRIES, SPOT * np.exp((RATE - q) * TIMES))
    t = np.linspace(0.0, 5.0, 51)
    np.testing.assert_allclose(_curve('yield', interp_type, data).value_float(t), SPOT * np.exp((RATE - q) * t),
                               rtol=1e-13)


def test_yield_spot_at_valuation_date():
    curve = _curve('yield')
    assert float(curve.value(VALDATE)) == pytest.approx(SPOT, rel=1e-15)
    assert float(curve.value_float(0.0)) == pytest.approx(SPOT, rel=1e-15)


def test_yield_flat_extrapolation_of_the_yield():
    """ Outside the pillars the dividend yield is held flat, not the forward """
    curve = _curve('yield')
    t = np.asarray([0.05, 3.0, 10.0])
    q = np.asarray([DIV_YIELDS[0], DIV_YIELDS[-1], DIV_YIELDS[-1]])
    np.testing.assert_allclose(curve.value_float(t), SPOT * np.exp((RATE - q) * t), rtol=1e-13)


@pytest.mark.xfail(strict=True, reason=_YIELD_REASON)
def test_yield_extrapolation_with_sloped_rates():
    """ Flat dividend yield on a sloped rate curve: F(t) = S / DF(t) * exp(-q t) at every t """
    yc, q = SlopedYieldCurve(VALDATE, 0.02, 0.01), 0.02
    data = _data(EXPIRIES, SPOT / yc.discount_float(TIMES) * np.exp(-q * TIMES))
    t = np.asarray([0.1, 0.75, 2.0, 5.0])
    np.testing.assert_allclose(_curve('yield', yieldcurve=yc, data=data).value_float(t),
                               SPOT / yc.discount_float(t) * np.exp(-q * t), rtol=1e-12)


def test_yield_pillars_round_trip_with_sloped_rates():
    yc = SlopedYieldCurve(VALDATE, 0.02, 0.01)
    np.testing.assert_allclose(_curve('yield', yieldcurve=yc).value(EXPIRIES), FWDS, rtol=1e-13)


def test_yield_between_pillars_linear_in_yield():
    curve = _curve('yield', 'linear')
    t = 0.5 * (TIMES[1] + TIMES[2])
    q = 0.5 * (DIV_YIELDS[1] + DIV_YIELDS[2])
    assert float(curve.value_float(t)) == pytest.approx(SPOT * np.exp((RATE - q) * t), rel=1e-13)


def test_yield_requires_a_yield_curve():
    curve = EqForwardCurve(valdate=VALDATE)
    with pytest.raises(RuntimeError, match="Yield curve must be provided"):
        curve.calibrate(_data(), SPOT)


def test_yield_value_without_yield_curve():
    curve = _curve('yield')
    curve.yieldcurve = None
    with pytest.raises(RuntimeError, match="Missing yield curve"):
        curve.value_float(1.0)


@pytest.mark.xfail(strict=True, reason="In 'yield' mode the interpolation has one node per pillar (no t=0 node, "
                   "unlike 'forward' mode), and every interpolator needs at least two nodes: a single-pillar curve "
                   "cannot be calibrated")
def test_yield_single_pillar_is_a_flat_dividend_yield():
    q = 0.02
    data = _data(EXPIRIES[2:3], SPOT * np.exp((RATE - q) * TIMES[2:3]))
    t = np.asarray([0.25, 1.0, 3.0])
    np.testing.assert_allclose(_curve('yield', data=data).value_float(t), SPOT * np.exp((RATE - q) * t),
                               rtol=1e-13)


# ---------------------------------------------------------------------------------------------------------------
# Forward interpolation
# ---------------------------------------------------------------------------------------------------------------
@pytest.mark.parametrize("interp_type", ['cubicspline', 'linear', 'pchip'])
def test_forward_reproduces_pillars_and_spot(interp_type):
    curve = _curve('forward', interp_type, yieldcurve=None)
    np.testing.assert_allclose(curve.value(EXPIRIES), FWDS, rtol=1e-14)
    assert float(curve.value(VALDATE)) == pytest.approx(SPOT, rel=1e-15)


def test_forward_nodes_include_the_spot_at_t0():
    curve = _curve('forward', yieldcurve=None)
    np.testing.assert_allclose(curve.interp.x_grid, np.concatenate([[0.0], TIMES]), rtol=1e-15)
    np.testing.assert_allclose(curve.interp.y_grid, np.concatenate([[SPOT], FWDS]), rtol=1e-15)


def test_forward_does_not_need_a_yield_curve():
    curve = _curve('forward', yieldcurve=None)
    assert curve.yieldcurve is None
    assert np.isfinite(curve.value_float(0.7))


def test_forward_linear_between_nodes():
    curve = _curve('forward', 'linear', yieldcurve=None)
    t = np.asarray([0.5 * TIMES[0], 0.5 * (TIMES[1] + TIMES[2])])
    expected = np.interp(t, np.concatenate([[0.0], TIMES]), np.concatenate([[SPOT], FWDS]))
    np.testing.assert_allclose(curve.value_float(t), expected, rtol=1e-14)


def test_forward_flat_extrapolation():
    curve = _curve('forward', yieldcurve=None)
    np.testing.assert_allclose(curve.value_float([5.0, 30.0]), FWDS[-1], rtol=1e-15)
    assert float(curve.value_float(-0.1)) == pytest.approx(SPOT, rel=1e-15)


def test_forward_single_pillar():
    data = _data(EXPIRIES[2:3], FWDS[2:3])
    curve = _curve('forward', 'linear', data=data, yieldcurve=None)
    t = 0.5 * TIMES[2]
    assert float(curve.value_float(t)) == pytest.approx(0.5 * (SPOT + FWDS[2]), rel=1e-14)


# ---------------------------------------------------------------------------------------------------------------
# Common behaviour
# ---------------------------------------------------------------------------------------------------------------
@pytest.mark.parametrize("interp_var", ['yield', 'forward'])
def test_value_scalar_and_list(interp_var):
    curve = _curve(interp_var)
    dates = [dt.datetime(2026, 1, 15), dt.datetime(2026, 9, 1), dt.datetime(2030, 1, 1)]
    vec = curve.value(dates)
    assert vec.shape == (3,)
    for d, v in zip(dates, vec, strict=True):
        assert np.shape(curve.value(d)) == ()
        assert float(curve.value(d)) == pytest.approx(v, rel=1e-14)


@pytest.mark.parametrize("interp_var", ['yield', 'forward'])
def test_value_equals_value_float_on_model_time(interp_var):
    curve = _curve(interp_var)
    d = dt.datetime(2026, 9, 1)
    assert float(curve.value(d)) == float(curve.value_float(timegrids.model_time(VALDATE, d)))


@pytest.mark.parametrize("interp_var", ['yield', 'forward'])
@pytest.mark.parametrize("bad", [VALDATE, dt.datetime(2025, 6, 1)])
def test_expiry_not_after_valdate_raises(interp_var, bad):
    data = _data([bad] + EXPIRIES, np.concatenate([[SPOT], FWDS]))
    with pytest.raises(RuntimeError, match="Expiry before or at valuation date"):
        _curve(interp_var, data=data)


def test_unknown_interp_var():
    curve = EqForwardCurve(valdate=VALDATE, interp_var='price')
    with pytest.raises(RuntimeError, match="Unknown forward interpolation variable: price"):
        curve.calibrate(_data(), SPOT, FlatYieldCurve(VALDATE, RATE))


def test_unknown_interp_var_at_valuation():
    curve = _curve('forward', yieldcurve=None)
    curve.interp_var = 'price'
    with pytest.raises(RuntimeError, match="Unknown forward interpolation variable: price"):
        curve.value_float(1.0)


def test_unknown_interp_type():
    with pytest.raises(ValueError, match="Unknown interpolator type 'quintic'"):
        _curve('forward', 'quintic', yieldcurve=None)
