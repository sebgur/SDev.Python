import datetime as dt
import numpy as np
import pytest
from sdevpy.utilities import timegrids as tg
from sdevpy.calibration.rates.yieldcurve import InterpolatedYieldCurve
from sdevpy.calibration.rates.curvestack import CurveStack


VALDATE = dt.datetime(2025, 12, 15)
DATES = [VALDATE + dt.timedelta(days=round(365 * x)) for x in [0.25, 1, 2, 5, 10, 30]]
TIMES = tg.model_time(VALDATE, DATES)
DFS = np.exp(-(0.036 + 0.012 * (1 - np.exp(-TIMES / 4))) * TIMES)
# Grid times inside, on the nodes, at 0 and beyond both ends
T = np.unique(np.concatenate([[-0.5, 0.0, 1e-9], TIMES, np.linspace(0.01, 45.0, 300)]))

SCHEMES = [('zerorate', s) for s in ('linear', 'cubicspline', 'pchip', 'akima', 'bspline', 'linear-linear',
                                     'cubicspline-linear', 'cubicspline-builtin', 'pchip-builtin')]
SCHEMES += [(v, s) for v in ('discount', 'logdiscount')
            for s in ('linear', 'cubicspline', 'pchip', 'akima', 'linear-linear', 'cubicspline-builtin')]


def make_curve(interp_var='zerorate', interp_type='linear', n_pillars=None, shift=0.0, valdate=VALDATE):
    n_pillars = len(DATES) if n_pillars is None else n_pillars
    curve = InterpolatedYieldCurve(valdate=valdate, interp_var=interp_var, interp_type=interp_type)
    dates = [valdate + (d - VALDATE) for d in DATES[:n_pillars]]
    curve.set_data(dates, DFS[:n_pillars] * np.exp(-shift * TIMES[:n_pillars]))
    return curve


def reference(curve, t):
    """ Curve's own discount factors, NaN where it refuses to extrapolate """
    out = np.empty(len(t))
    for i, ti in enumerate(t):
        try:
            out[i] = curve.discount_float(np.array([ti]))[0]
        except ValueError:
            out[i] = np.nan
    return out


def assert_matches(stack, curves, t, atol=1e-13):
    got = stack.discount_float(t)
    assert got.shape == (len(curves), len(t))
    for row, curve in enumerate(curves):
        np.testing.assert_allclose(got[row], reference(curve, t), rtol=0, atol=atol, equal_nan=True)


@pytest.mark.parametrize("interp_var, interp_type", SCHEMES)
def test_single_curve_matches_curve(interp_var, interp_type):
    curve = make_curve(interp_var, interp_type)
    assert_matches(CurveStack([curve]), [curve], T)


def test_mixed_stack_matches_each_curve():
    """ All schemes in one stack, with different pillar counts and levels: padded rows stay independent """
    curves = [make_curve(v, s, shift=0.001 * i) for i, (v, s) in enumerate(SCHEMES)]
    curves += [make_curve('zerorate', 'linear', n_pillars=3), make_curve('zerorate', 'pchip', n_pillars=2),
               make_curve('logdiscount', 'linear', n_pillars=2)]
    assert_matches(CurveStack(curves), curves, T)


def test_interp_value_matches_interpolation():
    curves = [make_curve('zerorate', 'cubicspline'), make_curve('logdiscount', 'pchip', n_pillars=4)]
    t = np.linspace(0.0, 5.0, 51)
    got = CurveStack(curves).interp_value(t)
    for row, curve in enumerate(curves):
        np.testing.assert_allclose(got[row], curve.interp.value(t), rtol=0, atol=1e-14)


def test_discount_is_one_at_zero():
    curves = [make_curve(v, 'linear') for v in ('zerorate', 'discount', 'logdiscount')]
    np.testing.assert_allclose(CurveStack(curves).discount_float(0.0), 1.0, rtol=0, atol=1e-15)


def test_nan_where_extrapolation_is_not_allowed():
    """ Where the curve itself raises (no extrapolation), the stack returns NaN for that curve only """
    no_extrap, flat = make_curve('discount', 'linear'), make_curve('zerorate', 'linear')
    got = CurveStack([no_extrap, flat]).discount_float([-0.1, 40.0])
    assert np.all(np.isnan(got[0]))
    assert np.all(np.isfinite(got[1]))
    with pytest.raises(ValueError):
        no_extrap.discount_float(40.0)


def test_akima_builtin_is_nan_outside_grid():
    """ scipy Akima does not extend its polynomial: builtin extrapolation is NaN strictly outside the grid """
    curve = make_curve('zerorate', 'akima-builtin')
    got = CurveStack([curve]).discount_float([TIMES[0] / 2, TIMES[0], TIMES[-1], TIMES[-1] + 1.0])[0]
    assert np.isnan(got[0]) and np.isnan(got[3])
    np.testing.assert_allclose(got[1:3], DFS[[0, -1]], rtol=0, atol=1e-14)


def test_scalar_and_unsorted_times():
    curves = [make_curve('zerorate', 'cubicspline'), make_curve('logdiscount', 'linear')]
    stack = CurveStack(curves)
    assert stack.discount_float(1.5).shape == (2, 1)
    t = np.array([7.0, 0.3, 25.0, 2.0, 0.3])
    order = np.argsort(t)
    np.testing.assert_array_equal(stack.discount_float(t)[:, order], stack.discount_float(t[order]))


def test_times_are_relative_to_each_valdate():
    """ Same pillars shifted to a later valdate give the same discount factors at the same times """
    later = VALDATE + dt.timedelta(days=30)
    curves = [make_curve('zerorate', 'cubicspline'), make_curve('zerorate', 'cubicspline', valdate=later)]
    got = CurveStack(curves).discount_float(np.linspace(0.0, 30.0, 61))
    np.testing.assert_allclose(got[0], got[1], rtol=0, atol=1e-15)


def test_per_curve_times_match_each_curve():
    """ (n_curves, n_times): each row evaluated on its own times, mixed schemes and pillar counts """
    curves = [make_curve(v, s, shift=0.001 * i) for i, (v, s) in enumerate(SCHEMES)]
    curves += [make_curve('zerorate', 'linear', n_pillars=3), make_curve('logdiscount', 'linear', n_pillars=2)]
    rng = np.random.default_rng(0)
    t = np.sort(rng.choice(T, size=(len(curves), 40)), axis=1)
    got = CurveStack(curves).discount_float(t)
    assert got.shape == t.shape
    for row, curve in enumerate(curves):
        np.testing.assert_allclose(got[row], reference(curve, t[row]), rtol=0, atol=1e-13, equal_nan=True)


def test_per_curve_times_equal_shared_when_rows_equal():
    curves = [make_curve('zerorate', 'cubicspline'), make_curve('logdiscount', 'pchip')]
    stack = CurveStack(curves)
    t = np.linspace(0.0, 35.0, 50)
    np.testing.assert_array_equal(stack.discount_float(np.tile(t, (2, 1))), stack.discount_float(t))


def test_per_curve_times_wrong_shape_raises():
    stack = CurveStack([make_curve('zerorate', 'linear'), make_curve('zerorate', 'pchip')])
    with pytest.raises(ValueError, match="Per-curve times"):
        stack.discount_float(np.zeros((3, 4)))
