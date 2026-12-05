import pytest
import datetime as dt
import numpy as np
import json
from sdevpy.utilities import timegrids as tg
from sdevpy.pricingcontext import default_calibration_repository
from sdevpy.calibration.rates import yieldcurve as ycrv
from sdevpy.calibration.rates.yieldcurve import InterpolatedYieldCurve
from sdevpy.calibration.rates.curvebasis import CurveBasis


VALDATE = dt.datetime(2025, 12, 15)
DATES = [VALDATE + dt.timedelta(days=round(365 * x)) for x in [0.5, 1, 2, 5, 10, 20, 30]]
TIMES = tg.model_time(VALDATE, DATES)
DFS = np.exp(-(0.036 + 0.012 * (1 - np.exp(-TIMES / 4))) * TIMES)
PER_END = ('not-a-knot', 'natural')


def make_curve(**kwargs):
    curve = InterpolatedYieldCurve(valdate=VALDATE, **kwargs)
    curve.set_data(DATES, DFS)
    return curve


def log_df_second_derivative(curve, t, e=1e-4):
    return (np.log(curve.discount_float(t + e)) - 2 * np.log(curve.discount_float(t))
            + np.log(curve.discount_float(t - e))) / e ** 2


def _make_curve(interp_var='zerorate', interp_type='linear'):
    valdate = dt.datetime(2026, 1, 1)
    curve = InterpolatedYieldCurve(valdate=valdate, interp_var=interp_var, interp_type=interp_type)
    dates = [dt.datetime(2026, 6, 1), dt.datetime(2027, 1, 1), dt.datetime(2028, 1, 1)]
    dfs = np.asarray([0.99, 0.97, 0.94])
    curve.set_data(dates, dfs)
    return curve, valdate, dates, dfs


def test_yieldcurve_mode():
    curve, valdate, dates, dfs = _make_curve(interp_var='discount')
    # Exact pillar: df should be recovered
    df = curve.discount(dates[0])
    assert abs(df - dfs[0]) < 1e-6

    curve, valdate, dates, dfs = _make_curve(interp_var='logdiscount')
    df = curve.discount(dates[1])
    assert abs(df - dfs[1]) < 1e-6

    curve, valdate, dates, dfs = _make_curve(interp_var='zerorate', interp_type='cubicspline')
    df = curve.discount(dates[0])
    assert 0.0 < df < 1.0

    with pytest.raises(RuntimeError):
        InterpolatedYieldCurve(valdate=dt.datetime(2026, 1, 1), interp_var='bogus')

    with pytest.raises(RuntimeError):
        InterpolatedYieldCurve(valdate=dt.datetime(2026, 1, 1),
                               interp_var='zerorate', interp_type='bogus')


def test_yieldcurve_set_data_past_date_raises():
    valdate = dt.datetime(2026, 1, 1)
    curve = InterpolatedYieldCurve(valdate=valdate, interp_var='zerorate')
    with pytest.raises(RuntimeError):
        curve.set_data([dt.datetime(2025, 12, 1)], [0.99])  # date <= valdate


def test_yieldcurve_dump_data_has_pillars():
    curve, valdate, dates, dfs = _make_curve()
    data = curve.dump_data()
    assert 'pillars' in data
    assert len(data['pillars']) == len(dates)


def test_yieldcurve_creation():
    valdate = dt.datetime(2026, 2, 15)

    # Create curve
    interp_var = 'zerorate'
    scheme = 'linear'
    curve = ycrv.InterpolatedYieldCurve(valdate=valdate, interp_var=interp_var, interp_type=scheme)

    # Create data
    zdates = [dt.datetime(2026, 3, 15), dt.datetime(2026, 8, 15), dt.datetime(2027, 2, 15),
              dt.datetime(2031, 2, 15), dt.datetime(2036, 2, 15), dt.datetime(2056, 2, 15)]
    zrs = np.asarray([0.01, 0.015, 0.020, 0.022, 0.025, 0.030])
    ztimes = tg.model_time(valdate, zdates)
    dfs = np.exp(-zrs * ztimes)

    # Set data
    curve.set_data(zdates, dfs)

    # Interpolate
    test_dates = [dt.datetime(2026, 3, 1), dt.datetime(2026, 6, 15), dt.datetime(2027, 2, 15),
                  dt.datetime(2046, 2, 15)]
    test = curve.discount(test_dates)
    ref = np.asarray([0.99961651, 0.99573301, 0.98019867, 0.57672856])
    assert np.allclose(test, ref, rtol=0.0, atol=1e-8)


def test_yieldcurve_reading():
    name, valdate = 'USD.SOFR.1D', dt.datetime(2025, 12, 15)

    # Test dates
    zdates = [dt.datetime(2026, 3, 12), dt.datetime(2026, 8, 15), dt.datetime(2027, 2, 15),
              dt.datetime(2031, 2, 12), dt.datetime(2056, 2, 27)]
    ztimes = tg.model_time(valdate, zdates)

    # Read curve
    calib = default_calibration_repository()[valdate]
    curve = calib.get_yieldcurve(name)
    dfs = curve.discount(zdates)
    test = -np.log(dfs) / ztimes
    ref = np.asarray([0.00589787, 0.01375476, 0.01850221, 0.02168115, 0.02991536])
    # print(test)
    assert np.allclose(test, ref, rtol=0.0, atol=1e-8)


def test_yieldcurve_unsorted():
    # Pass same pillars in reverse order; result must be identical
    valdate = dt.datetime(2026, 2, 15)

    # Create curve
    interp_var = 'zerorate'
    scheme = 'linear'
    curve_direct = ycrv.InterpolatedYieldCurve(valdate=valdate, interp_var=interp_var, interp_type=scheme)
    curve_reverse = ycrv.InterpolatedYieldCurve(valdate=valdate, interp_var=interp_var, interp_type=scheme)

    # Create data
    zdates = [dt.datetime(2026, 3, 15), dt.datetime(2026, 8, 15), dt.datetime(2027, 2, 15),
              dt.datetime(2031, 2, 15), dt.datetime(2036, 2, 15), dt.datetime(2056, 2, 15)]
    zrs = np.asarray([0.01, 0.015, 0.020, 0.022, 0.025, 0.030])
    ztimes = tg.model_time(valdate, zdates)
    dfs = np.exp(-zrs * ztimes)

    # Set data
    curve_direct.set_data(zdates, dfs)
    # print(zdates)
    # print(zdates[::-1])
    curve_reverse.set_data(zdates[::-1], dfs[::-1])

    test_dates = [dt.datetime(2026, 3, 1), dt.datetime(2026, 6, 15), dt.datetime(2027, 2, 15),
                  dt.datetime(2046, 2, 15)]

    assert np.allclose(curve_direct.discount(test_dates), curve_reverse.discount(test_dates), rtol=0.0, atol=1e-8)


def test_per_end_conditions_applied():
    """ Natural end: log-DF'' = 0 at the last node (flat forward); not-a-knot start: log-DF'' free at t = 0 """
    per_end = make_curve(interp_var='logdiscount', interp_type='cubicspline-linear', bc_type=PER_END)
    natural = make_curve(interp_var='logdiscount', interp_type='cubicspline-linear')
    assert abs(log_df_second_derivative(per_end, TIMES[-1] - 1e-3)) < 1e-5
    assert abs(log_df_second_derivative(natural, 1e-4)) < 1e-5
    assert abs(log_df_second_derivative(per_end, 1e-4)) > 1e-4
    np.testing.assert_allclose(per_end.discount_float(TIMES), DFS, rtol=0, atol=1e-14)  # still through the nodes


def test_default_unchanged():
    """ No bc_type: zero-rate cubic spline with flat extrapolation stays clamped (z' = 0 at the ends) """
    curve = make_curve(interp_var='zerorate', interp_type='cubicspline')
    assert curve.bc_type is None
    z = lambda t: -np.log(curve.discount_float(t)) / t
    assert abs((z(TIMES[-1]) - z(TIMES[-1] - 1e-4)) / 1e-4) < 1e-6


def test_bc_type_only_for_cubic_spline():
    with pytest.raises(ValueError):
        InterpolatedYieldCurve(valdate=VALDATE, interp_var='logdiscount', interp_type='pchip-linear', bc_type=PER_END)


@pytest.mark.parametrize("bc_type", [None, PER_END, ((1, 0.0), 'natural')])
def test_dump_and_reload(tmp_path, bc_type):
    curve = make_curve(interp_var='logdiscount', interp_type='cubicspline-linear', bc_type=bc_type)
    file = tmp_path / 'curve.json'
    curve.dump(str(file))
    loaded = ycrv.yieldcurve_from_file(file)
    assert loaded.bc_type == curve.bc_type
    t = np.linspace(0.01, 35.0, 200)
    np.testing.assert_allclose(loaded.discount_float(t), curve.discount_float(t), rtol=0, atol=1e-15)
    assert ('bc_type' in curve.dump_data()) == (bc_type is not None)  # files without bc_type unchanged


def test_basis_stays_linear():
    curve = InterpolatedYieldCurve(valdate=VALDATE, interp_var='logdiscount', interp_type='cubicspline-linear',
                                   bc_type=PER_END)
    assert CurveBasis(curve, TIMES, np.linspace(0.0, 30.0, 50)).linear


ALL_VARS = ['zerorate', 'discount', 'logdiscount']
ALL_INTERPS = ['linear', 'cubicspline', 'pchip', 'akima', 'bspline']


############ Pillars, t = 0 and shapes ############################################################

@pytest.mark.parametrize("interp_var", ALL_VARS)
@pytest.mark.parametrize("interp_type", ALL_INTERPS)
def test_pillars_repriced(interp_var, interp_type):
    curve = make_curve(interp_var=interp_var, interp_type=interp_type)
    np.testing.assert_allclose(curve.discount(DATES), DFS, rtol=0, atol=1e-14)
    np.testing.assert_allclose(curve.discount_float(TIMES), DFS, rtol=0, atol=1e-14)


@pytest.mark.parametrize("interp_var", ALL_VARS)
def test_discount_at_valdate_is_one(interp_var):
    curve = make_curve(interp_var=interp_var, interp_type='linear')
    assert np.isclose(curve.discount(VALDATE), 1.0, rtol=0, atol=1e-15)


@pytest.mark.parametrize("interp_var", ALL_VARS)
def test_short_end_before_first_pillar(interp_var):
    # zero-rate: flat zero rate; discount/log-discount: interpolated from the t = 0 node, no extrapolation
    curve = make_curve(interp_var=interp_var, interp_type='linear')
    t = np.array([0.05, 0.25, 0.45])
    df = curve.discount_float(t)
    assert np.all(df < 1.0) and np.all(df > DFS[0])
    if interp_var == 'zerorate':
        z0 = -np.log(DFS[0]) / TIMES[0]
        np.testing.assert_allclose(-np.log(df) / t, z0, rtol=1e-12)
    elif interp_var == 'discount':
        np.testing.assert_allclose(df, 1.0 + (DFS[0] - 1.0) * t / TIMES[0], rtol=1e-12)
    else:
        np.testing.assert_allclose(np.log(df), np.log(DFS[0]) * t / TIMES[0], rtol=1e-12)


def test_discount_shapes():
    curve = make_curve()
    assert np.ndim(curve.discount(DATES[2])) == 0
    assert curve.discount(DATES).shape == (len(DATES),)
    assert curve.discount_float(np.ones((2, 3))).shape == (2, 3)


def test_defaults_and_attributes():
    curve = InterpolatedYieldCurve(valdate=VALDATE, name='EUR.ESTR')
    assert curve.snapdate == VALDATE
    assert curve.name == 'EUR.ESTR'
    assert curve.interp_var == ycrv.YieldCurveVariable.ZERORATE
    assert curve.interp_type == 'cubicspline'
    assert curve.dates is None and curve.dfs is None
    snap = VALDATE + dt.timedelta(hours=18)
    assert InterpolatedYieldCurve(valdate=VALDATE, snapdate=snap).snapdate == snap


@pytest.mark.parametrize("interp_var, enum", [('ZeroRate', ycrv.YieldCurveVariable.ZERORATE),
                                              ('DISCOUNT', ycrv.YieldCurveVariable.DISCOUNT),
                                              ('LogDiscount', ycrv.YieldCurveVariable.LOGDISCOUNT)])
def test_interp_var_case_insensitive(interp_var, enum):
    assert InterpolatedYieldCurve(valdate=VALDATE, interp_var=interp_var).interp_var == enum


def test_interp_type_case_and_spaces():
    c1 = make_curve(interp_var='logdiscount', interp_type=' PCHIP - Linear ')
    c2 = make_curve(interp_var='logdiscount', interp_type='pchip-linear')
    t = np.linspace(0.1, 40.0, 50)
    np.testing.assert_allclose(c1.discount_float(t), c2.discount_float(t), rtol=0, atol=1e-15)


############ Interpolation behaviour ##############################################################

def test_logdiscount_linear_gives_piecewise_flat_forwards():
    curve = make_curve(interp_var='logdiscount', interp_type='linear')
    nodes = np.concatenate(([0.0], TIMES))
    log_dfs = np.concatenate(([0.0], np.log(DFS)))
    node_fwds = -np.diff(log_dfs) / np.diff(nodes)
    for i in range(len(TIMES)):
        t = np.linspace(nodes[i], nodes[i + 1], 7)[1:-1]
        e = 1e-6
        fwd = -(np.log(curve.discount_float(t + e)) - np.log(curve.discount_float(t - e))) / (2 * e)
        np.testing.assert_allclose(fwd, node_fwds[i], rtol=1e-6)


def test_zerorate_linear_interpolates_zero_rates():
    curve = make_curve(interp_var='zerorate', interp_type='linear')
    zrs = -np.log(DFS) / TIMES
    t = 0.5 * (TIMES[2] + TIMES[3])
    np.testing.assert_allclose(-np.log(curve.discount_float(t)) / t, 0.5 * (zrs[2] + zrs[3]), rtol=1e-12)


@pytest.mark.parametrize("interp_type", ALL_INTERPS)
def test_zerorate_default_extrapolation_is_flat(interp_type):
    curve = make_curve(interp_var='zerorate', interp_type=interp_type)
    zrs = -np.log(DFS) / TIMES
    t = np.array([35.0, 50.0, 100.0])
    np.testing.assert_allclose(-np.log(curve.discount_float(t)) / t, zrs[-1], rtol=1e-12)


def test_zerorate_linear_extrapolation():
    curve = make_curve(interp_var='zerorate', interp_type='linear-linear')
    zrs = -np.log(DFS) / TIMES
    slope = (zrs[-1] - zrs[-2]) / (TIMES[-1] - TIMES[-2])
    t = TIMES[-1] + 10.0
    np.testing.assert_allclose(-np.log(curve.discount_float(t)) / t, zrs[-1] + 10.0 * slope, rtol=1e-12)


def test_zerorate_no_extrapolation_raises_on_both_ends():
    curve = make_curve(interp_var='zerorate', interp_type='linear-none')
    curve.discount_float(TIMES[3])
    with pytest.raises(ValueError):
        curve.discount_float(0.1)
    with pytest.raises(ValueError):
        curve.discount_float(TIMES[-1] + 1.0)


@pytest.mark.parametrize("interp_var", ['discount', 'logdiscount'])
def test_discount_vars_forbid_long_end_extrapolation_by_default(interp_var):
    curve = make_curve(interp_var=interp_var, interp_type='cubicspline')
    with pytest.raises(ValueError, match="Extrapolation not allowed"):
        curve.discount_float(TIMES[-1] + 1.0)


@pytest.mark.parametrize("interp_var", ['discount', 'logdiscount'])
@pytest.mark.parametrize("extrap", ['linear', 'builtin'])
def test_discount_vars_long_end_extrapolation_allowed(interp_var, extrap):
    curve = make_curve(interp_var=interp_var, interp_type=f'linear-{extrap}')
    df = curve.discount_float(np.array([TIMES[-1] + 1.0, TIMES[-1] + 5.0]))
    assert np.all(np.isfinite(df)) and df[0] < DFS[-1] and df[1] < df[0]


@pytest.mark.parametrize("interp_var", ['discount', 'logdiscount'])
def test_discount_vars_reject_flat_extrapolation(interp_var):
    with pytest.raises(ValueError, match="Flat extrapolations"):
        InterpolatedYieldCurve(valdate=VALDATE, interp_var=interp_var, interp_type='linear-flat')


@pytest.mark.parametrize("interp_var", ['discount', 'logdiscount'])
def test_discount_vars_unsupported_scheme(interp_var):
    with pytest.raises(RuntimeError, match="Unsupported scheme"):
        InterpolatedYieldCurve(valdate=VALDATE, interp_var=interp_var, interp_type='step')


def test_zerorate_cubicspline_bc_type_overrides_clamped():
    # bc_type given with flat extrapolation: the user's end conditions replace the default clamped spline
    natural = make_curve(interp_var='zerorate', interp_type='cubicspline', bc_type='natural')
    clamped = make_curve(interp_var='zerorate', interp_type='cubicspline')
    t = 0.5 * (TIMES[0] + TIMES[1])
    assert not np.isclose(natural.discount_float(t), clamped.discount_float(t), rtol=0, atol=1e-10)
    np.testing.assert_allclose(natural.discount_float(TIMES), DFS, rtol=0, atol=1e-14)


def test_bc_type_list_converted_to_tuple():
    curve = InterpolatedYieldCurve(valdate=VALDATE, interp_var='logdiscount', interp_type='cubicspline-linear',
                                   bc_type=[[1, 0.0], 'natural'])
    assert curve.bc_type == ((1, 0.0), 'natural')


############ Errors ###############################################################################

def test_set_data_without_interpolation_raises():
    curve = InterpolatedYieldCurve(valdate=VALDATE)
    curve.interp = None
    with pytest.raises(RuntimeError, match="Interpolation not set"):
        curve.set_data(DATES, DFS)


def test_set_data_on_valdate_raises():
    curve = InterpolatedYieldCurve(valdate=VALDATE)
    with pytest.raises(RuntimeError, match="dates <= valdate"):
        curve.set_data([VALDATE] + DATES[1:], DFS)


@pytest.mark.xfail(strict=True, reason="Bug #24: set_data checks dates[0] <= valdate before sorting the pillars")
def test_set_data_unsorted_past_date_raises():
    curve = InterpolatedYieldCurve(valdate=VALDATE, interp_type='linear')
    with pytest.raises(RuntimeError, match="dates <= valdate"):
        curve.set_data([DATES[3], VALDATE - dt.timedelta(days=30)], [DFS[3], 1.001])


def test_set_data_length_mismatch_raises():
    curve = InterpolatedYieldCurve(valdate=VALDATE)
    with pytest.raises(ValueError):
        curve.set_data(DATES, DFS[:-1])


def test_discount_float_unknown_variable_raises():
    curve = make_curve()
    curve.interp_var = 'bogus'
    with pytest.raises(RuntimeError, match="Unsupported interpolation variable"):
        curve.discount_float(1.0)


def test_abstract_base_methods():
    class Flat(ycrv.YieldCurve):
        def discount(self, date):
            return super().discount(date)

        def discount_float(self, t):
            return super().discount_float(t)

        def dump_data(self):
            return super().dump_data()

    curve = Flat(valdate=VALDATE)
    assert curve.snapdate == VALDATE and curve.name == ''
    assert curve.discount(VALDATE) is None
    assert curve.discount_float(1.0) is None
    assert curve.dump_data() is None
    with pytest.raises(TypeError):
        ycrv.YieldCurve(valdate=VALDATE)


@pytest.mark.parametrize("interp_type", ['linear', 'cubicspline'])
@pytest.mark.xfail(strict=True, reason="Bug #25: a single-pillar zero-rate curve needs 2 interpolation nodes")
def test_single_pillar_zerorate_curve_is_flat(interp_type):
    curve = InterpolatedYieldCurve(valdate=VALDATE, interp_var='zerorate', interp_type=interp_type)
    curve.set_data(DATES[1:2], DFS[1:2])
    z = -np.log(DFS[1]) / TIMES[1]
    t = np.array([0.25, TIMES[1], 5.0])
    np.testing.assert_allclose(curve.discount_float(t), np.exp(-z * t), rtol=1e-12)


############ Fitter fast path: node_values / set_nodes ############################################

@pytest.mark.parametrize("interp_var", ALL_VARS)
@pytest.mark.parametrize("interp_type", ['linear', 'cubicspline-linear', 'pchip'])
def test_set_nodes_matches_set_data(interp_var, interp_type):
    ref = make_curve(interp_var=interp_var, interp_type=interp_type)
    fast = InterpolatedYieldCurve(valdate=VALDATE, interp_var=interp_var, interp_type=interp_type)
    fast.set_nodes(TIMES, fast.node_values(TIMES, DFS))
    t = np.linspace(0.01, TIMES[-1], 200)
    np.testing.assert_allclose(fast.discount_float(t), ref.discount_float(t), rtol=0, atol=1e-15)


@pytest.mark.parametrize("interp_var, func", [('zerorate', lambda: -np.log(DFS) / TIMES),
                                              ('discount', lambda: DFS),
                                              ('logdiscount', lambda: np.log(DFS))])
def test_node_values(interp_var, func):
    curve = InterpolatedYieldCurve(valdate=VALDATE, interp_var=interp_var)
    values = curve.node_values(TIMES, list(DFS))
    assert isinstance(values, np.ndarray)
    np.testing.assert_allclose(values, func(), rtol=1e-15)


############ Dump / load ##########################################################################

def test_dump_file_content(tmp_path):
    snap = VALDATE + dt.timedelta(hours=17, minutes=30)
    curve = InterpolatedYieldCurve(valdate=VALDATE, snapdate=snap, name='USD.SOFR', interp_var='logdiscount',
                                   interp_type='pchip-linear')
    curve.set_data(DATES, DFS)
    file = tmp_path / 'curve.json'
    curve.dump(str(file))
    with open(file) as f:
        data = json.load(f)
    assert data['name'] == 'USD.SOFR'
    assert data['interp_var'] == 'logdiscount' and data['interp_type'] == 'pchip-linear'
    assert data['valdate'] == VALDATE.strftime(ycrv.dts.DATETIME_FORMAT)
    assert data['snapdate'] == snap.strftime(ycrv.dts.DATETIME_FORMAT)
    assert [p['expiry'] for p in data['pillars']] == [d.strftime(ycrv.dts.DATE_FORMAT) for d in DATES]
    np.testing.assert_allclose([p['df'] for p in data['pillars']], DFS, rtol=0, atol=0)


@pytest.mark.parametrize("interp_var, interp_type", [('zerorate', 'cubicspline'), ('discount', 'linear'),
                                                     ('zerorate', 'akima-linear')])
def test_reload_round_trip(tmp_path, interp_var, interp_type):
    snap = VALDATE + dt.timedelta(hours=9)
    curve = InterpolatedYieldCurve(valdate=VALDATE, snapdate=snap, name='X', interp_var=interp_var,
                                   interp_type=interp_type)
    curve.set_data(DATES[::-1], DFS[::-1])
    file = tmp_path / 'curve.json'
    curve.dump(str(file))
    loaded = ycrv.yieldcurve_from_file(file)
    assert loaded.name == 'X' and loaded.snapdate == snap and loaded.valdate == VALDATE
    assert loaded.interp_var == curve.interp_var and loaded.bc_type is None
    assert loaded.dates == DATES
    t = np.linspace(0.01, TIMES[-1], 100)
    np.testing.assert_allclose(loaded.discount_float(t), curve.discount_float(t), rtol=0, atol=1e-15)
