import numpy as np
import pytest
import scipy.interpolate as spi
from sdevpy.maths import interpolation as itp
from sdevpy.maths import constants


# Interpolation types: step, linear, cubicspline, bspline
# Extrapolation types: none, builtin, flat, linear

X_GRID = [0.0, 1.0, 2.0, 3.0]
Y_GRID = [10.0, 18.0, 25.0, 22.0]
TEST_X = [-0.5, 0.0, 0.2, 1.0, 1.4, 2.0, 2.7, 3.0, 3.5]


def test_linear_interpolation():
    interp = itp.create_interpolation()
    interp.set_data(X_GRID, Y_GRID)
    test = np.asarray(interp.value(TEST_X))
    ref = np.asarray([6, 10, 11.6, 18, 20.8, 25, 22.9, 22, 20.5])
    assert np.allclose(test, ref, rtol=0.0, atol=1e-10)


def test_cubicspline_interpolation():
    type_ = 'cubicspline'
    interp = itp.create_interpolation(interp=type_, l_extrap='builtin', r_extrap='flat')
    interp.set_data(X_GRID, Y_GRID)
    test = interp.value(TEST_X)
    ref = np.asarray([6.15, 10, 11.5232, 18, 21.52, 25, 23.6098, 22, 22])
    assert np.allclose(test, ref, rtol=0.0, atol=1e-10)


def test_step_interpolation():
    type_ = 'step'
    # Left
    interp = itp.create_interpolation(interp=type_, l_extrap='flat', r_extrap='builtin', direction='left')
    interp.set_data(X_GRID, Y_GRID)
    test = interp.value(TEST_X)
    ref = np.asarray([10, 10, 10, 18, 18, 25, 25, 22, 22])
    assert np.allclose(test, ref, rtol=0.0, atol=1e-10)

    # Right
    interp = itp.create_interpolation(interp=type_, l_extrap='flat', r_extrap='builtin', direction='right')
    interp.set_data(X_GRID, Y_GRID)
    test = interp.value(TEST_X)
    ref = np.asarray([10, 10, 18, 18, 25, 25, 22, 22, 22])
    assert np.allclose(test, ref, rtol=0.0, atol=1e-10)


def test_bspline_interpolation():
    type_ = 'bspline'
    interp = itp.create_interpolation(interp=type_, l_extrap='builtin', r_extrap='linear')
    interp.set_data(X_GRID, Y_GRID)
    test = interp.value(TEST_X)
    ref = np.asarray([8.4375, 10, 11.248, 18, 21.424, 25, 24.4855, 22, 20.5])
    assert np.allclose(test, ref, rtol=0.0, atol=1e-10)


_ALL_TYPES = ['linear', 'step', 'cubicspline', 'pchip', 'akima', 'bspline']


def _interp(interp='linear', l_extrap='builtin', r_extrap='builtin', **kwargs):
    return itp.create_interpolation(interp=interp, l_extrap=l_extrap, r_extrap=r_extrap, x_grid=X_GRID,
                                    y_grid=Y_GRID, **kwargs)


# ---------------------------------------------------------------------------------------------------------------
# Factories
# ---------------------------------------------------------------------------------------------------------------
@pytest.mark.parametrize("name, cls", [('linear', itp.LinearInterpolator), ('step', itp.StepInterpolator),
                                       ('cubicspline', itp.CubicSplineInterpolator),
                                       ('pchip', itp.PchipInterpolator), ('akima', itp.AkimaInterpolator),
                                       ('bspline', itp.BSplineInterpolator)])
def test_create_interpolator_registry(name, cls):
    assert isinstance(itp.create_interpolator(name), cls)
    assert isinstance(itp.create_interpolator(name.upper()), cls)  # Case-insensitive


def test_create_interpolator_default_is_linear():
    assert isinstance(itp.create_interpolator(), itp.LinearInterpolator)


def test_create_interpolator_unknown():
    with pytest.raises(ValueError, match="Unknown interpolator type 'quintic'. Available: .*'linear'"):
        itp.create_interpolator('quintic')


def test_register_interpolator_adds_to_registry():
    @itp.register_interpolator("_test_const")
    class _Const(itp.Interpolator):
        def initialize(self):
            pass

        def value(self, x):
            return np.full(np.shape(x), 7.0)

    try:
        assert isinstance(itp.create_interpolator('_test_const'), _Const)
        interp = itp.create_interpolation(interp='_test_const', x_grid=X_GRID, y_grid=Y_GRID)
        np.testing.assert_array_equal(interp.value([0.5, 2.5]), [7.0, 7.0])
    finally:
        itp._INTERPOLATOR_REGISTRY.pop('_test_const')


def test_create_extrapolator_types():
    base = itp.LinearInterpolator()
    assert itp.create_extrapolator(base, 'builtin') is base
    assert itp.create_extrapolator(base) is base  # Default builtin
    assert isinstance(itp.create_extrapolator(base, 'None'), itp.NoneExtrapolator)
    assert isinstance(itp.create_extrapolator(base, 'FLAT'), itp.FlatExtrapolator)
    linear = itp.create_extrapolator(base, 'linear')
    assert isinstance(linear, itp.LinearInterpolator) and linear is not base


def test_create_extrapolator_unknown():
    with pytest.raises(TypeError, match="Unknown extrapolator type: cubic"):
        itp.create_extrapolator(itp.LinearInterpolator(), 'cubic')


@pytest.mark.parametrize("kwargs", [{'x_grid': X_GRID}, {'y_grid': Y_GRID}])
def test_interpolator_ambiguous_data(kwargs):
    with pytest.raises(ValueError, match="Ambiguous data"):
        itp.LinearInterpolator(**kwargs)


@pytest.mark.parametrize("kwargs", [{'x_grid': X_GRID}, {'y_grid': Y_GRID}])
def test_interpolation_ambiguous_data(kwargs):
    with pytest.raises(ValueError, match="Ambiguous data"):
        itp.Interpolation(itp.LinearInterpolator(), itp.FlatExtrapolator(), itp.FlatExtrapolator(), **kwargs)


def test_interpolation_without_data_then_set_data():
    interp = itp.create_interpolation(interp='pchip', l_extrap='flat', r_extrap='linear')
    assert not hasattr(interp, 'x_grid')
    interp.set_data(X_GRID, Y_GRID)
    assert interp.x_grid == X_GRID and interp.y_grid == Y_GRID
    assert interp.l_extrap.yl == Y_GRID[0] and interp.r_extrap.yr == Y_GRID[-1]


def test_set_data_replaces_data():
    interp = _interp('cubicspline')
    interp.set_data(X_GRID, [2.0 * y for y in Y_GRID])
    np.testing.assert_allclose(interp.value(X_GRID), 2.0 * np.asarray(Y_GRID), rtol=1e-14)


# ---------------------------------------------------------------------------------------------------------------
# Common properties of all interpolators
# ---------------------------------------------------------------------------------------------------------------
@pytest.mark.parametrize("name", _ALL_TYPES)
def test_nodes_are_reproduced(name):
    np.testing.assert_allclose(_interp(name).value(X_GRID), Y_GRID, rtol=1e-14)


@pytest.mark.parametrize("name", _ALL_TYPES)
def test_scalar_input_gives_scalar_output(name):
    v = _interp(name, 'flat', 'flat').value(1.5)
    assert np.shape(v) == ()
    assert float(v) == pytest.approx(float(_interp(name, 'flat', 'flat').value([1.5])[0]))


@pytest.mark.parametrize("name", ['linear', 'cubicspline', 'pchip', 'akima', 'bspline'])
def test_2d_input_keeps_shape(name):
    x = np.array([[-0.5, 0.5], [2.5, 3.5]])
    interp = _interp(name, 'flat', 'flat')
    v = interp.value(x)
    assert v.shape == (2, 2)
    np.testing.assert_allclose(v.reshape(-1), interp.value(x.reshape(-1)), rtol=1e-14)


@pytest.mark.parametrize("name", _ALL_TYPES)
def test_flat_extrapolation_both_sides(name):
    v = _interp(name, 'flat', 'flat').value([-10.0, -0.5, 3.5, 10.0])
    np.testing.assert_allclose(v, [Y_GRID[0], Y_GRID[0], Y_GRID[-1], Y_GRID[-1]], rtol=1e-14)


@pytest.mark.parametrize("name", _ALL_TYPES)
def test_linear_extrapolation_follows_end_slopes(name):
    v = _interp(name, 'linear', 'linear').value([-2.0, 5.0])
    left_slope = (Y_GRID[1] - Y_GRID[0]) / (X_GRID[1] - X_GRID[0])
    right_slope = (Y_GRID[-1] - Y_GRID[-2]) / (X_GRID[-1] - X_GRID[-2])
    np.testing.assert_allclose(v, [Y_GRID[0] - 2.0 * left_slope, Y_GRID[-1] + 2.0 * right_slope], rtol=1e-14)


@pytest.mark.parametrize("name", _ALL_TYPES)
def test_none_extrapolation_raises_outside(name):
    interp = _interp(name, 'none', 'none')
    np.testing.assert_allclose(interp.value([0.0, 1.5, 3.0]), interp.interp.value(np.array([0.0, 1.5, 3.0])))
    with pytest.raises(ValueError, match="Extrapolation not allowed below 0.0: requested -0.5"):
        interp.value([-0.5, 1.0])
    with pytest.raises(ValueError, match="Extrapolation not allowed above 3.0: requested 3.5"):
        interp.value([1.0, 3.5])


def test_none_extrapolation_tolerates_eps():
    interp = _interp('linear', 'none', 'none')
    v = interp.value([X_GRID[0] - 0.5 * constants.EPS, X_GRID[-1] + 0.5 * constants.EPS])
    np.testing.assert_allclose(v, [Y_GRID[0], Y_GRID[-1]], rtol=0.0, atol=1e-9)  # No error, end-slope continuation


def test_mixed_extrapolations():
    interp = _interp('cubicspline', 'linear', 'flat')
    left_slope = (Y_GRID[1] - Y_GRID[0]) / (X_GRID[1] - X_GRID[0])
    np.testing.assert_allclose(interp.value([-1.0, 4.0]), [Y_GRID[0] - left_slope, Y_GRID[-1]], rtol=1e-14)


def test_extrapolation_does_not_touch_the_interior():
    x = np.linspace(0.0, 3.0, 31)
    ref = _interp('pchip').value(x)
    for l_extrap, r_extrap in [('flat', 'flat'), ('linear', 'linear'), ('none', 'none'), ('flat', 'none')]:
        np.testing.assert_allclose(_interp('pchip', l_extrap, r_extrap).value(x), ref, rtol=1e-14)


# ---------------------------------------------------------------------------------------------------------------
# Specific interpolators
# ---------------------------------------------------------------------------------------------------------------
def test_linear_between_nodes():
    x = np.array([0.25, 1.5, 2.75])
    np.testing.assert_allclose(_interp('linear').value(x), np.interp(x, X_GRID, Y_GRID), rtol=1e-14)


def test_linear_duplicate_nodes_raise():
    with pytest.raises(ValueError, match="duplicate"):
        itp.LinearInterpolator(x_grid=[0.0, 1.0, 1.0, 2.0], y_grid=[1.0, 2.0, 3.0, 4.0])


@pytest.mark.xfail(strict=True, reason="LinearInterpolator only rejects duplicate x values: an unsorted x_grid "
                   "goes to np.interp, which silently returns wrong values")
def test_linear_unsorted_nodes_raise():
    with pytest.raises(ValueError, match="x_grid"):
        itp.LinearInterpolator(x_grid=[0.0, 2.0, 1.0], y_grid=[0.0, 1.0, 2.0])


def test_cubicspline_matches_scipy_and_bc():
    x = np.linspace(-0.5, 3.5, 17)
    natural = _interp('cubicspline')
    np.testing.assert_allclose(natural.value(x), spi.CubicSpline(X_GRID, Y_GRID, bc_type='natural')(x), rtol=1e-14)
    assert natural.interp.interp(X_GRID[0], 2) == pytest.approx(0.0, abs=1e-12)  # Natural: zero curvature
    clamped = _interp('cubicspline', bc_type='clamped')
    assert clamped.interp.interp(X_GRID[-1], 1) == pytest.approx(0.0, abs=1e-12)  # Clamped: zero slope


def test_cubicspline_via_interpolation_with_data():
    interp = itp.create_interpolation(interp='cubicspline', x_grid=X_GRID, y_grid=Y_GRID)
    np.testing.assert_allclose(interp.value(X_GRID), Y_GRID, rtol=1e-14)


@pytest.mark.xfail(strict=True, raises=TypeError, reason="CubicSplineInterpolator.__init__ sets self.interp = None "
                   "after super().__init__, which already built the spline when x_grid/y_grid are given")
def test_cubicspline_constructed_with_data():
    interp = itp.create_interpolator('cubicspline', x_grid=X_GRID, y_grid=Y_GRID)
    np.testing.assert_allclose(interp.value(X_GRID), Y_GRID, rtol=1e-14)


def test_pchip_is_shape_preserving():
    x = np.linspace(0.0, 3.0, 301)
    v = _interp('pchip').value(x)
    assert v.max() == pytest.approx(max(Y_GRID), abs=1e-12)  # No overshoot above the max node
    assert np.all(np.diff(v[x <= 2.0]) >= -1e-12) and np.all(np.diff(v[x >= 2.0]) <= 1e-12)
    np.testing.assert_allclose(v, spi.PchipInterpolator(X_GRID, Y_GRID)(x), rtol=1e-14)


def test_cubicspline_overshoots_where_pchip_does_not():
    x = np.linspace(0.0, 3.0, 301)
    assert _interp('cubicspline').value(x).max() > max(Y_GRID) + 1e-3


@pytest.mark.parametrize("method", ['makima', 'akima'])
def test_akima_methods(method):
    x = np.linspace(0.0, 3.0, 13)
    interp = _interp('akima', akima_method=method)
    assert interp.interp.method == method
    np.testing.assert_allclose(interp.value(x), spi.Akima1DInterpolator(X_GRID, Y_GRID, method=method)(x),
                               rtol=1e-14)


def test_akima_default_is_makima():
    assert _interp('akima').interp.method == 'makima'


def test_bspline_degree_one_is_linear():
    x = np.linspace(-0.5, 3.5, 17)
    np.testing.assert_allclose(_interp('bspline', degree=1).value(x), _interp('linear').value(x), rtol=1e-12)


def test_bspline_matches_scipy():
    x = np.linspace(0.0, 3.0, 13)
    interp = _interp('bspline', degree=2, bc_type=None)
    np.testing.assert_allclose(interp.value(x), spi.make_interp_spline(X_GRID, Y_GRID, k=2)(x), rtol=1e-14)


@pytest.mark.parametrize("direction, expected", [('L', [10.0, 18.0, 25.0, 22.0]), ('r', [18.0, 25.0, 22.0, 22.0])])
def test_step_short_direction_names(direction, expected):
    interp = _interp('step', direction=direction)
    assert interp.interp.direction == ('left' if direction == 'L' else 'right')
    np.testing.assert_allclose(interp.value([0.5, 1.5, 2.5, 3.5]), expected)


@pytest.mark.parametrize("direction, expected", [('left', 18.0), ('right', 25.0)])
def test_step_scalar(direction, expected):
    assert _interp('step', direction=direction).value(1.5) == expected


def test_step_unknown_direction():
    with pytest.raises(RuntimeError, match="Unknown step interpolation direction: up"):
        itp.StepInterpolator(direction='up')


def test_step_direction_changed_after_construction():
    interp = itp.StepInterpolator(x_grid=X_GRID, y_grid=Y_GRID)
    interp.direction = 'up'
    with pytest.raises(RuntimeError, match="direction\\(2\\)"):
        interp.value(1.5)


@pytest.mark.xfail(strict=True, raises=TypeError, reason="StepInterpolator.value loops over the index array "
                   "(`for i in indices`), so a 2-D input indexes y_grid with rows and fails")
def test_step_2d_input():
    v = _interp('step', 'flat', 'flat').value(np.array([[0.5, 1.5], [2.5, 3.5]]))
    np.testing.assert_allclose(v, [[10.0, 18.0], [25.0, 22.0]])


# ---------------------------------------------------------------------------------------------------------------
# Extrapolators and helpers
# ---------------------------------------------------------------------------------------------------------------
def test_none_extrapolator_returns_nan():
    ext = itp.NoneExtrapolator(x_grid=X_GRID, y_grid=Y_GRID)
    assert np.isnan(ext.value(5.0))
    v = ext.value(np.zeros((2, 3)))
    assert v.shape == (2, 3) and np.all(np.isnan(v))


def test_flat_extrapolator_nan_inside():
    ext = itp.FlatExtrapolator(x_grid=X_GRID, y_grid=Y_GRID)
    v = ext.value(np.array([-1.0, 1.5, 4.0]))
    assert v[0] == Y_GRID[0] and np.isnan(v[1]) and v[2] == Y_GRID[-1]


def test_custom_eps():
    interp = itp.create_interpolation(interp='linear', l_extrap='none', r_extrap='none', x_grid=X_GRID,
                                      y_grid=Y_GRID, eps=0.1)
    assert interp.eps == 0.1 and interp.interp.eps == 0.1
    assert interp.value(-0.05) == pytest.approx(Y_GRID[0] - 0.05 * 8.0)  # Within eps: no error
    with pytest.raises(ValueError, match="not allowed below"):
        interp.value(-0.2)


@pytest.mark.parametrize("x, n", [([1, 2, 3], 3), (np.zeros(4), 4), ((), 0), (5.0, 0), (np.float64(1.0), 0),
                                  (np.int64(2), 0)])
def test_safe_len(x, n):
    assert itp.safe_len(x) == n


def _eval_pieces(p, t):
    """ Evaluate a PiecewisePoly as CurveStack does: right-closed interval search, then the extrapolation lines """
    idx = np.clip(np.searchsorted(p.x, t, side='right') - 1, 0, p.c.shape[1] - 1)
    y = sum(p.c[k, idx] * (t - p.x[idx]) ** (p.c.shape[0] - 1 - k) for k in range(p.c.shape[0]))
    y = np.where(t < p.x_left - p.eps, p.left[0] + p.left[1] * (t - p.x_left), y)
    return np.where(t > p.x_right + p.eps, p.right[0] + p.right[1] * (t - p.x_right), y)


@pytest.mark.parametrize("l_extrap, r_extrap", [('builtin', 'builtin'), ('flat', 'linear')])
def test_step_pieces_match_value(l_extrap, r_extrap):
    x, y = np.array([1.0, 2.0, 4.0]), np.array([0.01, 0.02, 0.03])
    interp = itp.create_interpolation(interp='step', l_extrap=l_extrap, r_extrap=r_extrap, x_grid=x, y_grid=y)
    t = np.array([0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 5.0])  # nodes included
    np.testing.assert_allclose(_eval_pieces(interp.pieces(), t), interp.value(t), rtol=0, atol=1e-15)


def test_step_right_pieces_not_supported():
    interp = itp.create_interpolation(interp='step', direction='right', x_grid=[1.0, 2.0], y_grid=[0.1, 0.2])
    with pytest.raises(NotImplementedError):
        interp.pieces()


def test_extrapolator_has_no_pieces():
    with pytest.raises(NotImplementedError):
        itp.FlatExtrapolator(x_grid=[1.0, 2.0], y_grid=[0.1, 0.2]).pieces()
