import numpy as np
import pytest
from sdevpy.maths.rand.pathconstruction import (get_path_builder, brownianbridge, IncrementalPathBuilder,
                                                BrownianBridgePathBuilder)
from sdevpy.maths.rand.rng import get_rng


UNIFORM_GRID = np.linspace(0.0, 2.0, 9)
IRREGULAR_GRID = np.array([0.0, 0.1, 0.25, 0.7, 1.0, 1.9, 3.0])
CORR = np.array([[1.0, 0.6, -0.3], [0.6, 1.0, 0.2], [-0.3, 0.2, 1.0]])


def _paths_from_increments(dw):
    return np.concatenate([np.zeros((dw.shape[0], 1, dw.shape[2])), np.cumsum(dw, axis=1)], axis=1)


############ Factory ##############################################################################

@pytest.mark.parametrize("constr_type, cls", [("incremental", IncrementalPathBuilder),
                                              ("BrownianBridge", BrownianBridgePathBuilder),
                                              ("INCREMENTAL", IncrementalPathBuilder)])
def test_get_path_builder_types(constr_type, cls):
    builder = get_path_builder(UNIFORM_GRID, 2, constr_type=constr_type)
    assert isinstance(builder, cls)
    assert builder.n_factors == 2
    assert builder.rng.dim == (len(UNIFORM_GRID) - 1) * 2
    assert builder.corr_engine is None


def test_get_path_builder_default_is_incremental():
    assert isinstance(get_path_builder(UNIFORM_GRID), IncrementalPathBuilder)


def test_get_path_builder_invalid_type():
    with pytest.raises(TypeError, match="Invalid path construction type"):
        get_path_builder(UNIFORM_GRID, constr_type='antithetic')


def test_get_path_builder_with_correlations():
    builder = get_path_builder(UNIFORM_GRID, 3, corr_matrix=CORR)
    assert builder.corr_engine is not None
    assert np.allclose(builder.corr_engine.L @ builder.corr_engine.L.T, CORR)


############ Shapes and exact construction ########################################################

@pytest.mark.parametrize("constr_type", ["incremental", "brownianbridge"])
@pytest.mark.parametrize("n_factors", [1, 3])
@pytest.mark.parametrize("grid", [UNIFORM_GRID, IRREGULAR_GRID])
def test_increment_shapes(constr_type, n_factors, grid):
    builder = get_path_builder(grid, n_factors, constr_type=constr_type)
    dw = builder.build(16)
    assert dw.shape == (16, len(grid) - 1, n_factors)
    assert np.all(np.isfinite(dw))


def test_incremental_is_scaled_gaussians():
    n_paths, n_factors = 10, 2
    builder = get_path_builder(IRREGULAR_GRID, n_factors, seed=7)
    dw = builder.build_independent(n_paths)
    n_steps = len(IRREGULAR_GRID) - 1
    z = get_rng(dim=n_steps * n_factors, seed=7).normal(n_paths).reshape(n_paths, n_steps, n_factors)
    dt = np.diff(IRREGULAR_GRID)
    assert np.allclose(dw, z * np.sqrt(dt)[None, :, None], rtol=0.0, atol=1e-15)


@pytest.mark.parametrize("grid", [UNIFORM_GRID, IRREGULAR_GRID])
def test_bridge_terminal_value_uses_first_gaussian(grid):
    n_paths, n_factors = 10, 2
    n_steps = len(grid) - 1
    dw = brownianbridge(n_paths, grid, n_factors, get_rng(dim=n_steps * n_factors, seed=3))
    z = get_rng(dim=n_steps * n_factors, seed=3).normal(n_paths).reshape(n_paths, n_steps, n_factors)
    assert np.allclose(dw.sum(axis=1), np.sqrt(grid[-1]) * z[:, 0, :], rtol=0.0, atol=1e-13)


@pytest.mark.parametrize("n_steps", [1, 2, 3, 5, 8])
def test_bridge_fills_every_point(n_steps):
    # Odd step counts exercise the "mid == start" skip; every interior node must still be drawn
    grid = np.linspace(0.0, 1.0, n_steps + 1)
    builder = get_path_builder(grid, 1, constr_type='brownianbridge')
    dw = builder.build(4000)
    assert np.all(np.abs(dw).mean(axis=0) > 0.0)
    assert np.allclose(dw.var(axis=0)[:, 0], np.diff(grid), rtol=0.1)


def test_bridge_single_step_equals_incremental():
    grid = np.array([0.0, 1.5])
    bb = get_path_builder(grid, 2, constr_type='brownianbridge', seed=11).build(20)
    inc = get_path_builder(grid, 2, constr_type='incremental', seed=11).build(20)
    assert np.allclose(bb, inc, rtol=0.0, atol=1e-15)


def test_bridge_same_seed_is_reproducible():
    b1 = get_path_builder(IRREGULAR_GRID, 2, constr_type='brownianbridge', seed=5).build(50)
    b2 = get_path_builder(IRREGULAR_GRID, 2, constr_type='brownianbridge', seed=5).build(50)
    assert np.array_equal(b1, b2)


############ Statistical properties ###############################################################

@pytest.mark.parametrize("constr_type", ["incremental", "brownianbridge"])
def test_brownian_covariance(constr_type):
    # Cov(W(s), W(t)) = min(s, t) on an irregular grid, independently per factor
    n_paths = 200000
    builder = get_path_builder(IRREGULAR_GRID, 2, constr_type=constr_type, seed=42)
    w = _paths_from_increments(builder.build(n_paths))[:, 1:, :]
    t = IRREGULAR_GRID[1:]
    ref = np.minimum.outer(t, t)
    for d in range(2):
        cov = np.cov(w[:, :, d], rowvar=False)
        assert np.allclose(cov, ref, atol=0.03)
    cross = np.mean(w[:, :, 0] * w[:, :, 1], axis=0)
    assert np.allclose(cross, 0.0, atol=0.03)


@pytest.mark.parametrize("constr_type", ["incremental", "brownianbridge"])
def test_increments_are_uncorrelated_in_time(constr_type):
    n_paths = 200000
    builder = get_path_builder(UNIFORM_GRID, 1, constr_type=constr_type, seed=1)
    dw = builder.build(n_paths)[:, :, 0]
    cov = np.cov(dw, rowvar=False)
    dt = np.diff(UNIFORM_GRID)
    assert np.allclose(np.diag(cov), dt, rtol=0.02)
    off_diag = cov - np.diag(np.diag(cov))
    assert np.max(np.abs(off_diag)) < 0.01 * dt[0] * 5


def test_sobol_bridge_moments():
    builder = get_path_builder(UNIFORM_GRID, 2, constr_type='brownianbridge', rng_type='sobol')
    dw = builder.build(2**14)
    assert np.allclose(dw.mean(axis=0), 0.0, atol=5e-3)
    assert np.allclose(dw.var(axis=0), np.diff(UNIFORM_GRID)[:, None], rtol=0.02)


############ Correlations #########################################################################

@pytest.mark.parametrize("constr_type", ["incremental", "brownianbridge"])
def test_build_applies_cholesky(constr_type):
    b1 = get_path_builder(UNIFORM_GRID, 3, constr_type=constr_type, seed=9)
    b2 = get_path_builder(UNIFORM_GRID, 3, constr_type=constr_type, seed=9, corr_matrix=CORR)
    ind = b1.build(100)
    cor = b2.build(100)
    assert np.allclose(cor, ind @ np.linalg.cholesky(CORR).T, rtol=0.0, atol=1e-14)
    # build_independent ignores the correlations
    b3 = get_path_builder(UNIFORM_GRID, 3, constr_type=constr_type, seed=9, corr_matrix=CORR)
    assert np.allclose(b3.build_independent(100), ind, rtol=0.0, atol=1e-15)


@pytest.mark.parametrize("constr_type", ["incremental", "brownianbridge"])
def test_correlated_increments_statistics(constr_type):
    n_paths = 200000
    builder = get_path_builder(IRREGULAR_GRID, 3, constr_type=constr_type, corr_matrix=CORR, seed=4)
    dw = builder.build(n_paths)
    for i, dt in enumerate(np.diff(IRREGULAR_GRID)):
        corr = np.corrcoef(dw[:, i, :], rowvar=False)
        assert np.allclose(corr, CORR, atol=0.01)
        assert np.allclose(dw[:, i, :].var(axis=0), dt, rtol=0.02)


def test_set_correlations_later_and_none():
    builder = get_path_builder(UNIFORM_GRID, 3)
    builder.set_correlations(None)
    assert builder.corr_engine is None
    builder.set_correlations(CORR)
    assert builder.corr_engine is not None


def test_set_correlations_non_positive_definite_raises():
    builder = get_path_builder(UNIFORM_GRID, 2)
    with pytest.raises(np.linalg.LinAlgError):
        builder.set_correlations(np.array([[1.0, 1.5], [1.5, 1.0]]))
