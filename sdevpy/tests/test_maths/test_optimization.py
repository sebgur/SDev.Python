import numpy as np
import pytest
import logging
from sdevpy.maths.optimization import (
    create_optimizer, create_bounds, SciPyOptimizer, MultiOptimizer, record_history
)


def quadratic(x):
    return (x[0] - 2.0) ** 2 + (x[1] - 3.0) ** 2


def test_optimizer_create():
    opt = create_optimizer('SLSQP')
    assert isinstance(opt, SciPyOptimizer)
    with pytest.raises(ValueError):
        create_optimizer('QuantumAnnealer')


def test_optimizer_create_bounds():
    b = create_bounds([0.0, 0.0], [5.0, 5.0])
    assert b is not None


def test_optimizer_nelder_mead_minimize():
    opt = create_optimizer('Nelder-Mead')
    result = opt.minimize(quadratic, x0=[0.0, 0.0])
    assert result.fun < 1e-6


def test_optimizer_de_minimize():
    opt = create_optimizer('DE')
    bounds = create_bounds([0.0, 0.0], [5.0, 5.0])
    result = opt.minimize(quadratic, bounds=bounds)
    assert result.fun < 1e-4


def test_optimizer_with_ftol():
    opt = create_optimizer('COBYLA', ftol=1e-8)
    result = opt.minimize(quadratic, x0=[0.0, 0.0])
    assert result.fun < 1e-8


def test_optimizer_multi_optimizer_minimize():
    opt = MultiOptimizer(methods=['L-BFGS-B', 'DE'], mtol=1e-4)
    bounds = create_bounds([0.0, 0.0], [5.0, 5.0])
    result = opt.minimize(quadratic, x0=[0.0, 0.0], bounds=bounds)
    assert result.fun < 1e-4


def test_optimizer_record_history_counts_evals():
    @record_history(enabled=True)
    def f(x):
        return x[0] ** 2

    opt = create_optimizer('Powell')
    opt.minimize(f, x0=[1.0])
    assert len(f.history) > 0


def test_optimizer_record_history_stores_x_and_f():
    @record_history(enabled=True)
    def f(x):
        return x[0] ** 2

    f(np.array([3.0]))
    assert f.history[0]['x'][0] == 3.0
    assert f.history[0]['f'] == 9.0


def test_optimizer_eps_option():
    opt = create_optimizer('L-BFGS-B', eps=1e-7)
    assert opt.options['eps'] == 1e-7
    assert opt.minimize(quadratic, x0=[0.0, 0.0]).fun < 1e-8


def test_optimizer_unrecognized_method_at_minimize():
    opt = create_optimizer('Powell')
    opt.method_ = 'Simplex'
    with pytest.raises(ValueError, match="Method Simplex not recognized"):
        opt.minimize(quadratic, x0=[0.0, 0.0])


def test_multi_optimizer_continues_then_stops(caplog):
    # mtol never reached: every method runs and the last result is returned
    opt = MultiOptimizer(methods=['Nelder-Mead', 'Powell'], mtol=-1.0)
    with caplog.at_level(logging.INFO, logger='sdevpy.maths.optimization'):
        result = opt.minimize(quadratic, x0=[0.0, 0.0])
    assert "Continuing" in caplog.text and "Stopping" in caplog.text
    assert result.fun < 1e-6
    assert opt.total_nfev > result.nfev


def test_record_history_disabled_and_verbose(caplog):
    @record_history(enabled=False)
    def f(x):
        return x[0] ** 2

    assert f(np.array([2.0])) == 4.0 and f.history == []
    f.recorder['enabled'] = True
    f(np.array([3.0]))
    assert len(f.history) == 1

    @record_history(verbose=True)
    def g(x):
        return x[0] ** 2

    with caplog.at_level(logging.INFO):
        g(np.array([3.0]))
    assert "Eval 1" in caplog.text


def test_scipy_optimizer_unknown_method_raises():
    with pytest.raises(ValueError, match="Method Simplex not found in SciPy"):
        SciPyOptimizer('Simplex')
