import datetime as dt
import numpy as np
import pytest
from sdevpy.volatility.impliedvol.numerical_impliedvol import NumericalImpliedVol
from sdevpy.volatility.localvol.localvol import ConstantLocalVol
from sdevpy.pde import forwardpde as fpde
from sdevpy.utilities import timegrids


LV = ConstantLocalVol(0.20, valdate=dt.datetime(2025, 12, 15))


def test_numerical_impliedvol_dump_data_structure():
    niv = NumericalImpliedVol(LV)
    data = niv.dump_data()
    assert 'lv' in data


def test_numerical_impliedvol_calculate_prices_returns_array():
    niv = NumericalImpliedVol(LV)
    fwd = 100.0
    strikes = np.array([90.0, 100.0, 110.0])
    prices = niv.calculate_prices(1.0, strikes, 'call', fwd)
    assert len(prices) == 3
    assert np.all(prices >= 0.0)


def test_numerical_impliedvol_calculate_call_put_parity():
    # C - P = F - K for each strike (forward premium, no discounting)
    niv = NumericalImpliedVol(LV)
    fwd, t = 100.0, 5.0
    strikes = np.array([95.0, 100.0, 105.0])
    calls = niv.calculate_prices(t, strikes, 'call', fwd)
    puts = niv.calculate_prices(t, strikes, 'put', fwd)
    for i, k in enumerate(strikes):
        # print(calls[i] - puts[i])
        # print(fwd - k)
        assert np.isclose(calls[i] - puts[i], fwd - k, atol=0.2)


@pytest.mark.parametrize("is_call, option_type", [(True, 'call'), (False, 'put')])
def test_numerical_impliedvol_calculate_matches_calculate_prices(is_call, option_type):
    niv = NumericalImpliedVol(LV)
    strikes = np.array([90.0, 100.0, 110.0])
    np.testing.assert_array_equal(niv.calculate(0.5, strikes, is_call, 100.0),
                                  niv.calculate_prices(0.5, strikes, option_type, 100.0))


def test_numerical_impliedvol_before_start_time_raises():
    niv = NumericalImpliedVol(LV)
    with pytest.raises(ValueError, match="not supported for use before 1D"):
        niv.calculate(0.5 * fpde.FWD_PDE_START_TIME, np.array([100.0]), True, 100.0)


@pytest.mark.parametrize('grid, message', [(np.array([]), "Invalid step grid for PDE"),
                                           (np.array([0.5, 0.9]), "last point not equal to maturity")])
def test_numerical_impliedvol_invalid_step_grid_raises(monkeypatch, grid, message):
    monkeypatch.setattr(timegrids, "build_sparse_timegrid", lambda t: grid)
    with pytest.raises(ValueError, match=message):
        NumericalImpliedVol(LV).calculate_prices(1.0, np.array([100.0]), 'call', 100.0)


def test_numerical_impliedvol_density_at_wrong_time_raises(monkeypatch):
    report = {'end_time': 1.01, 'p_grid': np.ones(3), 'x_grid': np.zeros(3)}
    monkeypatch.setattr(fpde, "calculate_densities", lambda grid, lv, config: [report])
    with pytest.raises(ValueError, match="final density not equal to maturity: 1.01/1.0"):
        NumericalImpliedVol(LV).calculate_prices(1.0, np.array([100.0]), 'call', 100.0)
