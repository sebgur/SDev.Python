import datetime as dt
import numpy as np
from sdevpy.pricingcontext import default_calibration_repository, default_market_repository
from sdevpy.utilities.tools import isequal
from sdevpy.volatility.impliedvol.impliedvol_calib import TsIvCalibrator, TsIvObjectiveBuilder
from sdevpy.volatility.impliedvol.models.tssvi1 import TsSvi1
from sdevpy.volatility.impliedvol.models.tssvi2 import TsSvi2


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
