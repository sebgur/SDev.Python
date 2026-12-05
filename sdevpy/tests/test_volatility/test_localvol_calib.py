import pytest
import logging
from unittest.mock import MagicMock
import numpy as np
import datetime as dt
from sdevpy.volatility.localvol.dupire_calib import dupire_formula, calib_lv_dupire
from sdevpy.volatility.localvol.black_calib import calib_lv_black
from sdevpy.volatility.impliedvol.models.tssvi1 import TsSvi1
from sdevpy.tests.test_volatility.test_localvol import (make_tssvi1, make_tssvi2, make_logmix2)
from sdevpy.tests.test_volatility.test_localvol import (make_flat_surface, FLAT_VOL)
from sdevpy.volatility.localvol.localvol import InterpolatedParamLocalVol, MatrixLocalVol
from sdevpy.volatility.localvol.lvsection_calib import calibrate_lv_bysections
from sdevpy.maths import metrics, constants
from sdevpy.utilities import timegrids
from sdevpy.utilities.tools import isequal
from sdevpy.pricingcontext import default_market_repository, default_calibration_repository
from sdevpy.volatility.localvol.lvsection_calib import LvObjectiveBuilder, PenaltyType
from sdevpy.volatility.impliedvol.impliedvol import LvMethod
from sdevpy.analytics import black
from sdevpy.volatility.localvol import lvsection_calib
from sdevpy.pde import forwardpde as fpde
from sdevpy.volatility.localvol.black_calib import calib_black_from_vols
from sdevpy.volatility.localvol.localvol import ConstantLocalVol


CALIB_VALDATE = dt.datetime(2025, 12, 15)
CALIB_NAME = "ABC"
CALIB_CONFIG = {'model_name': 'BiExp', 'optimizer': 'SLSQP',
                'pde_timesteps': 10, 'pde_spotsteps': 30, 'sol_as_init': False}


##################### Other paths ##############################################################
##################### Test helpers for new tests ##################################################

def _mock_ivsurf(lv_method, black_vol=0.20, dvar_dt=0.04, dvol_dx=0.0, d2vol_dx2=0.0, density=None):
    m = MagicMock()
    m.lv_method = lv_method
    m.black_volatility.return_value = black_vol
    m.dvariance_dt.return_value = dvar_dt
    m.dvolatility_dx.return_value = dvol_dx
    m.d2volatility_dx2.return_value = d2vol_dx2
    if density is not None:
        m.density.return_value = density
    return m


def _make_builder(lv_t_grid=None, expiry_grid=None, option_type='straddle',
                  penalty_type=PenaltyType.INFINITY):
    """Create an LvObjectiveBuilder backed by a minimal mock LV that passes all validation."""
    if expiry_grid is None:
        expiry_grid = [1.0, 2.0]
    if lv_t_grid is None:
        lv_t_grid = [0.0, expiry_grid[0]]
    mock_lv = MagicMock()
    mock_lv.t_grid = lv_t_grid
    n = len(expiry_grid)
    cf_prices = [np.array([0.005, 0.004])] * n
    return LvObjectiveBuilder(mock_lv, expiry_grid, [0.04] * n, [[0.03, 0.04]] * n, cf_prices,
                              MagicMock(), option_type=option_type, penalty_type=penalty_type)


##################### dupire_formula: additional uncovered paths ##################################

class TestDupireFormulaAdditional:
    def test_analytical_method_delegates_to_local_vol_step(self):
        """LvMethod.Analytical: delegates immediately to ivsurf.local_vol_step"""
        surf = MagicMock()
        surf.lv_method = LvMethod.Analytical
        surf.local_vol_step.return_value = np.array([0.25, 0.22])
        x = np.array([0.9, 1.1])
        result = dupire_formula(surf, ts=0.5, te=1.0, x=x)
        surf.local_vol_step.assert_called_once()  # called exactly once before returning
        np.testing.assert_array_equal(result, np.array([0.25, 0.22]))

    def test_invalid_method_raises(self):
        """Unknown lv_method must raise ValueError after dvariance_dt is computed"""
        surf = MagicMock()
        surf.lv_method = "bad_method"
        surf.dvariance_dt.return_value = np.array([0.04])
        with pytest.raises(ValueError, match="Invalid Dupire"):
            dupire_formula(surf, ts=0.5, te=1.0, x=np.array([1.0]))

    def test_near_zero_moneyness_overrides_sigma2_with_dvar_dt(self):
        """x[0] << x_threshold: sigma2 overridden with dvar_dt → result = sqrt(dvar_dt)"""
        surf = MagicMock()
        surf.lv_method = LvMethod.ImpliedVol
        surf.dvariance_dt.return_value = np.array([0.04, 0.04])
        surf.taylor_dx.return_value = (np.array([0.20, 0.20]),
                                       np.array([0.0, 0.0]),
                                       np.array([0.0, 0.0]))
        x = np.array([1e-7, 1.0])
        result = dupire_formula(surf, ts=0.5, te=1.0, x=x)
        assert result[0] == pytest.approx(np.sqrt(0.04))


##################### calib_lv_dupire: additional uncovered paths ################################

class TestCalibLvDupireAdditional:
    def test_returns_matrix_local_vol(self):
        result = calib_lv_dupire(make_tssvi1(), points_per_year=2, n_strikes=3)
        assert isinstance(result['lv'], MatrixLocalVol)

    def test_last_slice_copies_second_to_last(self):
        """moneynesses[-1] and lv[-1] must be identical objects to [-2] (line 182)"""
        result = calib_lv_dupire(make_tssvi1(), points_per_year=2, n_strikes=3)
        assert result['lv_matrix'][-1] is result['lv_matrix'][-2]
        assert result['moneyness'][-1] is result['moneyness'][-2]

    def test_explicit_t_grid_is_used_verbatim(self):
        """When t_grid is passed explicitly the grid builder is skipped"""
        t_grid = np.array([0.0, 0.5, 1.0])
        result = calib_lv_dupire(make_tssvi1(), t_grid=t_grid, n_strikes=3)
        np.testing.assert_array_equal(result['t_grid'], t_grid)

    def test_grid_in_percents_produces_different_moneyness(self):
        """grid_in_percents=True spaces strikes in quantile space, not linearly"""
        result_std = calib_lv_dupire(make_tssvi1(), points_per_year=2, n_strikes=5, grid_in_percents=False)
        result_pct = calib_lv_dupire(make_tssvi1(), points_per_year=2, n_strikes=5, grid_in_percents=True)
        assert len(result_pct['moneyness'][0]) == 5
        assert not np.allclose(result_pct['moneyness'][0], result_std['moneyness'][0], rtol=0, atol=1e-6)


##################### LvObjectiveBuilder.__init__: validation errors ##############################

class TestLvObjectiveBuilderInitValidation:
    def _mock_lv(self, t_grid):
        m = MagicMock()
        m.t_grid = t_grid
        return m

    def test_raises_when_t_grid_has_single_point(self):
        mock_lv = self._mock_lv([0.0])
        with pytest.raises(ValueError, match="only has 1 point"):
            LvObjectiveBuilder(mock_lv, [1.0], [0.04], [[0.04]], [np.array([0.005])], MagicMock())

    def test_raises_on_size_mismatch(self):
        mock_lv = self._mock_lv([0.0, 1.0, 2.0])   # len=3, expiry_grid len=2
        with pytest.raises(ValueError, match="Inconsistent sizes"):
            LvObjectiveBuilder(mock_lv, [1.0, 2.0], [0.04]*2, [[0.04]]*2,
                               [np.array([0.005])]*2, MagicMock())

    def test_raises_when_t_grid_does_not_start_at_zero(self):
        mock_lv = self._mock_lv([0.1, 1.0])         # starts at 0.1, not 0.0
        with pytest.raises(ValueError, match="does not start at 0"):
            LvObjectiveBuilder(mock_lv, [1.0, 2.0], [0.04]*2, [[0.04]]*2,
                               [np.array([0.005])]*2, MagicMock())

    def test_raises_on_inconsistent_time_values(self):
        mock_lv = self._mock_lv([0.0, 0.5])         # lv.t_grid[1]=0.5 != expiry_grid[0]=1.0
        with pytest.raises(ValueError, match="Inconsistent time values"):
            LvObjectiveBuilder(mock_lv, [1.0, 2.0], [0.04]*2, [[0.04]]*2,
                               [np.array([0.005])]*2, MagicMock())


##################### LvObjectiveBuilder.objective: penalty paths ################################

class TestLvObjectiveBuilderPenalties:
    def _make_rejected_builder(self, penalty_type):
        builder = _make_builder(penalty_type=penalty_type)
        builder.exp_idx = 0
        builder.cf_prices = np.array([0.005, 0.004])
        builder.lv.check_params.return_value = (False, 0.5)   # mock: params rejected, model penalty=0.5
        return builder

    def test_model_penalty_returns_model_value(self):
        builder = self._make_rejected_builder(PenaltyType.MODEL)
        assert builder.objective(np.array([0.1, 0.2])) == pytest.approx(0.5)

    def test_prices_penalty_returns_cf_price_sum(self):
        builder = self._make_rejected_builder(PenaltyType.PRICES)
        assert builder.objective(np.array([0.1, 0.2])) == pytest.approx(0.009)

    def test_infinity_penalty_returns_float_infty(self):
        builder = self._make_rejected_builder(PenaltyType.INFINITY)
        assert builder.objective(np.array([0.1, 0.2])) == constants.FLOAT_INFTY


##################### LvObjectiveBuilder.residuals: rejected path ################################

def test_lv_objective_builder_residuals_rejected():
    """When params are rejected, residuals() returns a constant vector of sqrt(sum(cf_prices))"""
    builder = _make_builder()
    cf_prices = np.array([0.005, 0.004])
    builder.exp_idx = 0
    builder.cf_prices = cf_prices
    builder.lv.check_params.return_value = (False, 0.0)
    result = builder.residuals(np.array([0.1, 0.2]))
    expected = np.full(len(cf_prices), np.sqrt(cf_prices.sum()))
    np.testing.assert_array_almost_equal(result, expected)


##################### LvObjectiveBuilder.calculate_vols: CALL, PUT, invalid ######################

class TestLvObjectiveBuilderCalculateVols:
    _T, _K, _F, _VOL = 1.0, 0.04, 0.04, 0.20

    def _make_vol_builder(self, option_type):
        builder = _make_builder(option_type=option_type)
        builder.exp_idx = 0
        builder.expiry_grid = [self._T, 2.0]
        builder.fwd = self._F
        builder.strikes = [self._K]
        return builder

    def test_call_option_type_round_trips_call_price(self):
        builder = self._make_vol_builder('call')
        call_price = float(np.asarray(black.price(self._T, self._K, True, self._F, self._VOL)).flat[0])
        builder.pde_prices = [call_price]
        vols = builder.calculate_vols()
        assert vols[0] == pytest.approx(self._VOL, rel=1e-4)

    def test_put_option_type_round_trips_put_price(self):
        builder = self._make_vol_builder('put')
        put_price = float(np.asarray(black.price(self._T, self._K, False, self._F, self._VOL)).flat[0])
        builder.pde_prices = [put_price]
        vols = builder.calculate_vols()
        assert vols[0] == pytest.approx(self._VOL, rel=1e-4)

    def test_unknown_option_type_raises(self):
        builder = self._make_vol_builder('straddle')
        builder.option_type = "bad"    # bypass string_to_optiontype; no OptionType enum member matches
        builder.pde_prices = [0.005]
        with pytest.raises(ValueError, match="Unknown option type"):
            builder.calculate_vols()


##################### calibrate_lv_bysections: penalty_type guard ################################

def test_calibrate_lv_bysections_unknown_penalty_type_raises():
    """'bogus' penalty_type must raise before any calibration loop starts"""
    config = {'model_name': 'BiExp', 'pde_timesteps': 10, 'pde_spotsteps': 30,
              'force_restart': True, 'penalty_type': 'bogus'}
    with pytest.raises(ValueError, match="Unsupported penalty type"):
        calibrate_lv_bysections(CALIB_NAME, config, default_market_repository()[CALIB_VALDATE],
                                default_calibration_repository()[CALIB_VALDATE])


##################### End Other paths ##############################################################

##################### Dupire formula ##############################################################
def test_calib_dupire():
    """ Calibrate LV with Dupire """
    # Set IV surface model
    surface = TsSvi1()
    surface.update_params(surface.initial_point())

    # Calibrate
    result = calib_lv_dupire(surface, points_per_year=4, n_strikes=3)
    lv = result['lv_matrix']
    m = result['moneyness']
    t = result['t_grid']
    assert (np.abs(t[1] - 0.2857142857142857) < 1e-10)
    m_test = np.asarray(m[0])
    # print(m_test)
    m_ref = np.asarray([0.79519045, 1.020546, 1.24590155])
    assert np.allclose(m_test, m_ref, rtol=0.0, atol=1e-8)
    lv_test = np.asarray(lv[0])
    # print(lv_test)
    lv_ref = np.asarray([0.3291237, 0.16782647, 0.16614304])
    assert np.allclose(lv_test, lv_ref, rtol=0.0, atol=1e-8)


def test_dupire_impliedvol():
    """ Check Dupire formula by implied vol method """
    x = np.asarray([0.9, 1.0, 1.1])
    test = dupire_formula(make_tssvi1(), ts=0.25, te=1.0, x=x)
    # print(test)
    ref = np.asarray([0.37100141, 0.24239379, 0.20644008])
    assert np.allclose(test, ref, rtol=0.0, atol=1e-8)


def test_dupire_pdf():
    """ Check Dupire formula by PDF method """
    x = np.asarray([0.9, 1.0, 1.1])
    test = dupire_formula(make_logmix2(), ts=0.25, te=1.0, x=x)
    ref = np.asarray([0.20, 0.20, 0.20])
    assert np.allclose(test, ref, rtol=0.0, atol=1e-8)


def test_dupire_output_shape():
    """ Output array shape must match input x shape """
    x = np.asarray([0.8, 0.9, 1.0, 1.1, 1.2])
    lv = dupire_formula(make_tssvi2(), ts=0.25, te=1.0, x=x)
    assert lv.shape == x.shape


def test_dupire_scalar_input():
    """ Scalar x must return a scalar (0-d array) """
    lv = dupire_formula(make_tssvi2(), ts=0.25, te=1.0, x=1.0)
    assert np.ndim(lv) == 0


def test_dupire_ts_near_zero_returns_spot_vol():
    """ When ts < t_threshold the formula falls back to black_volatility(te, x) """
    surface = make_tssvi2()
    x = np.asarray([0.9, 1.0, 1.1])
    lv = dupire_formula(surface, ts=0.0, te=1.0, x=x)
    expected = surface.black_volatility(t=1.0, k=x, f=1.0)
    assert np.allclose(lv, expected, rtol=0.0, atol=1e-8)


def test_dupire_flat_surface_recovers_constant_vol():
    """ On a flat vol surface (no skew, flat term structure) Dupire LV = IV """
    x = np.asarray([0.8, 0.9, 1.0, 1.1, 1.2])
    lv = dupire_formula(make_flat_surface(), ts=0.5, te=1.0, x=x)
    assert np.allclose(lv, FLAT_VOL, rtol=0.0, atol=1e-8)


##################### LV calib (Black case) #######################################################
def test_lv_calib_black():
    # Pick ivol
    iv_surface = make_tssvi1()
    valdate = dt.datetime(2025, 12, 15)
    iv_surface.base_date = valdate

    # Calibrate Black LV through main function
    dates = np.asarray([dt.datetime(2026, 3, 15), dt.datetime(2026, 9, 15), dt.datetime(2027, 12, 15)])
    fwds = np.full(len(dates), 1.0) # Only caring about ATM
    strikes = fwds # Only caring about ATM
    lv_result = calib_lv_black(iv_surface, valdate, dates, strikes, fwds)
    lv = lv_result['lv']

    # Calibrate by hand
    times = timegrids.model_time(valdate, dates)
    calib_times, calib_lvols = [], []
    for i in range(len(dates)):
        te = times[i]
        ke = strikes[i]
        fe = fwds[i]
        ivole = iv_surface.black_volatility(te, ke, fe)
        if i == 0:
            ts, ivols = 0.0, 0.0
        else:
            ts = times[i - 1]
            ks = strikes[i - 1]
            fs = fwds[i - 1]
            ivols = iv_surface.black_volatility(ts, ks, fs)

        calib_times.append(ts)
        fwd_vol2 = (ivole**2 * te - ivols**2 * ts) / (te - ts)
        calib_lvols.append(np.sqrt(np.maximum(fwd_vol2, 0.0)))

    assert np.allclose(lv.t_grid, calib_times, rtol=0.0, atol=1e-8)
    assert np.allclose(lv.vol_grid, calib_lvols, rtol=0.0, atol=1e-8)


def test_lv_calib_black_constant():
    # Pick ivol
    iv_surface = make_tssvi1()
    valdate = dt.datetime(2025, 12, 15)
    iv_surface.base_date = valdate

    # Calibrate Black LV through main function
    dates = np.asarray([dt.datetime(2027, 12, 15)])
    fwds = np.full(len(dates), 1.0) # Only caring about ATM
    strikes = fwds # Only caring about ATM
    lv_result = calib_lv_black(iv_surface, valdate, dates, strikes, fwds)
    lv = lv_result['lv']

    # Calibrate by hand
    times = timegrids.model_time(valdate, dates)
    te, ke, fe = times[0], strikes[0], fwds[0]
    calib_lvol = iv_surface.black_volatility(te, ke, fe)

    assert isequal(lv.vol, calib_lvol, 1e-8)


##################### Calib LvSection #############################################################

def test_calibrate_lv_bysections():
    """ Calibrated LV must reproduce market vols within 200 bps RMSE at each expiry """
    calib_config = CALIB_CONFIG.copy()
    calib_config['force_restart'] = True
    mkt = default_market_repository()[CALIB_VALDATE]
    calib = default_calibration_repository()[CALIB_VALDATE]
    result = calibrate_lv_bysections(CALIB_NAME, calib_config, mkt, calib, calc_pde_vols=True)
    lv, iv_data, pde_vols = result['lv'], result['iv_data'], result['pde_vols']

    # Check output consistency
    n_expiries = len(iv_data.expiries) # 6 for ABC 2025-12-15
    assert isinstance(lv, InterpolatedParamLocalVol)
    assert len(lv.t_grid) == n_expiries
    assert lv.name == CALIB_NAME
    assert lv.valdate == CALIB_VALDATE

    # Check accuracy
    for mkt_vols, exp_pde_vols in zip(iv_data.vols, pde_vols, strict=True):
        assert all(v > 0.0 for v in exp_pde_vols)
        assert metrics.rmse(mkt_vols, exp_pde_vols) < 0.02


def test_calibrate_lv_bysections_least_squares():
    """ Calibrated LV must reproduce market vols within 200 bps RMSE at each expiry """
    calib_config = CALIB_CONFIG.copy()
    calib_config['optimizer'] = 'LeastSquares'
    calib_config['model_name'] = "VSVI"
    mkt = default_market_repository()[CALIB_VALDATE]
    calib = default_calibration_repository()[CALIB_VALDATE]
    result = calibrate_lv_bysections(CALIB_NAME, calib_config, mkt, calib, calc_pde_vols=True)
    lv, iv_data, pde_vols = result['lv'], result['iv_data'], result['pde_vols']
    # iv_data, pde_vols = result['iv_data'], result['pde_vols']

    # Check output consistency
    n_expiries = len(iv_data.expiries) # 6 for ABC 2025-12-15
    assert isinstance(lv, InterpolatedParamLocalVol)
    assert len(lv.t_grid) == n_expiries
    assert lv.name == CALIB_NAME
    assert lv.valdate == CALIB_VALDATE

    # Check accuracy
    for mkt_vols, exp_pde_vols in zip(iv_data.vols, pde_vols, strict=True):
        assert all(v > 0.0 for v in exp_pde_vols)
        # print(metrics.rmse(mkt_vols, exp_pde_vols))
        assert metrics.rmse(mkt_vols, exp_pde_vols) < 0.025


##################### lvsection_calib: additional coverage ########################################

class _BuilderCapturedError(Exception):
    """ Raised by a fake LvObjectiveBuilder to stop calibrate_lv_bysections right after the penalty mapping """


@pytest.mark.parametrize("config_value, expected", [('model', PenaltyType.MODEL), ('Prices', PenaltyType.PRICES),
                                                    ('INFINITY', PenaltyType.INFINITY), (None, PenaltyType.INFINITY)])
def test_calibrate_lv_bysections_penalty_from_config(monkeypatch, config_value, expected):
    """ Config penalty string (case-insensitive, default 'infinity') is mapped to the PenaltyType given to the
        objective builder """
    def fake_builder(*args, penalty_type, **kwargs):
        raise _BuilderCapturedError(penalty_type)

    monkeypatch.setattr(lvsection_calib, 'LvObjectiveBuilder', fake_builder)
    config = {**CALIB_CONFIG, 'force_restart': True}
    if config_value is not None:
        config['penalty_type'] = config_value
    with pytest.raises(_BuilderCapturedError) as exc:
        calibrate_lv_bysections(CALIB_NAME, config, default_market_repository()[CALIB_VALDATE],
                                default_calibration_repository()[CALIB_VALDATE])
    assert exc.value.args[0] is expected


def test_objective_unknown_penalty_type_raises():
    builder = _make_builder()
    builder.exp_idx = 0
    builder.cf_prices = np.array([0.005, 0.004])
    builder.lv.check_params.return_value = (False, 0.5)
    builder.penalty_type = 'bogus'  # bypass the enum
    with pytest.raises(ValueError, match="Unsupported penalty type"):
        builder.objective(np.array([0.1, 0.2]))


def test_initialize_first_expiry_too_early_raises():
    builder = _make_builder(expiry_grid=[fpde.FWD_PDE_START_TIME, 1.0])
    with pytest.raises(RuntimeError, match="First expiry too early"):
        builder.initialize()


_LV_PDE_CONFIG = fpde.PdeConfig(n_timesteps=10, n_meshes=30, scheme='rannacher', rescale_x=True, rescale_p=True,
                                shift_forward=False)


def _real_builder(expiry_grid=(0.5, 1.0)) -> LvObjectiveBuilder:
    """ Builder on a fresh (uncalibrated) BiExp LV, with distinct dummy targets per expiry """
    calib = default_calibration_repository()[CALIB_VALDATE]
    lv = calib.get_localvol_or_new(CALIB_NAME, 'BiExp', t_grid=[0.0, *expiry_grid[:-1]], force_new=True)
    n = len(expiry_grid)
    fwds = [1.0 + 0.01 * i for i in range(n)]
    strikes = [np.array([0.9, 1.0, 1.1]) * fwds[i] for i in range(n)]
    cf_prices = [np.array([0.10, 0.08, 0.10]) * (1.0 + 0.2 * i) for i in range(n)]
    return LvObjectiveBuilder(lv, list(expiry_grid), fwds, strikes, cf_prices, _LV_PDE_CONFIG)


def test_initialize_density_normalised():
    x, dx, p = _real_builder().initialize()
    assert np.all(p >= 0.0)
    assert np.sum(p) * dx == pytest.approx(1.0, abs=1e-10)
    np.testing.assert_allclose(np.diff(x), dx, rtol=1e-10)


def test_set_expiry_selects_targets_and_step_grid():
    builder = _real_builder()
    builder.n_evals = 7
    builder.set_expiry(0, None, None, None)
    assert builder.step_grid[0] == pytest.approx(fpde.FWD_PDE_START_TIME)
    assert builder.step_grid[-1] == pytest.approx(0.5)
    assert builder.fwd == builder.fwds[0]
    assert builder.strikes is builder.strike_surface[0] and builder.cf_prices is builder.cf_price_surface[0]
    assert builder.n_evals == 0
    assert builder.history == [{'evals': [], 'rmses': []}, None]

    old_x, old_p = np.linspace(-1.0, 1.0, 5), np.full(5, 0.2)
    builder.set_expiry(1, old_x, 0.5, old_p)
    assert builder.step_grid[0] == pytest.approx(0.5) and builder.step_grid[-1] == pytest.approx(1.0)
    assert builder.fwd == builder.fwds[1] and builder.strikes is builder.strike_surface[1]
    assert builder.old_x is old_x and builder.old_dx == 0.5 and builder.old_p is old_p


def test_objective_accepted_path_tracks_evals_and_history():
    builder = _real_builder()
    builder.set_expiry(0, None, None, None)
    params = builder.lv.params(0)
    rmse = builder.objective(params)
    assert rmse == builder.rmse == pytest.approx(metrics.rmse(builder.pde_prices, builder.cf_prices))
    assert np.all(np.asarray(builder.pde_prices) > 0.0)
    builder.objective(params)
    assert builder.n_evals == 2
    assert builder.history[0]['evals'] == [1, 2]
    assert builder.history[0]['rmses'] == [pytest.approx(rmse)] * 2


def test_residuals_accepted_path_consistent_with_objective():
    builder = _real_builder()
    builder.set_expiry(0, None, None, None)
    res = builder.residuals(builder.lv.params(0))
    np.testing.assert_allclose(res, np.asarray(builder.pde_prices) - builder.cf_prices)
    assert np.sqrt(np.mean(res ** 2)) == pytest.approx(builder.rmse)


def test_density_carried_to_next_expiry(monkeypatch):
    """ Only the first expiry starts from the analytical density: later expiries evolve the stored one """
    builder = _real_builder()
    builder.set_expiry(0, None, None, None)
    builder.objective(builder.lv.params(0))
    new_x, new_dx, new_p = builder.new_x, builder.new_dx, builder.new_p

    def no_initialize():
        raise AssertionError("initialize() must not be called after the first expiry")

    monkeypatch.setattr(builder, 'initialize', no_initialize)
    builder.set_expiry(1, new_x, new_dx, new_p)
    rmse = builder.objective(builder.lv.params(1))
    assert np.isfinite(rmse)
    assert np.sum(builder.new_p) * builder.new_dx == pytest.approx(1.0, abs=1e-6)


def test_calibrate_lv_bysections_sol_as_init_and_history():
    config = {**CALIB_CONFIG, 'force_restart': True, 'sol_as_init': True}
    mkt = default_market_repository()[CALIB_VALDATE]
    result = calibrate_lv_bysections(CALIB_NAME, config, mkt, default_calibration_repository()[CALIB_VALDATE],
                                     calc_pde_vols=True)
    assert set(result) == {'lv', 'iv_data', 'pde_vols', 'history'}
    history = result['history']
    assert len(history) == len(result['iv_data'].expiries)
    for h in history:
        assert len(h['evals']) == len(h['rmses']) > 0
        assert np.all(np.diff(h['evals']) > 0)
    for mkt_vols, exp_pde_vols in zip(result['iv_data'].vols, result['pde_vols'], strict=True):
        assert metrics.rmse(mkt_vols, exp_pde_vols) < 0.02


##################### dupire_formula: PDF method, masks and logging ##############################

_DUPIRE_X = np.array([0.7, 0.85, 1.0, 1.15, 1.4])


@pytest.mark.parametrize("make_surface", [make_tssvi1, make_tssvi2, make_flat_surface])
def test_dupire_pdf_method_matches_impliedvol_method(make_surface):
    """ Same Dupire local vol through the density (PDF) and through the implied vol derivatives """
    iv_surf, pdf_surf = make_surface(), make_surface()
    pdf_surf.lv_method = LvMethod.PDF
    iv_lv = dupire_formula(iv_surf, ts=0.25, te=1.0, x=_DUPIRE_X)
    pdf_lv = dupire_formula(pdf_surf, ts=0.25, te=1.0, x=_DUPIRE_X)
    assert np.all(np.isfinite(pdf_lv)) and np.all(pdf_lv > 0.0)
    np.testing.assert_allclose(pdf_lv, iv_lv, rtol=1e-4)


def test_dupire_pdf_method_flat_surface_recovers_constant_vol():
    surface = make_flat_surface()
    surface.lv_method = LvMethod.PDF
    np.testing.assert_allclose(dupire_formula(surface, ts=0.5, te=1.0, x=_DUPIRE_X), FLAT_VOL, rtol=0, atol=1e-6)


def test_dupire_zero_implied_vol_gives_zero_local_vol(caplog):
    """ IV below threshold: local vol set to 0 rather than dividing by a vanishing denominator """
    surf = MagicMock()
    surf.lv_method = LvMethod.ImpliedVol
    surf.dvariance_dt.return_value = np.array([0.04, 0.04])
    surf.taylor_dx.return_value = (np.array([1e-9, 0.20]), np.zeros(2), np.zeros(2))
    with caplog.at_level(logging.DEBUG, logger="dupire_calib"):
        result = dupire_formula(surf, ts=0.5, te=1.0, x=np.array([1.0, 1.0]))
    assert result[0] == 0.0 and result[1] == pytest.approx(0.20, abs=1e-12)
    assert "Zero-mask found for 1 points" in caplog.text


def test_dupire_pdf_zero_stdev_gives_zero_local_vol(caplog):
    surf = MagicMock()
    surf.lv_method = LvMethod.PDF
    surf.dvariance_dt.return_value = np.array([0.04])
    surf.black_volatility.return_value = np.array([0.0])
    surf.density.return_value = np.array([1.0])
    with caplog.at_level(logging.DEBUG, logger="dupire_calib"):
        result = dupire_formula(surf, ts=0.5, te=1.0, x=np.array([1.0]))
    assert result[0] == 0.0
    assert "Zero-mask found for 1 points" in caplog.text


def test_dupire_negative_forward_variance_floored_at_zero(caplog):
    """ Calendar arbitrage (decreasing total variance): sigma2 < 0 is floored at 0 """
    surf = MagicMock()
    surf.lv_method = LvMethod.ImpliedVol
    surf.dvariance_dt.return_value = np.array([-0.01, 0.04])
    surf.taylor_dx.return_value = (np.array([0.20, 0.20]), np.zeros(2), np.zeros(2))
    with caplog.at_level(logging.DEBUG, logger="dupire_calib"):
        result = dupire_formula(surf, ts=0.5, te=1.0, x=np.array([1.0, 1.0]))
    assert result[0] == 0.0 and result[1] > 0.0
    assert "Negative squared vol found for 1 points" in caplog.text


##################### calib_lv_dupire: time buckets and verbose ##################################

def test_calib_lv_dupire_time_buckets():
    """ Bucket grid: 4 points in [0, 0.5], 1 in [0.5, 2] """
    buckets = [timegrids.TimeGridBucket(0.0, 0.5, 4), timegrids.TimeGridBucket(0.5, 2.0, 1)]
    result = calib_lv_dupire(make_tssvi1(), time_buckets=buckets, n_strikes=3)
    builder = timegrids.BucketTimeGridBuilder(include_t0=True, buckets=buckets)
    builder.add_grid(np.asarray([2.0]))
    np.testing.assert_allclose(result['t_grid'], builder.complete_grid(), rtol=0, atol=1e-15)
    assert result['t_grid'][0] == 0.0 and result['t_grid'][-1] == pytest.approx(2.0)
    assert np.count_nonzero(np.diff(result['t_grid'][result['t_grid'] <= 0.5]) > 0) >= 2  # denser early


def test_calib_lv_dupire_slices_match_dupire_formula():
    """ Each slice is Dupire between consecutive grid times, on a moneyness axis from the ATM stdev at te """
    surface = make_tssvi1()
    result = calib_lv_dupire(surface, points_per_year=2, n_strikes=4, tmax=1.0)
    t = result['t_grid']
    for i in range(len(t) - 1):
        np.testing.assert_allclose(result['lv_matrix'][i], dupire_formula(surface, t[i], t[i + 1],
                                                                         result['moneyness'][i]), rtol=1e-14)
        assert len(result['moneyness'][i]) == 4 and np.all(np.diff(result['moneyness'][i]) > 0)


def test_calib_lv_dupire_verbose_logs(caplog):
    with caplog.at_level(logging.INFO, logger="dupire_calib"):
        result = calib_lv_dupire(make_tssvi1(), points_per_year=2, n_strikes=3, tmax=1.0, verbose=True)
    n_slices = len(result['t_grid']) - 1
    assert caplog.text.count("Iteration") == n_slices
    assert "Moneynesses:" in caplog.text and "Local vol:" in caplog.text


def test_black_from_vols_single_expiry_is_constant():
    lv = calib_black_from_vols([1.0], [0.2])['lv']
    assert isinstance(lv, ConstantLocalVol)


def test_black_from_vols_floors_negative_forward_variance(caplog):
    # Total variance decreases from 0.5Y to 1Y (calendar arbitrage): the forward vol is floored at 0
    with caplog.at_level(logging.WARNING):
        lv = calib_black_from_vols([0.5, 1.0, 2.0], [0.30, 0.20, 0.25])['lv']
    assert "Negative forward variance at T=1.000" in caplog.text
    np.testing.assert_allclose(lv.t_grid, [0.0, 0.5, 1.0])
    np.testing.assert_allclose(lv.vol_grid, [0.30, 0.0, np.sqrt(0.25**2 * 2.0 - 0.20**2)], rtol=1e-14)
