import pytest
import datetime as dt
import numpy as np
import numpy.typing as npt
import json
from sdevpy.pricingcontext import default_calibration_repository
from sdevpy.volatility.localvol.localvol import InterpolatedParamLocalVol, MatrixLocalVol
from sdevpy.volatility.impliedvol.models.biexp import BiExpSection
from sdevpy.volatility.impliedvol.models.tssvi1 import TsSvi1
from sdevpy.volatility.impliedvol.models.tssvi2 import TsSvi2
from sdevpy.volatility.impliedvol.models.logmix import LogMix
from sdevpy.volatility.localvol.lvsection_calib import LvObjectiveBuilder
from sdevpy.pde import forwardpde as fpde
from sdevpy.analytics import black
from sdevpy.utilities.tools import isequal
from sdevpy.utilities import dates
from sdevpy.volatility.localvol.localvol import (ConstantLocalVol, FlatLocalVolSection, InterpolatedLocalVolSection,
                                                 ParamLocalVolSection, VectorLocalVol, create_interpolated_section)
from sdevpy.volatility.localvol import localvol_factory as lvf


############### TEST HELPERS ######################################################################
VALID_PARAMS  = np.array([0.24, 0.32, 0.34, 0.05, 0.04, -0.8])
T_GRID    = np.array([0.25, 0.5, 1.0, 2.0])
LOGM_GRID = np.array([-0.25, -0.2, 0.0, 0.2, 0.25])
FLAT_VOL = 0.20

# s0, sinf, chi, tau, alpha, beta, r, x0star, lambda0, gamma, delta
FLAT_TSSVI1_PARAMS = [FLAT_VOL, FLAT_VOL, 0.0, 1.0, 0.0, 0.5, 0.0, 0.0, 0.1, 1.0, 1.0]

LV_T_GRID  = np.array([0.0, 0.5])
IV_T_GRID  = np.array([0.5, 1.0])
FWD     = 100.0
FWDS    = [FWD, FWD]
STRIKES = [np.array([90.0, 100.0, 110.0]),
           np.array([90.0, 100.0, 110.0])]

# a=0.04, b=0.001>0, rho=0, m=0, sigma=0.1>0 — all svi_check_params constraints satisfied
# VALID_SVI   = np.array([0.04, 0.001, 0.0, 0.0, 0.10])
# b < 0 — fails svi_check_params immediately
INVALID_SVI = np.array([0.04, -0.10, 0.0, 0.0, 0.10])

VALID_BIEXP   = np.array([0.22, 0.32, 0.34, 0.05, 0.04, -0.8])


def make_lv_by_sections(t_grid: list[float]=None, params: npt.ArrayLike=None):
    if t_grid is None:
        t_grid = [0.25, 0.5, 1.0, 2.0]
    if params is None:
        params = VALID_PARAMS
    sections = [BiExpSection(t) for t in t_grid]
    lv = InterpolatedParamLocalVol(sections, valdate=dt.datetime(2025, 12, 15))
    for i in range(len(t_grid)):
        lv.update_params(i, params)
    return lv

def make_logm_matrix():
    t, lm = np.meshgrid(T_GRID, LOGM_GRID, indexing='ij')
    return lm

def make_vol_matrix(t_grid=T_GRID, logm_grid=LOGM_GRID):
    t, lm = np.meshgrid(t_grid, logm_grid, indexing='ij')
    return lv_func_def(t, lm) # 0.20 + 0.02 * t - 0.05 * lm

def lv_func_def(t, lm):
    return 0.20 + 0.02 * t - 0.05 * lm

def make_mlv(**kwargs):
    """ Make MatrixLocalVol """
    t, lm = np.meshgrid(T_GRID, LOGM_GRID, indexing='ij')
    return MatrixLocalVol(T_GRID, lm, make_vol_matrix(), **kwargs)

def make_flat_surface():
    s = TsSvi1()
    s.update_params(FLAT_TSSVI1_PARAMS)
    return s

def make_tssvi1():
    s = TsSvi1()
    s.update_params(s.initial_point())
    return s

def make_tssvi2():
    s = TsSvi2()
    s.update_params(s.initial_point())
    return s

def make_logmix2():
    s = LogMix(n_mix=2)
    s.update_params(s.initial_point())
    return s

def make_iplv(params=VALID_BIEXP):
    """ Make InterpolatedParamLocalVol """
    sections = [BiExpSection(t) for t in LV_T_GRID]
    lv = InterpolatedParamLocalVol(sections)
    for i in range(len(LV_T_GRID)):
        lv.update_params(i, params)
    return lv

def make_prices():
    return [black.price(exp, STRIKES[i], True, FWD, FLAT_VOL)
            for i, exp in enumerate(IV_T_GRID)]

def make_pde_config():
    return fpde.PdeConfig(n_timesteps=5, n_meshes=30,
                          scheme='rannacher', rescale_x=True, rescale_p=True)

def make_builder():
    return LvObjectiveBuilder(make_iplv(), IV_T_GRID, FWDS, STRIKES, make_prices(), make_pde_config())


##################### LV calib by sections ########################################################
def test_lv_bysections_builder_initialize_density_integrates_to_one():
    """ Initial lognormal density on the log-spot grid must integrate to ≈ 1 """
    builder = make_builder()
    old_x, _, old_p = builder.initialize()
    assert abs(np.trapezoid(old_p, old_x) - 1.0) < 0.00001


def test_lv_bysections_builder_set_expiry_updates_slice_state():
    builder = make_builder()
    old_x, old_dx, old_p = builder.initialize()
    builder.set_expiry(0, old_x, old_dx, old_p)

    assert builder.exp_idx == 0
    assert builder.fwd == FWDS[0]
    assert np.allclose(builder.strikes, STRIKES[0], rtol=0.0, atol=1e-8)
    assert np.allclose(builder.cf_prices, make_prices()[0], rtol=0.0, atol=1e-8)


def test_lv_bysections_builder_objective_feasible_params_returns_finite_nonneg():
    """ Feasible params must produce a finite, non-negative RMSE """
    builder = make_builder()
    old_x, old_dx, old_p = builder.initialize()
    builder.set_expiry(0, old_x, old_dx, old_p)

    result = builder.objective(VALID_BIEXP)

    assert np.isfinite(result)
    assert result >= 0.0


def test_lv_bysections_builder_calculate_vols_has_correct_length_and_positive_values():
    """ calculate_vols() must return one positive vol per strike """
    builder = make_builder()
    old_x, old_dx, old_p = builder.initialize()
    builder.set_expiry(0, old_x, old_dx, old_p)
    builder.objective(VALID_BIEXP) # Populates pde_prices

    vols = builder.calculate_vols()
    # print(vols)

    assert len(vols) == len(STRIKES[0])
    assert all(v > 0.0 for v in vols)


##################### LV by matrix interpolation ##################################################
def test_lv_bymatrix_value_on_grid_nodes():
    """ Values at grid nodes must exactly reproduce the input matrix. """
    lv = make_mlv()
    vol_matrix = make_vol_matrix()
    for i, t in enumerate(T_GRID):
        for j, lm in enumerate(LOGM_GRID):
            assert np.isclose(lv.value(t, lm), vol_matrix[i, j])


def test_lv_bymatrix_extrap_below_t():
    """ t below grid must return the same value as t_grid[0]. """
    lv = make_mlv()
    assert np.isclose(lv.value(0.0, 0.0), lv.value(T_GRID[0], 0.0))


def test_lv_bymatrix_extrap_above_t():
    """ t above grid must return the same value as t_grid[-1]. """
    lv = make_mlv()
    assert np.isclose(lv.value(100.0, 0.0), lv.value(T_GRID[-1], 0.0))


def test_lv_bymatrix_extrap_below_logm():
    """ logm below grid must return the same value as logm_grid[0]. """
    lv = make_mlv()
    assert np.isclose(lv.value(1.0, -10.0), lv.value(1.0, LOGM_GRID[0]))


def test_lv_bymatrix_extrap_above_logm():
    """ logm above grid must return the same value as logm_grid[-1]. """
    lv = make_mlv()
    assert np.isclose(lv.value(1.0, 10.0), lv.value(1.0, LOGM_GRID[-1]))


def test_lv_bymatrix_flat_surface_everywhere():
    """ A flat vol surface must return the same value at all (t, logm), including outside the grid. """
    lv = MatrixLocalVol(T_GRID, make_logm_matrix(), np.full((4, 5), 0.25))
    for t in [0.0, 0.5, 1.5, 5.0]:
        for lm in [-1.0, 0.0, 1.0]:
            assert np.isclose(lv.value(t, lm), 0.25)


def test_lv_bymatrix_section_consistent_with_value():
    """ section(t)(logm) must equal value(t, logm) for any logm. """
    lv = make_mlv()
    t = 0.75
    logm = np.array([-0.15, 0.0, 0.15])
    assert np.allclose(lv.section(t).value(logm), lv.value(t, logm), rtol=0.0, atol=1e-8)


def test_lv_bymatrix_dump():
    lv = make_mlv()
    lv.valdate = lv.snapdate = dt.datetime(2025, 12, 15)
    lv_data = lv.dump_data()
    # print(lv_data)
    sections = lv_data['sections']
    assert len(sections) == 4

    test_section = sections[1]
    assert abs(test_section['time'] - 0.5) < 1e-10
    assert test_section['model'] == 'cubicspline'
    assert len(test_section['logm']) == 5

    test_vol = np.asarray(test_section['vol'])
    ref_vol = np.asarray([0.2225, 0.22, 0.21, 0.2, 0.1975])
    assert np.allclose(test_vol, ref_vol, rtol=0.0, atol=1e-8)


def test_lv_matrix_read():
    name, valdate = 'ABC', dt.datetime(2025, 12, 15)
    model_name = 'Matrix'
    calib = default_calibration_repository()[valdate]
    lv = calib.get_localvol(name, model_name)
    section = lv.section_at_index(1)
    time = section.time
    assert isequal(time, 0.020202020202020204)
    assert section.interp_type == 'cubicspline'
    assert len(section.logm_list) == 100
    assert len(section.vol_list) == 100


@pytest.mark.parametrize('model_name', ['Matrix', 'BiExp'])
def test_lv_reload_keeps_metadata_and_can_be_saved_again(tmp_path, model_name):
    """ An LV read from storage keeps its name/dates and round-trips through save """
    from sdevpy.calibration.filesource import CalibrationDataFileSource
    from sdevpy.calibration.repository import CalibrationDataRepository

    name, valdate = 'ABC', dt.datetime(2025, 12, 15)
    lv = default_calibration_repository()[valdate].get_localvol(name, model_name)
    assert lv.name == name
    assert lv.valdate == valdate
    assert lv.snapdate == valdate

    calib = CalibrationDataRepository(CalibrationDataFileSource(tmp_path))[valdate]
    calib.save_localvol(name, model_name, lv)  # Failed before: no valdate / list has no tolist
    assert calib.get_localvol(name, model_name).dump_data() == lv.dump_data()


##################### LV by sections ##############################################################
def test_lv_sections_sorted_by_time():
    """ Sections passed in reverse order should be stored sorted by time """
    sections = [BiExpSection(t) for t in [2.0, 0.5, 1.0]]
    lv = InterpolatedParamLocalVol(sections)
    times = [s.time for s in lv.sections]
    assert times == sorted(times)


def test_lv_t_grid_matches_sections():
    """ LV's time grid matches sections' """
    sections = [BiExpSection(t) for t in [3.0, 1.0, 0.5]]
    lv = InterpolatedParamLocalVol(sections)
    assert lv.t_grid == [0.5, 1.0, 3.0]


def test_lv_by_section_values():
    """Between pillars, value() must delegate to the upper (right) section."""
    t_grid = [0.5, 1.0, 2.0]
    params_mid  = np.array([0.24, 0.32, 0.34, 0.05, 0.04, -0.8])
    params_high = np.array([0.28, 0.34, 0.38, 0.06, 0.03, -0.6])
    # params_mid  = np.array([0.04, 0.1, 0.0, 0.0, 0.2])
    # params_high = np.array([0.09, 0.2, 0.0, 0.0, 0.3])
    sections = [BiExpSection(t) for t in t_grid]
    lv = InterpolatedParamLocalVol(sections)
    lv.update_params(0, params_mid)
    lv.update_params(1, params_high)
    lv.update_params(2, params_mid)

    logm = np.asarray([-0.5, 0.0, 0.5])
    # logm = np.asarray([-0.5, 0.0, 0.5])
    test = lv.value(0.75, logm)
    # section1 = lv.section_at_index(0)
    # section2 = lv.section_at_index(1)
    # test1 = section1.value(logm)
    # test2 = section2.value(logm)
    # print(test)
    # print(test1)
    # print(test2)
    ref = np.asarray([0.31997821, 0.24, 0.33999348])
    # ref = np.asarray([0.43324738, 0.34641016, 0.43324738])
    assert np.allclose(test, ref, rtol=0.0, atol=1e-8)


def test_lv_sections_return_time():
    lv = make_lv_by_sections(t_grid=[0.5, 1.0])
    assert lv.section(0).time == 0.5
    assert lv.section(1).time == 1.0


def test_lv_update_params_do_not_mutate():
    """ Mutating the source array after update_params must not change stored params """
    lv = make_lv_by_sections(t_grid=[1.0])
    p = np.array([0.04, 0.1, 0.0, 0.0, 0.2])
    lv.update_params(0, p)
    p[0] = 999.0
    assert lv.params(0)[0] != 999.0


def test_lv_check_params():
    lv = make_lv_by_sections()
    is_ok, penalty = lv.check_params(0)
    assert is_ok
    assert penalty == 0.0


def test_lv_bysections_dump_data_keys():
    data = make_lv_by_sections().dump_data()
    assert set(data.keys()) == {'name', 'valdate', 'snapdate', 'sections'}


##################### Time interpolation convention ###############################################
def test_lv_section_lookup_is_lower_bound():
    """ Section i covers [t_i, t_{i+1}): pillars pick their own section, times in between the lower one,
        times outside the grid are clamped """
    lv = VectorLocalVol([0.0, 0.5, 1.0], [0.1, 0.2, 0.3])
    for t, vol in [(-1.0, 0.1), (0.0, 0.1), (0.25, 0.1), (0.5, 0.2), (0.5 - 1e-12, 0.2), (0.75, 0.2),
                   (1.0, 0.3), (50.0, 0.3)]:
        assert lv.section(t).vol == vol, t


##################### LocalVol base: path variance / vol, ivol guess, dump ########################
def test_lv_base_kwargs_defaults():
    lv = ConstantLocalVol(0.2)
    assert lv.valdate is None and lv.snapdate is None and lv.name == 'Unknown'
    valdate = dt.datetime(2025, 12, 15)
    lv = ConstantLocalVol(0.2, valdate=valdate, name='ABC')
    assert lv.snapdate == valdate and lv.name == 'ABC'


@pytest.mark.parametrize("t", [0.1, 1.0, 7.5])
def test_lv_path_variance_constant(t):
    lv = ConstantLocalVol(0.2)
    logm = np.array([-0.5, 0.0, 0.5])
    np.testing.assert_allclose(lv.path_variance(t, logm), 0.04 * t, rtol=1e-14)
    np.testing.assert_allclose(lv.path_vol(t, logm), 0.2, rtol=1e-14)


def test_lv_path_variance_piecewise_constant_is_exact():
    """ With steps aligned on the pillars, the left-point rule integrates a piecewise constant LV exactly """
    lv = VectorLocalVol([0.0, 1.0], [0.2, 0.3])
    assert lv.path_variance(2.0, [0.0], n_steps=16)[0] == pytest.approx(0.04 + 0.09, rel=1e-14)
    assert lv.path_vol(2.0, [0.0], n_steps=16)[0] == pytest.approx(np.sqrt(0.13 / 2.0), rel=1e-14)
    assert lv.path_variance(1.0, [0.0], n_steps=4)[0] == pytest.approx(0.04, rel=1e-14)


def test_lv_path_variance_left_point_rule():
    """ Each step uses the LV at its start time, floored at INT_START_TIME """
    lv = VectorLocalVol([0.0, 0.3], [0.2, 0.4])
    # 2 steps of 0.5: [0, 0.5] uses t=1/365 -> 0.2, [0.5, 1.0] uses t=0.5 -> 0.4
    assert lv.path_variance(1.0, 0.0, n_steps=2) == pytest.approx(0.5 * 0.04 + 0.5 * 0.16, rel=1e-14)
    # 1 step: start time is floored to INT_START_TIME, which is before the 2nd pillar
    assert lv.path_variance(1.0, 0.0, n_steps=1) == pytest.approx(0.04, rel=1e-14)


def test_lv_path_variance_shape_follows_logm():
    lv = make_mlv()
    assert lv.path_variance(1.0, 0.1).shape == ()
    assert lv.path_variance(1.0, [0.1]).shape == (1,)
    assert lv.path_variance(1.0, np.zeros((2, 3))).shape == (2, 3)


def test_lv_path_vol_matrix_between_section_vols():
    lv = make_mlv()
    t = 2.0
    pv = lv.path_vol(t, [0.0])[0]
    section_vols = [lv.value(ti, 0.0) for ti in T_GRID]
    assert min(section_vols) <= pv <= max(section_vols)


def test_lv_ivol_guess_flat():
    assert ConstantLocalVol(0.2).ivol_guess(1.0) == pytest.approx(0.2, rel=1e-14)
    assert ConstantLocalVol(2.0).ivol_guess(1.0) == 1.5  # Default cap
    assert ConstantLocalVol(2.0).ivol_guess(1.0, cap=3.0) == pytest.approx(2.0, rel=1e-14)


def test_lv_ivol_guess_takes_max_over_wings():
    """ Skewed LV: the low-strike wing has the highest vol and drives the guess """
    lv = make_mlv()  # 0.20 + 0.02 t - 0.05 logm, flat outside [-0.25, 0.25]
    t = 1.0
    atm = lv.path_vol(t, [0.0])[0]
    stdev = 3.0 * atm * np.sqrt(t)
    expected = max(lv.path_vol(t, [-stdev, stdev]).max(), atm)
    assert lv.ivol_guess(t) == pytest.approx(expected, rel=1e-14)
    assert lv.ivol_guess(t) > atm


def test_lv_dump_to_file(tmp_path):
    valdate = dt.datetime(2025, 12, 15, 10, 30, 0)
    lv = ConstantLocalVol(0.2, valdate=valdate, name='ABC')
    file = tmp_path / "lv.json"
    lv.dump(file, indent=4)
    assert json.loads(file.read_text()) == lv.dump_data()
    assert '\n    "name"' in file.read_text()


##################### ConstantLocalVol ############################################################
def test_constant_lv_value_and_section():
    lv = ConstantLocalVol(0.25)
    np.testing.assert_array_equal(lv.value(3.0, np.array([-1.0, 0.0, 1.0])), 0.25)
    assert lv.value(3.0, 0.0).shape == ()
    section = lv.section(0.5)
    assert isinstance(section, FlatLocalVolSection) and section.time == 100.0 and section.vol == 0.25


def test_constant_lv_dump_data():
    valdate, snapdate = dt.datetime(2025, 12, 15, 10, 30, 0), dt.datetime(2025, 12, 15, 17, 0, 0)
    data = ConstantLocalVol(0.25, valdate=valdate, snapdate=snapdate, name='ABC').dump_data()
    assert data == {'name': 'ABC', 'valdate': valdate.strftime(dates.DATETIME_FORMAT),
                    'snapdate': snapdate.strftime(dates.DATETIME_FORMAT),
                    'sections': [{'time': 100.0, 'model': 'flat', 'vol': 0.25}]}


def test_constant_lv_dump_data_missing_dates():
    with pytest.raises(ValueError, match="Cannot dump ConstantLocalVol: no valuation date"):
        ConstantLocalVol(0.2).dump_data()
    with pytest.raises(ValueError, match="Cannot dump ConstantLocalVol: no snap date"):
        ConstantLocalVol(0.2, valdate=dt.datetime(2025, 12, 15), snapdate=None).dump_data()


##################### VectorLocalVol / FlatLocalVolSection ########################################
def test_flat_section():
    section = FlatLocalVolSection(0.5, 0.3)
    out = section.value(np.array([[-1.0, 0.0], [0.5, 2.0]]))
    assert out.shape == (2, 2) and out.dtype == float
    np.testing.assert_array_equal(out, 0.3)
    assert section.dump() == {'time': 0.5, 'model': 'flat', 'vol': 0.3}


def test_vector_lv_value_no_spot_dependence():
    lv = VectorLocalVol([0.0, 1.0, 2.0], [0.2, 0.25, 0.3])
    logm = np.linspace(-1.0, 1.0, 5)
    np.testing.assert_array_equal(lv.value(1.5, logm), 0.25)


def test_vector_lv_size_mismatch():
    with pytest.raises(ValueError, match="Incompatible sizes between time grid and vol grid"):
        VectorLocalVol([0.0, 1.0], [0.2])


def test_vector_lv_update_vol():
    lv = VectorLocalVol([0.0, 1.0, 2.0], [0.2, 0.25, 0.3])
    lv.update_vol(1, 0.4)
    assert [s.vol for s in lv.sections] == [0.2, 0.4, 0.3]
    assert [s.time for s in lv.sections] == [0.0, 1.0, 2.0]
    assert lv.value(1.5, 0.0) == 0.4


def test_vector_lv_refresh_after_external_change():
    lv = VectorLocalVol([0.0, 1.0], [0.2, 0.25])
    lv.vol_grid[0] = 0.5
    lv._refresh_sections()
    assert lv.value(0.5, 0.0) == 0.5


def test_vector_lv_refresh_size_mismatch():
    lv = VectorLocalVol([0.0, 1.0], [0.2, 0.25])
    lv.vol_grid.append(0.3)
    with pytest.raises(ValueError, match="Incompatible sizes between new vol grid and existing time grid"):
        lv._refresh_sections()


def test_vector_lv_dump_data():
    valdate = dt.datetime(2025, 12, 15)
    data = VectorLocalVol([0.0, 1.0], [0.2, 0.25], valdate=valdate, name='ABC').dump_data()
    assert data['name'] == 'ABC' and data['valdate'] == data['snapdate'] == valdate.strftime(dates.DATETIME_FORMAT)
    assert data['sections'] == [{'time': 0.0, 'model': 'flat', 'vol': 0.2}, {'time': 1.0, 'model': 'flat', 'vol': 0.25}]


def test_time_interpolated_lv_dump_data_missing_dates():
    with pytest.raises(ValueError, match="Cannot dump TimeInterpolatedLocalVol: no valuation date"):
        VectorLocalVol([0.0], [0.2]).dump_data()
    with pytest.raises(ValueError, match="Cannot dump TimeInterpolatedLocalVol: no snap date"):
        VectorLocalVol([0.0], [0.2], valdate=dt.datetime(2025, 12, 15), snapdate=None).dump_data()


@pytest.mark.xfail(strict=True, reason="VectorLocalVol sorts its sections (and t_grid) by time but keeps "
                   "vol_grid in input order, so with an unsorted t_grid _refresh_sections pairs sorted times "
                   "with unsorted vols")
def test_vector_lv_update_vol_unsorted_grid():
    lv = VectorLocalVol([1.0, 0.0], [0.3, 0.2])
    assert [s.vol for s in lv.sections] == [0.2, 0.3]  # Sorted correctly at construction
    lv.update_vol(1, 0.5)  # Index in the sorted grid: the t=1.0 section
    assert [s.vol for s in lv.sections] == [0.2, 0.5]


##################### MatrixLocalVol / InterpolatedLocalVolSection ################################
def test_lv_bymatrix_size_mismatch():
    lm = make_logm_matrix()
    with pytest.raises(ValueError, match="time grid and log-moneyness matrix"):
        MatrixLocalVol(T_GRID, lm[:3], make_vol_matrix())
    with pytest.raises(ValueError, match="time grid and vol matrix"):
        MatrixLocalVol(T_GRID, lm, make_vol_matrix()[:3])


def test_lv_bymatrix_linear_between_nodes():
    lv = make_mlv(interpolation='linear')
    assert all(s.interp_type == 'linear' for s in lv.sections)
    logm = np.array([-0.225, -0.1, 0.05, 0.225])
    np.testing.assert_allclose(lv.value(1.0, logm), lv_func_def(1.0, logm), rtol=1e-12)  # Linear in logm


def test_lv_bymatrix_between_time_pillars_uses_lower_section():
    lv = make_mlv()
    np.testing.assert_allclose(lv.value(0.75, LOGM_GRID), lv_func_def(0.5, LOGM_GRID), rtol=1e-12)


def test_interpolated_section_stores_floats_and_dumps():
    section = InterpolatedLocalVolSection(0.5, [-1, 0, 1], [1, 2, 3], interpolation='linear')
    assert section.logm_list.dtype == float and section.vol_list.dtype == float
    assert section.dump() == {'time': 0.5, 'model': 'linear', 'logm': [-1.0, 0.0, 1.0], 'vol': [1.0, 2.0, 3.0]}
    np.testing.assert_allclose(section.value(np.array([-5.0, -0.5, 0.25, 5.0])), [1.0, 1.5, 2.25, 3.0])


def test_interpolated_section_default_is_cubicspline():
    section = InterpolatedLocalVolSection(0.5, LOGM_GRID, lv_func_def(0.5, LOGM_GRID))
    assert section.interp_type == 'cubicspline'


@pytest.mark.parametrize("model", ['linear', 'cubicspline'])
def test_create_interpolated_section_roundtrip(model):
    original = InterpolatedLocalVolSection(1.0, LOGM_GRID, lv_func_def(1.0, LOGM_GRID) ** 2, interpolation=model)
    data = original.dump()
    rebuilt = create_interpolated_section(data['time'], data)
    assert rebuilt.dump() == data
    x = np.linspace(-0.4, 0.4, 17)
    np.testing.assert_allclose(rebuilt.value(x), original.value(x), rtol=1e-14)


def test_create_interpolated_section_default_model():
    section = create_interpolated_section(1.0, {'logm': [-0.1, 0.0, 0.1], 'vol': [0.25, 0.2, 0.22]})
    assert section.interp_type == 'cubicspline'


##################### ParamLocalVolSection base ###################################################
class _LinearSection(ParamLocalVolSection):
    def __init__(self, time):
        super().__init__(time, lambda t, x, p: p[0] + p[1] * np.asarray(x) * t)

    def dump_params(self):
        return {'a': self.params[0], 'b': self.params[1]}


def test_param_section_base_behaviour():
    section = _LinearSection(2.0)
    assert section.params is None and section.model is None
    assert section.check_params() == (True, 0.0)
    assert section.constraints() is None
    section.update_params(np.array([0.2, 0.1]))
    np.testing.assert_allclose(section.value(np.array([-1.0, 0.0, 1.0])), [0.0, 0.2, 0.4])
    assert section.dump() == {'time': 2.0, 'model': None, 'params': {'a': 0.2, 'b': 0.1}}


def test_interpolated_param_lv_with_generic_sections():
    lv = InterpolatedParamLocalVol([_LinearSection(t) for t in [1.0, 0.0]])
    lv.update_params(0, np.array([0.2, 0.0]))
    lv.update_params(1, np.array([0.3, 0.1]))
    np.testing.assert_array_equal(lv.params(1), [0.3, 0.1])
    assert lv.check_params(1) == (True, 0.0)
    assert lv.value(0.5, 0.0) == pytest.approx(0.2)
    assert lv.value(1.5, 1.0) == pytest.approx(0.4)


################## localvol_factory sections and data checks ########################################
def test_factory_flat_section():
    section = lvf.create_section({'time': 1.0, 'model': 'Flat', 'vol': 0.2})
    assert isinstance(section, FlatLocalVolSection)
    assert np.allclose(section.value(np.array([0.5, 1.0, 2.0])), 0.2)


def test_factory_cubicvol_section():
    section = lvf.create_section({'time': 1.0, 'model': 'cubicvol', 'params': None})
    assert type(section).__name__ == 'CubicVolSection'
    assert section.time == 1.0


@pytest.mark.parametrize("config", [{'model': 'flat', 'vol': 0.2}, {'time': 1.0, 'vol': 0.2}])
def test_factory_section_missing_time_or_model_raises(config):
    with pytest.raises(ValueError, match="Invalid section input"):
        lvf.create_section(config)


def test_factory_unknown_section_type_raises():
    with pytest.raises(ValueError, match="Unknown section type: heston"):
        lvf.create_section({'time': 1.0, 'model': 'heston'})


def test_factory_from_data_errors():
    with pytest.raises(ValueError, match="LocalVol data is None"):
        lvf.get_localvol_from_data(None)
    with pytest.raises(KeyError, match="Sections node not valid"):
        lvf.get_localvol_from_data({'name': 'ABC'})


def test_factory_from_data_inconsistent_sections_raises():
    data = {'sections': [{'time': 1.0, 'model': 'cubicvol', 'params': {'atm': 0.2}},
                         {'time': 2.0, 'model': 'vsvi', 'params': {'atm': 0.2}}]}
    with pytest.raises(RuntimeError, match="inconsistent sections"):
        lvf.get_localvol_from_data(data, new_t_grid=[1.0, 2.0])
