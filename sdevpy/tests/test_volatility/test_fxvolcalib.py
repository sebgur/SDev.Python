""" Tests for sdevpy.volatility.fx.fxvolcalib (FxVolCalibrator), on the USDJPY test data of 15-Dec-2025 """
import datetime as dt
import json
import numpy as np
import pytest
from concurrent.futures import ThreadPoolExecutor
from scipy.stats import norm
from sdevpy.utilities import dates as dts
from sdevpy.utilities import jsonmanager as jsm
from sdevpy.conventions.fxconventions import fx_market_yearfraction
from sdevpy.pricingcontext import default_market_repository, default_calibration_repository
from sdevpy.volatility.fx import fxvolcalib
from sdevpy.volatility.fx.fxvolcalib import FxVolCalibrator
from sdevpy.volatility.fx.fxstrangle import wingvols_from_butterfly
from sdevpy.volatility.fx.fxvannavolga import VannaVolgaSmile
from sdevpy.volatility.fx.fxdeltastrike import strike_from_delta
from sdevpy.volatility.fx import fxcalibbatch


PAIR = 'USDJPY'
VALDATE = dt.datetime(2025, 12, 15)
TENORS = ['1W', '2W', '3W', '1M', '2M', '3M', '4M', '6M', '9M', '1Y', '18M', '2Y']
FULL_GRID = [0.01, 0.05, 0.10, 0.25, 0.50, 0.75, 0.90, 0.95, 0.99]  # default extra deltas (0.05, 0.01)
QUOTED_GRID = [0.10, 0.25, 0.50, 0.75, 0.90]


# ---------------------------------------------------------------------------------------------------------------
# Helpers and fixtures
# ---------------------------------------------------------------------------------------------------------------
def make_calibrator(**kwargs) -> FxVolCalibrator:
    return FxVolCalibrator(PAIR, default_market_repository(), default_calibration_repository(), **kwargs)


def gk_delta(fwd, k, vol, t, is_call, disc, prem_adj) -> float:
    """ Independent Garman-Kohlhagen delta (spot delta if disc = df_f, forward delta if disc = 1) """
    d1 = (np.log(fwd / k) + 0.5 * vol ** 2 * t) / (vol * np.sqrt(t))
    d2 = d1 - vol * np.sqrt(t)
    phi = 1.0 if is_call else -1.0
    raw = phi * (k / fwd) * norm.cdf(phi * d2) if prem_adj else phi * norm.cdf(phi * d1)
    return disc * raw


@pytest.fixture(scope="module")
def calibrated():
    """ Calibrator with default settings, calibrated once for the module. Read-only. """
    cal = make_calibrator()
    cal.calibrate(VALDATE)
    return cal


@pytest.fixture(scope="module")
def report(calibrated):
    return calibrated.report


def tenor_inputs(cal: FxVolCalibrator, tenor_report: dict):
    """ Discount factors, spot-delta flag and year fraction for a tenor report """
    settlement, expiry = tenor_report['settlement'], tenor_report['expiry']
    df_f, df_d = cal.forcurve.discount(settlement), cal.domcurve.discount(settlement)
    spot_delta = expiry <= cal.spot_delta_cutoff_date
    t = fx_market_yearfraction(cal.date, expiry)
    return df_f, df_d, spot_delta, t


# ---------------------------------------------------------------------------------------------------------------
# Construction and conventions
# ---------------------------------------------------------------------------------------------------------------
def test_conventions_usdjpy():
    cal = FxVolCalibrator('USDJPY', None, None)  # conventions only, repositories not touched
    assert (cal.forccy, cal.domccy) == ('USD', 'JPY')
    assert cal.prem_adj is True
    assert cal.extra_deltas == (0.05, 0.01)
    assert cal.tail_method == 'exact'
    assert cal.report is None and cal.date is None


def test_conventions_eurusd_not_premium_adjusted():
    cal = FxVolCalibrator('EURUSD', None, None)
    assert (cal.forccy, cal.domccy) == ('EUR', 'USD')
    assert cal.prem_adj is False


def test_non_conventional_pair_raises():
    with pytest.raises(ValueError, match="not in conventional order"):
        FxVolCalibrator('JPYUSD', None, None)


@pytest.mark.parametrize("extra, expected", [(None, ()), ((), ()), ([0.05], (0.05,)), ((0.02, 0.01), (0.02, 0.01))])
def test_extra_deltas_normalised_to_tuple(extra, expected):
    assert FxVolCalibrator(PAIR, None, None, extra_deltas=extra).extra_deltas == expected


# ---------------------------------------------------------------------------------------------------------------
# Calibration report
# ---------------------------------------------------------------------------------------------------------------
def test_report_structure(calibrated, report):
    assert set(report) == {'pair', 'date', 'spot_delta_cutoff', 'tenor_reports'}
    assert report['pair'] == PAIR
    assert report['date'] == VALDATE
    assert report['spot_delta_cutoff'] == '1Y'
    assert [str(r['tenor']) for r in report['tenor_reports']] == TENORS
    assert calibrated.report is report
    for r in report['tenor_reports']:
        assert set(r) == {'tenor', 'expiry', 'settlement', 'fwd', 'label_deltas', 'strikes', 'vols'}


def test_market_data_fetched(calibrated):
    assert calibrated.spot == pytest.approx(150.0)
    assert calibrated.market_strangle_quote is False
    assert calibrated.spot_delta_cutoff == '1Y'
    assert calibrated.spot_delta_cutoff_date > VALDATE + dt.timedelta(days=365)


def test_dates_ordered(report):
    expiries = [r['expiry'] for r in report['tenor_reports']]
    assert all(VALDATE < r['expiry'] < r['settlement'] for r in report['tenor_reports'])
    assert all(np.diff([e.toordinal() for e in expiries]) > 0)


@pytest.mark.parametrize("tenor_idx", range(len(TENORS)))
def test_tenor_grid_ordered_and_finite(report, tenor_idx):
    r = report['tenor_reports'][tenor_idx]
    np.testing.assert_allclose(r['label_deltas'], FULL_GRID, atol=1e-12)
    assert np.all(np.diff(r['strikes']) > 0)
    assert np.all(np.isfinite(r['vols'])) and np.all(np.asarray(r['vols']) > 0)


@pytest.mark.parametrize("tenor_idx", range(len(TENORS)))
def test_forward(calibrated, report, tenor_idx):
    r = report['tenor_reports'][tenor_idx]
    df_f, df_d, _, _ = tenor_inputs(calibrated, r)
    assert r['fwd'] == pytest.approx(calibrated.spot * df_f / df_d, rel=1e-14)


@pytest.mark.parametrize("tenor_idx", range(len(TENORS)))
def test_atm_point(calibrated, report, tenor_idx):
    """ ATM at label 0.5: quoted ATM vol, delta-neutral premium-adjusted strike F exp(-sigma^2 T / 2) """
    r = report['tenor_reports'][tenor_idx]
    _, _, _, t = tenor_inputs(calibrated, r)
    atm_vol = calibrated.vol_data.atm_vols[tenor_idx]
    i_atm = FULL_GRID.index(0.50)
    assert r['vols'][i_atm] == pytest.approx(atm_vol)
    assert r['strikes'][i_atm] == pytest.approx(r['fwd'] * np.exp(-0.5 * atm_vol ** 2 * t), rel=1e-12)


@pytest.mark.parametrize("tenor_idx", range(len(TENORS)))
def test_quoted_wing_vols_from_butterfly(calibrated, report, tenor_idx):
    r = report['tenor_reports'][tenor_idx]
    vd = calibrated.vol_data
    atm_vol = vd.atm_vols[tenor_idx]
    for delta, rr, bf in zip(vd.deltas[tenor_idx], vd.rr[tenor_idx], vd.bf[tenor_idx], strict=True):
        vol_p, vol_c = wingvols_from_butterfly(atm_vol, rr, bf)
        assert r['vols'][FULL_GRID.index(round(delta, 2))] == pytest.approx(vol_p)
        assert r['vols'][FULL_GRID.index(round(1.0 - delta, 2))] == pytest.approx(vol_c)


@pytest.mark.parametrize("tenor_idx", range(len(TENORS)))
def test_strikes_reproduce_deltas(calibrated, report, tenor_idx):
    """ Every non-ATM point (quoted and tail) sits at its delta, under the pair's convention: premium-adjusted,
        spot delta up to the cutoff, forward delta beyond. Checked with an independent delta formula. """
    r = report['tenor_reports'][tenor_idx]
    df_f, _, spot_delta, t = tenor_inputs(calibrated, r)
    disc = df_f if spot_delta else 1.0
    for label, k, vol in zip(r['label_deltas'], r['strikes'], r['vols'], strict=True):
        if np.isclose(label, 0.5):
            continue
        is_call = label > 0.5
        target = 1.0 - label if is_call else -label
        delta = gk_delta(r['fwd'], k, vol, t, is_call, disc, prem_adj=True)
        assert delta == pytest.approx(target, abs=1e-6), f"{r['tenor']} label {label}"


def test_spot_delta_cutoff_split(calibrated, report):
    flags = [tenor_inputs(calibrated, r)[2] for r in report['tenor_reports']]
    assert flags == [True] * 10 + [False] * 2  # up to 1Y spot delta, 18M and 2Y forward delta


def test_long_tenor_not_spot_delta(calibrated, report):
    """ Beyond the cutoff the strikes are forward-delta strikes, so they do NOT match the spot-delta convention """
    r = report['tenor_reports'][-1]
    df_f, _, _, t = tenor_inputs(calibrated, r)
    i_25p = FULL_GRID.index(0.25)
    spot_d = gk_delta(r['fwd'], r['strikes'][i_25p], r['vols'][i_25p], t, False, df_f, True)
    assert abs(spot_d + 0.25) > 1e-3


@pytest.mark.parametrize("tenor_idx", [0, 5, 11])
def test_tail_points_on_vanna_volga_smile(calibrated, report, tenor_idx):
    """ Tail (extra delta) vols are read off the VV smile built on ATM and the outermost quoted pillars """
    r = report['tenor_reports'][tenor_idx]
    df_f, df_d, spot_delta, _ = tenor_inputs(calibrated, r)
    i_p, i_atm, i_c = FULL_GRID.index(0.10), FULL_GRID.index(0.50), FULL_GRID.index(0.90)
    k, v = r['strikes'], r['vols']
    smile = VannaVolgaSmile(valdate=VALDATE, expiry_dt=r['expiry'], fwd=r['fwd'], k_put=k[i_p], k_atm=k[i_atm],
                            k_call=k[i_c], vol_put=v[i_p], atm_vol=v[i_atm], vol_call=v[i_c],
                            extrapolation='none', spot=calibrated.spot, df_f=df_f, df_d=df_d,
                            prem_adjusted=True, spot_delta=spot_delta)
    for label in (0.01, 0.05, 0.95, 0.99):
        i = FULL_GRID.index(label)
        assert float(smile.vol(k[i], 'exact')) == pytest.approx(v[i], abs=1e-9)


def test_regression_1w_2y(report):
    """ Snapshot: detects any change in the calibrated 1W and 2Y smiles """
    ref = {
        '1W': ([143.6501253046, 145.4010943702, 146.4810795266, 148.4062483847, 150.0533454049, 151.4009631469,
                152.4781339, 153.0733505381, 154.099560536],
               [0.120033377744, 0.122775205384, 0.12067, 0.1053, 0.092, 0.0834, 0.07897, 0.076581505827,
                0.072423176761]),
        '2Y': ([102.3161684183, 115.1976023078, 122.8239447244, 135.3699093365, 148.3774977349, 164.5692150057,
                178.1068909912, 186.6026780279, 203.6510741797],
               [0.119069072572, 0.116413972092, 0.1129, 0.1075, 0.1, 0.0975, 0.0929, 0.091926356894,
                0.091177916361]),
    }
    by_tenor = {str(r['tenor']): r for r in report['tenor_reports']}
    for tenor, (strikes, vols) in ref.items():
        np.testing.assert_allclose(by_tenor[tenor]['strikes'], strikes, rtol=1e-9)
        np.testing.assert_allclose(by_tenor[tenor]['vols'], vols, rtol=1e-9)
    assert by_tenor['1W']['fwd'] == pytest.approx(150.06900439126096, rel=1e-12)
    assert by_tenor['2Y']['fwd'] == pytest.approx(149.87282242710359, rel=1e-12)


def test_calibrate_is_repeatable(report):
    again = make_calibrator().calibrate(VALDATE)
    for r1, r2 in zip(report['tenor_reports'], again['tenor_reports'], strict=True):
        np.testing.assert_allclose(r1['strikes'], r2['strikes'], rtol=0, atol=0)
        np.testing.assert_allclose(r1['vols'], r2['vols'], rtol=0, atol=0)


# ---------------------------------------------------------------------------------------------------------------
# Extra (tail) deltas and tail method
# ---------------------------------------------------------------------------------------------------------------
def test_no_extra_deltas(report):
    rep = make_calibrator(extra_deltas=None).calibrate(VALDATE)
    for r, ref in zip(rep['tenor_reports'], report['tenor_reports'], strict=True):
        np.testing.assert_allclose(r['label_deltas'], QUOTED_GRID, atol=1e-12)
        idx = [FULL_GRID.index(d) for d in QUOTED_GRID]
        np.testing.assert_allclose(r['strikes'], [ref['strikes'][i] for i in idx], rtol=1e-12)
        np.testing.assert_allclose(r['vols'], [ref['vols'][i] for i in idx], rtol=1e-12)


def test_extra_delta_already_quoted_not_duplicated(report):
    rep = make_calibrator(extra_deltas=(0.10, 0.05)).calibrate(VALDATE)
    for r, ref in zip(rep['tenor_reports'], report['tenor_reports'], strict=True):
        np.testing.assert_allclose(r['label_deltas'], [0.05, 0.10, 0.25, 0.50, 0.75, 0.90, 0.95], atol=1e-12)
        idx = [FULL_GRID.index(d) for d in (0.05, 0.10, 0.25, 0.50, 0.75, 0.90, 0.95)]
        np.testing.assert_allclose(r['vols'], [ref['vols'][i] for i in idx], rtol=1e-10)


def test_extra_delta_inside_quoted_range(calibrated):
    """ An extra delta between ATM and the outermost quote (seeded at ATM) also lands on its delta """
    cal = make_calibrator(extra_deltas=(0.40,))
    rep = cal.calibrate(VALDATE)
    r = rep['tenor_reports'][3]
    np.testing.assert_allclose(r['label_deltas'], [0.10, 0.25, 0.40, 0.50, 0.60, 0.75, 0.90], atol=1e-12)
    df_f, _, _, t = tenor_inputs(cal, r)
    assert gk_delta(r['fwd'], r['strikes'][2], r['vols'][2], t, False, df_f, True) == pytest.approx(-0.40, abs=1e-6)
    assert gk_delta(r['fwd'], r['strikes'][4], r['vols'][4], t, True, df_f, True) == pytest.approx(0.40, abs=1e-6)


def test_tail_method_first_order(report):
    rep = make_calibrator(tail_method='first_order').calibrate(VALDATE)
    r, ref = rep['tenor_reports'][-1], report['tenor_reports'][-1]
    quoted = [FULL_GRID.index(d) for d in QUOTED_GRID]
    tails = [FULL_GRID.index(d) for d in (0.01, 0.05, 0.95, 0.99)]
    np.testing.assert_allclose([r['vols'][i] for i in quoted], [ref['vols'][i] for i in quoted], rtol=1e-12)
    assert not np.allclose([r['vols'][i] for i in tails], [ref['vols'][i] for i in tails], rtol=1e-6)


def test_invalid_tail_method_raises():
    with pytest.raises(ValueError, match="method must be"):
        make_calibrator(tail_method='bogus').calibrate(VALDATE)


# ---------------------------------------------------------------------------------------------------------------
# Market strangle quotes
# ---------------------------------------------------------------------------------------------------------------
def test_market_strangle_path_used(monkeypatch):
    calls = []

    def spy(valdate, expiry, spot, df_f, df_d, atm_vol, rr, bf, delta, prem_adjusted, spot_delta):
        calls.append(dict(delta=delta, prem_adjusted=prem_adjusted, spot_delta=spot_delta))
        return wingvols_from_butterfly(atm_vol, rr, bf)

    monkeypatch.setattr(fxvolcalib, 'wingvols_from_market_strangle_vv', spy)
    cal = make_calibrator(extra_deltas=None)
    cal._fetch_market_data(VALDATE)
    cal.market_strangle_quote = True
    cal.calibrate_tenor(0)
    assert [c['delta'] for c in calls] == list(cal.vol_data.deltas[0])
    assert all(c['prem_adjusted'] is True and c['spot_delta'] for c in calls)


def test_market_strangle_changes_wings_not_atm():
    cal = make_calibrator(extra_deltas=None)
    cal._fetch_market_data(VALDATE)
    bf_report = cal.calibrate_tenor(3)
    cal.market_strangle_quote = True
    ms_report = cal.calibrate_tenor(3)
    i_atm = QUOTED_GRID.index(0.50)
    assert ms_report['vols'][i_atm] == pytest.approx(bf_report['vols'][i_atm])
    assert ms_report['strikes'][i_atm] == pytest.approx(bf_report['strikes'][i_atm])
    assert not np.allclose(ms_report['vols'], bf_report['vols'], rtol=1e-8)


# ---------------------------------------------------------------------------------------------------------------
# Dump
# ---------------------------------------------------------------------------------------------------------------
def test_dump_data_formats_dates(report, calibrated):
    data = calibrated.dump_data()
    assert data['date'] == VALDATE.strftime(dts.DATETIME_FILE_FORMAT)
    for d, r in zip(data['tenor_reports'], report['tenor_reports'], strict=True):
        assert d['expiry'] == r['expiry'].strftime(dts.DATETIME_FILE_FORMAT)
        assert d['settlement'] == r['settlement'].strftime(dts.DATETIME_FILE_FORMAT)
        assert d['strikes'] == r['strikes'] and d['vols'] == r['vols']
    json.dumps(data, default=str)  # serialisable


def test_dump_data_leaves_report_unchanged(calibrated):
    calibrated.dump_data()
    assert isinstance(calibrated.report['date'], dt.datetime)
    assert all(isinstance(r['expiry'], dt.datetime) for r in calibrated.report['tenor_reports'])


def test_dump_roundtrip(calibrated, tmp_path):
    file = tmp_path / "usdjpy.json"
    calibrated.dump(file)
    loaded = jsm.deserialize(file)
    expected = calibrated.dump_data()
    assert loaded['date'] == expected['date'] and loaded['pair'] == PAIR
    for d, e in zip(loaded['tenor_reports'], expected['tenor_reports'], strict=True):
        assert d['expiry'] == e['expiry'] and d['tenor'] == str(e['tenor'])
        np.testing.assert_allclose(d['strikes'], e['strikes'], rtol=1e-15)
        np.testing.assert_allclose(d['vols'], e['vols'], rtol=1e-15)


# ---------------------------------------------------------------------------------------------------------------
# Private helpers
# ---------------------------------------------------------------------------------------------------------------
def test_solve_strike_matches_strike_from_delta(calibrated, report):
    r = report['tenor_reports'][4]
    df_f, df_d, spot_delta, _ = tenor_inputs(calibrated, r)
    k = calibrated._solve_strike(r['expiry'], df_f, df_d, 0.1, -0.25, 'P', spot_delta, '2M')
    ref = strike_from_delta(VALDATE, r['expiry'], calibrated.spot, df_f, df_d, 0.1, -0.25, 'P', True, spot_delta)
    assert k == pytest.approx(float(ref.k), rel=1e-14)


def test_solve_strike_unreachable_delta_raises(calibrated, report):
    """ Premium-adjusted call delta is capped: asking above the cap must raise, not return NaN """
    expiry = report['tenor_reports'][-1]['expiry']
    with pytest.raises(ValueError, match=r"2Y: no strike matches delta \+0\.9500 \(C\).*max achievable"):
        calibrated._solve_strike(expiry, 1.0, 1.0, 0.5, 0.95, 'C', False, '2Y')


class _FlatSmile:
    def __init__(self, vol):
        self.v = vol

    def vol(self, k, method='exact'):
        return self.v


class _NanSmile:
    def vol(self, k, method='exact'):
        return np.nan


class _OscillatingSmile:
    def __init__(self):
        self.n = 0

    def vol(self, k, method='exact'):
        self.n += 1
        return 0.20 if self.n % 2 else 0.10  # never settles (seeded at 0.10)


def test_vol_at_delta_flat_smile(calibrated, report):
    r = report['tenor_reports'][3]
    df_f, df_d, spot_delta, t = tenor_inputs(calibrated, r)
    vol, k = calibrated._vol_at_delta(_FlatSmile(0.11), r['expiry'], df_f, df_d, 0.05, False, 0.20, spot_delta)
    assert vol == pytest.approx(0.11)
    assert gk_delta(r['fwd'], k, vol, t, False, df_f, True) == pytest.approx(-0.05, abs=1e-6)


def test_vol_at_delta_non_finite_smile_raises(calibrated, report):
    r = report['tenor_reports'][3]
    df_f, df_d, spot_delta, _ = tenor_inputs(calibrated, r)
    with pytest.raises(ValueError, match="not arbitrage-free"):
        calibrated._vol_at_delta(_NanSmile(), r['expiry'], df_f, df_d, 0.05, True, 0.1, spot_delta)


def test_vol_at_delta_no_convergence_raises(calibrated, report):
    r = report['tenor_reports'][3]
    df_f, df_d, spot_delta, _ = tenor_inputs(calibrated, r)
    with pytest.raises(RuntimeError, match="did not converge"):
        calibrated._vol_at_delta(_OscillatingSmile(), r['expiry'], df_f, df_d, 0.05, False, 0.1, spot_delta,
                                 max_iter=10)


def test_vol_at_delta_unreachable_call_delta_raises(calibrated, report):
    r = report['tenor_reports'][-1]
    df_f, df_d, _, _ = tenor_inputs(calibrated, r)
    with pytest.raises(ValueError, match="No valid strike"):
        calibrated._vol_at_delta(_FlatSmile(0.5), r['expiry'], df_f, df_d, 0.95, True, 0.5, False)


# ---------------------------------------------------------------------------------------------------------------
# Batch calibration (fxcalibbatch)
# ---------------------------------------------------------------------------------------------------------------
@pytest.fixture
def thread_pool(monkeypatch):
    """ Run the batch in threads: same code path, no process spawn cost, and coverage sees the workers """
    monkeypatch.setattr(fxcalibbatch, "ProcessPoolExecutor", ThreadPoolExecutor)


def test_calibrate_one_matches_calibrator(report):
    out = fxcalibbatch._calibrate_one(PAIR, VALDATE, default_market_repository, default_calibration_repository)
    assert json.dumps(out, default=str) == json.dumps(report, default=str)


def test_calibrate_batch_all_combinations(thread_pool, report):
    """ Every (pair, date) gets an entry; failures (non-conventional pair, date without quotes) give None """
    bad_date = dt.datetime(2025, 12, 16)
    res = fxcalibbatch.calibrate_batch([PAIR, 'JPYUSD'], [VALDATE, bad_date], default_market_repository,
                                       default_calibration_repository, max_workers=2)
    assert set(res) == {(p, d) for p in (PAIR, 'JPYUSD') for d in (VALDATE, bad_date)}
    assert json.dumps(res[(PAIR, VALDATE)], default=str) == json.dumps(report, default=str)
    assert res[(PAIR, bad_date)] is None
    assert res[('JPYUSD', VALDATE)] is None and res[('JPYUSD', bad_date)] is None


def test_calibrate_batch_logs_failures(thread_pool, caplog):
    with caplog.at_level("ERROR", logger=fxcalibbatch.__name__):
        res = fxcalibbatch.calibrate_batch(['JPYUSD'], [VALDATE], default_market_repository,
                                           default_calibration_repository)
    assert res == {('JPYUSD', VALDATE): None}
    assert "Calibration failed for JPYUSD" in caplog.text and "not in conventional order" in caplog.text


def test_calibrate_batch_default_workers(monkeypatch):
    """ max_workers defaults to os.cpu_count(); empty task list returns an empty dict """
    seen = {}

    class _Pool(ThreadPoolExecutor):
        def __init__(self, max_workers=None):
            seen['max_workers'] = max_workers
            super().__init__(max_workers=max_workers)

    monkeypatch.setattr(fxcalibbatch, "ProcessPoolExecutor", _Pool)
    monkeypatch.setattr(fxcalibbatch.os, "cpu_count", lambda: 3)
    assert fxcalibbatch.calibrate_batch([], [VALDATE], default_market_repository, default_calibration_repository) == {}
    assert seen['max_workers'] == 3


def test_calibrate_batch_in_processes(report):
    """ Real process pool: factories, worker function, report and worker exceptions all cross the process boundary """
    bad_date = dt.datetime(2025, 12, 16)
    res = fxcalibbatch.calibrate_batch([PAIR], [VALDATE, bad_date], default_market_repository,
                                       default_calibration_repository, max_workers=2)
    assert set(res) == {(PAIR, VALDATE), (PAIR, bad_date)}
    assert json.dumps(res[(PAIR, VALDATE)], default=str) == json.dumps(report, default=str)
    assert res[(PAIR, bad_date)] is None
