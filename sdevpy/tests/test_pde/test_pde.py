import numpy as np
import datetime as dt
import pytest
from sdevpy.pde import forwardpde
from sdevpy.instruments.constants import OptionType
from sdevpy.utilities.tools import isequal
from sdevpy.pde.forwardpde import PdeConfig, density, calculate_densities
from sdevpy.analytics import black
from sdevpy.volatility.localvol.localvol import ConstantLocalVol


def check_forward_pde(rescale_x: bool, scheme: str='rannacher'):
    spot, r, q, atm_vol = 100.0, 0.04, 0.01, 0.20
    maturities = np.array([0.1, 0.5, 1.0, 2.5, 5.0, 10.0])

    # LV
    my_lv = ConstantLocalVol(atm_vol)

    # PDE config
    pde_config = PdeConfig(n_timesteps=50, n_meshes=250, scheme=scheme,
                           rescale_x=rescale_x, rescale_p=True, shift_forward=True)

    # Run PDE
    density_reports = calculate_densities(maturities, my_lv, pde_config)

    # Diagnostics
    reports = []
    for density_report in density_reports:
        maturity = density_report['end_time']
        x = density_report['x_grid']
        p = density_report['p_grid']

        # Check option prices
        strikes = np.linspace(0.50 * spot, 2.0 * spot, 16)
        is_call = True
        fwd = spot * np.exp((r - q) * maturity)
        cf_prices = black.price(maturity, strikes, is_call, fwd, atm_vol)
        it_prices = np.maximum(fwd - strikes, 0.0) # Intrinsic values

        s = fwd * np.exp(x)
        pde_prices = []
        for k in strikes:
            payoff = np.maximum(s - k, 0.0)
            weighted_payoff = payoff * p
            pde_prices.append(np.trapezoid(weighted_payoff, x))

        report = {'pde_prices': pde_prices - it_prices, 'cf_prices': cf_prices - it_prices}
        reports.append(report)

    return reports


def test_forward_pde():
    reports = check_forward_pde(rescale_x=True)

    # Gather values
    pde_sums, cf_sums = [], []
    for r in reports:
        pde_sums.append(r['pde_prices'].sum())
        cf_sums.append(r['cf_prices'].sum())

    # print(np.asarray(pde_sums))
    # print(np.asarray(cf_sums))
    pde_ref = np.asarray([2.70428011, 10.60023123, 21.44746433, 60.16740876, 132.39777875, 279.0919945])
    cf_ref = np.asarray([2.70369628483, 10.60016306545, 21.43931715705, 60.14359001452, 132.344239396, 279.0267305878])

    pde_ok = np.allclose(np.asarray(pde_sums), pde_ref, rtol=0.0, atol=1e-8)
    cf_ok = np.allclose(np.asarray(cf_sums), cf_ref, rtol=0.0, atol=1e-8)

    assert pde_ok and cf_ok


def test_forward_pde_no_rescale_x():
    reports = check_forward_pde(rescale_x=False)

    # Gather values
    pde_sums, cf_sums = [], []
    for r in reports:
        pde_sums.append(r['pde_prices'].sum())
        cf_sums.append(r['cf_prices'].sum())

    # print(np.asarray(pde_sums))
    # print(np.asarray(cf_sums))
    pde_ref = np.asarray([2.57291082, 10.53504277, 21.41104766, 60.07848363, 132.21978852, 278.86002338])
    cf_ref = np.asarray([2.70369628483, 10.60016306545, 21.43931715705, 60.14359001452, 132.344239396, 279.0267305878])

    pde_ok = np.allclose(np.asarray(pde_sums), pde_ref, rtol=0.0, atol=1e-8)
    cf_ok = np.allclose(np.asarray(cf_sums), cf_ref, rtol=0.0, atol=1e-8)

    assert pde_ok and cf_ok


def test_forward_pde_implicit():
    reports = check_forward_pde(rescale_x=True, scheme='implicit')
    pde_sums = [r['pde_prices'].sum() for r in reports]
    # print(np.asarray(pde_sums))
    pde_ref = np.asarray([2.70421593, 10.60144917, 21.45060693, 60.15186171, 132.28941678, 278.79925438])
    assert np.allclose(np.asarray(pde_sums), pde_ref, rtol=0.0, atol=1e-8)


def test_forward_pde_explicit():
    spot, r, q, atm_vol, maturity = 100.0, 0.04, 0.01, 0.20, 1.5

    # LV
    my_lv = ConstantLocalVol(atm_vol)

    # PDE config
    pde_config = PdeConfig(n_timesteps=100, n_meshes=25, scheme='explicit',
                           rescale_x=True, rescale_p=True)

    # Run PDE
    x, dx, p = density(maturity, my_lv, pde_config)

    # Check option prices
    strikes = np.linspace(0.50 * spot, 2.0 * spot, 16)
    fwd = spot * np.exp((r - q) * maturity)
    it_prices = np.maximum(fwd - strikes, 0.0) # Intrinsic values

    s = fwd * np.exp(x)
    pde_prices = []
    for k in strikes:
        payoff = np.maximum(s - k, 0.0)
        weighted_payoff = payoff * p
        pde_prices.append(np.trapezoid(weighted_payoff, x))

    pde_prices = pde_prices - it_prices

    # Gather values
    pde_sum = pde_prices.sum()
    # print(pde_sum)

    pde_ref = 33.54820726391229
    assert isequal(pde_sum, pde_ref, 1e-10)


def test_forward_pde_simple():
    spot, r, q, atm_vol, maturity = 100.0, 0.04, 0.01, 0.20, 1.5

    # LV
    my_lv = ConstantLocalVol(atm_vol)

    # PDE config
    pde_config = PdeConfig(n_timesteps=50, n_meshes=250, scheme='rannacher',
                           rescale_x=True, rescale_p=True)

    # Run PDE
    x, dx, p = density(maturity, my_lv, pde_config)

    # Check option prices
    strikes = np.linspace(0.50 * spot, 2.0 * spot, 16)
    is_call = True
    fwd = spot * np.exp((r - q) * maturity)
    cf_prices = black.price(maturity, strikes, is_call, fwd, atm_vol)
    it_prices = np.maximum(fwd - strikes, 0.0) # Intrinsic values

    s = fwd * np.exp(x)
    pde_prices = []
    for k in strikes:
        payoff = np.maximum(s - k, 0.0)
        weighted_payoff = payoff * p
        pde_prices.append(np.trapezoid(weighted_payoff, x))

    pde_prices = pde_prices - it_prices
    cf_prices = cf_prices - it_prices

    # Gather values
    pde_sum, cf_sum = pde_prices.sum(), cf_prices.sum()
    # print(pde_sum)
    # print(cf_sum)

    pde_ref = 33.46919919336922
    cf_ref = 33.37108539482

    pde_ok = isequal(pde_sum, pde_ref, 1e-10)
    cf_ok = isequal(cf_sum, cf_ref, 1e-10)

    assert pde_ok and cf_ok


# ---------------------------------------------------------------------------------------------------------------
# Vanilla pricing helpers: get_pde_config, vanilla_expectation, price_vanillas, price_vanilla_surface
# ---------------------------------------------------------------------------------------------------------------
VALDATE = dt.datetime(2025, 1, 1)
ATM_VOL = 0.20


class FlatDriftForward:
    """ Minimal forward curve: only value(date) is used by the PDE pricers """
    def __init__(self, valdate, spot=100.0, drift=0.03):
        self.valdate, self.spot, self.drift = valdate, spot, drift

    def value(self, date):
        return self.spot * np.exp(self.drift * (date - self.valdate).days / 365.0)


def _black_prices(t, strikes, fwd, option_type):
    call = black.price(t, strikes, True, fwd, ATM_VOL)
    put = black.price(t, strikes, False, fwd, ATM_VOL)
    return {'call': call, 'put': put, 'straddle': call + put}[option_type]


def _lognormal_grid(t, vol=ATM_VOL, n=4001, n_stdevs=10.0):
    """ Exact log-return density of a martingale lognormal forward on a fine grid """
    sd = vol * np.sqrt(t)
    x = np.linspace(-n_stdevs * sd, n_stdevs * sd, n)
    p = np.exp(-0.5 * ((x + 0.5 * sd ** 2) / sd) ** 2) / (sd * np.sqrt(2.0 * np.pi))
    return x, p


def test_get_pde_config_defaults():
    cfg = forwardpde.get_pde_config()
    assert isinstance(cfg, PdeConfig)
    assert (cfg.n_timesteps, cfg.n_meshes, cfg.scheme) == (100, 250, 'rannacher')
    assert cfg.rescale_x and cfg.rescale_p and not cfg.shift_forward


def test_get_pde_config_overrides():
    cfg = forwardpde.get_pde_config(n_timesteps=10, n_meshes=50, scheme='implicit', unrelated=1)
    assert (cfg.n_timesteps, cfg.n_meshes, cfg.scheme) == (10, 50, 'implicit')


def test_get_pde_config_passthrough():
    given = PdeConfig(n_timesteps=7)
    assert forwardpde.get_pde_config(pde_config=given, n_timesteps=99) is given


@pytest.mark.parametrize("option_type, name", [(OptionType.CALL, 'call'), (OptionType.PUT, 'put'),
                                               (OptionType.STRADDLE, 'straddle')])
def test_vanilla_expectation_matches_black(option_type, name):
    t, fwd = 1.0, 105.0
    x, p = _lognormal_grid(t)
    strikes = np.array([70.0, 95.0, 105.0, 120.0, 160.0])
    prices = forwardpde.vanilla_expectation(fwd, p, x, strikes, option_type)
    assert prices.shape == (5,)
    np.testing.assert_allclose(prices, _black_prices(t, strikes, fwd, name), rtol=0.0, atol=1e-4)


def test_vanilla_expectation_put_call_parity():
    x, p = _lognormal_grid(2.0)
    fwd, strikes = 100.0, [80.0, 100.0, 125.0]
    call = forwardpde.vanilla_expectation(fwd, p, x, strikes, OptionType.CALL)
    put = forwardpde.vanilla_expectation(fwd, p, x, strikes, OptionType.PUT)
    mass, mean = forwardpde.mass(p, x), forwardpde.expectation(np.exp(x), p, x)
    np.testing.assert_allclose(call - put, fwd * mean - np.asarray(strikes) * mass, rtol=0.0, atol=1e-10)


def test_vanilla_expectation_invalid_type():
    x, p = _lognormal_grid(1.0)
    with pytest.raises(ValueError, match="Unsupported option type"):
        forwardpde.vanilla_expectation(100.0, p, x, [100.0], 'call')  # Expects an OptionType


@pytest.mark.parametrize("days", [2, 30, 200, 400, 1000])
@pytest.mark.parametrize("option_type", ['call', 'put', 'straddle'])
def test_price_vanillas_constant_lv_matches_black(days, option_type):
    lv, fwd_curve = ConstantLocalVol(ATM_VOL), FlatDriftForward(VALDATE)
    expiry = VALDATE + dt.timedelta(days=days)
    fwd = fwd_curve.value(expiry)
    strikes = fwd * np.array([0.7, 0.9, 1.0, 1.1, 1.5])
    prices = forwardpde.price_vanillas(VALDATE, expiry, strikes, fwd_curve, lv, option_type=option_type)
    assert isinstance(prices, np.ndarray) and prices.shape == (5,)
    np.testing.assert_allclose(prices, _black_prices(days / 365.0, strikes, fwd, option_type),
                               rtol=0.0, atol=5e-4 * fwd)


def test_price_vanillas_default_is_straddle():
    lv, fwd_curve = ConstantLocalVol(ATM_VOL), FlatDriftForward(VALDATE)
    expiry = VALDATE + dt.timedelta(days=200)
    strikes = [90.0, 100.0, 110.0]
    straddle = forwardpde.price_vanillas(VALDATE, expiry, strikes, fwd_curve, lv)
    call = forwardpde.price_vanillas(VALDATE, expiry, strikes, fwd_curve, lv, option_type='Call')
    put = forwardpde.price_vanillas(VALDATE, expiry, strikes, fwd_curve, lv, option_type='PUT')
    np.testing.assert_allclose(straddle, call + put, rtol=1e-12)


def test_price_vanillas_uses_pde_config():
    lv, fwd_curve = ConstantLocalVol(ATM_VOL), FlatDriftForward(VALDATE)
    expiry = VALDATE + dt.timedelta(days=200)
    default = forwardpde.price_vanillas(VALDATE, expiry, [100.0], fwd_curve, lv)
    coarse = forwardpde.price_vanillas(VALDATE, expiry, [100.0], fwd_curve, lv, n_meshes=20, n_timesteps=5)
    same = forwardpde.price_vanillas(VALDATE, expiry, [100.0], fwd_curve, lv,
                                     pde_config=forwardpde.get_pde_config())
    assert not np.allclose(default, coarse, rtol=0.0, atol=1e-8)
    np.testing.assert_array_equal(default, same)


def test_price_vanillas_too_short_expiry():
    lv, fwd_curve = ConstantLocalVol(ATM_VOL), FlatDriftForward(VALDATE)
    with pytest.raises(ValueError, match="not supported before 1D"):
        forwardpde.price_vanillas(VALDATE, VALDATE, [100.0], fwd_curve, lv)


def test_price_vanilla_surface_constant_lv_matches_black():
    lv, fwd_curve = ConstantLocalVol(ATM_VOL), FlatDriftForward(VALDATE)
    expiries = [VALDATE + dt.timedelta(days=d) for d in (30, 200, 400, 1000)]
    fwds = [fwd_curve.value(e) for e in expiries]
    strikes = [[f * m for m in (0.8, 1.0, 1.2)] for f in fwds]
    strikes[1] = strikes[1][:2]  # Number of strikes may vary per expiry
    prices = forwardpde.price_vanilla_surface(VALDATE, expiries, strikes, fwd_curve, lv, option_type='call')
    assert len(prices) == 4
    for e, f, k, pr in zip(expiries, fwds, strikes, prices, strict=True):
        assert pr.shape == (len(k),)
        t = (e - VALDATE).days / 365.0
        np.testing.assert_allclose(pr, _black_prices(t, np.asarray(k), f, 'call'), rtol=0.0, atol=5e-4 * f)


def test_price_vanilla_surface_first_expiry_matches_price_vanillas():
    # Below 3m both build the same single-step grid, so the first expiry is identical
    lv, fwd_curve = ConstantLocalVol(ATM_VOL), FlatDriftForward(VALDATE)
    expiries = [VALDATE + dt.timedelta(days=d) for d in (30, 200)]
    strikes = [[95.0, 100.0, 105.0], [100.0]]
    surface = forwardpde.price_vanilla_surface(VALDATE, expiries, strikes, fwd_curve, lv)
    single = forwardpde.price_vanillas(VALDATE, expiries[0], strikes[0], fwd_curve, lv)
    np.testing.assert_allclose(surface[0], single, rtol=1e-12)


def test_price_vanilla_surface_too_short_expiry():
    lv, fwd_curve = ConstantLocalVol(ATM_VOL), FlatDriftForward(VALDATE)
    expiries = [VALDATE + dt.timedelta(days=30), VALDATE]
    with pytest.raises(ValueError, match="not supported before 1D"):
        forwardpde.price_vanilla_surface(VALDATE, expiries, [[100.0], [100.0]], fwd_curve, lv)


def test_price_vanilla_surface_inconsistent_times(monkeypatch):
    lv, fwd_curve = ConstantLocalVol(ATM_VOL), FlatDriftForward(VALDATE)
    expiries = [VALDATE + dt.timedelta(days=30)]
    real = forwardpde.calculate_densities

    def shifted(*args, **kwargs):
        reports = real(*args, **kwargs)
        reports[0]['end_time'] += 0.01
        return reports

    monkeypatch.setattr(forwardpde, "calculate_densities", shifted)
    with pytest.raises(ValueError, match="Inconsistent times"):
        forwardpde.price_vanilla_surface(VALDATE, expiries, [[100.0]], fwd_curve, lv)


@pytest.mark.parametrize("sparse_grid, match", [([], "Invalid step grid"), ([0.25], "last point not matching")])
def test_price_vanillas_invalid_sparse_grid(monkeypatch, sparse_grid, match):
    monkeypatch.setattr(forwardpde.timegrids, "build_sparse_timegrid", lambda t: sparse_grid)
    with pytest.raises(ValueError, match=match):
        forwardpde.price_vanillas(VALDATE, VALDATE + dt.timedelta(days=200), [100.0],
                                  FlatDriftForward(VALDATE), ConstantLocalVol(ATM_VOL))


def test_price_vanillas_inconsistent_density_time(monkeypatch):
    real = forwardpde.calculate_densities

    def shifted(*args, **kwargs):
        reports = real(*args, **kwargs)
        reports[-1]['end_time'] += 0.01
        return reports

    monkeypatch.setattr(forwardpde, "calculate_densities", shifted)
    with pytest.raises(ValueError, match="Unexpected time for final density"):
        forwardpde.price_vanillas(VALDATE, VALDATE + dt.timedelta(days=200), [100.0],
                                  FlatDriftForward(VALDATE), ConstantLocalVol(ATM_VOL))


@pytest.mark.xfail(strict=True, reason="price_vanilla_surface does not check that expiries are increasing: "
                   "calculate_densities then rolls the density backwards in time and returns wrong prices "
                   "without raising")
def test_price_vanilla_surface_unsorted_expiries():
    lv, fwd_curve = ConstantLocalVol(ATM_VOL), FlatDriftForward(VALDATE)
    expiries = [VALDATE + dt.timedelta(days=d) for d in (30, 200, 400)]
    strikes = [[fwd_curve.value(e)] for e in expiries]
    ordered = forwardpde.price_vanilla_surface(VALDATE, expiries, strikes, fwd_curve, lv)
    try:
        reverse = forwardpde.price_vanilla_surface(VALDATE, expiries[::-1], strikes[::-1], fwd_curve, lv)
    except ValueError:
        return  # Rejecting unsorted expiries is an acceptable fix
    np.testing.assert_allclose(np.concatenate(reverse[::-1]), np.concatenate(ordered), rtol=1e-3)
