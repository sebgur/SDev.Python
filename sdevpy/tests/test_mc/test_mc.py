import numpy as np
import datetime as dt
import pytest
from types import SimpleNamespace
from sdevpy.montecarlo.payoffs.basic import Trade, Instrument, Variance
from sdevpy.montecarlo.payoffs.vanillas import make_vanilla_option
from sdevpy.montecarlo.payoffs.exotics import WorstOfBarrier, make_basket_option, make_asian_option
from sdevpy.utilities import book as bk
from sdevpy.montecarlo.mcpricer import (price_book, path_interp_coeffs, interp_paths, build_timegrid, McConfig,
                                        price_vanilla_surface)
from sdevpy.utilities import timegrids
from sdevpy.analytics import black
from sdevpy.montecarlo.payoffs import cashflows as cfl
from sdevpy.volatility.localvol.localvol import ConstantLocalVol
from sdevpy.pricingcontext import default_pricing_context


def test_mc():
    valdate = dt.datetime(2025, 12, 15)

    ## Create portfolio ##
    book = bk.Book()
    trades = []
    start_date = dt.datetime(2025, 11, 15)
    expiry = dt.datetime(2026, 12, 15)

    # Vanilla
    index = make_vanilla_option('ABC', 100.0, 'Call', expiry)
    cf = cfl.Cashflow(index, expiry)
    trades.append(Trade(Instrument(cashflow_legs=[[cf]])))

    # Basket option
    index = make_basket_option(['XYZ', 'KLM'], [0.5, 0.1], 100.0, 'Call', expiry)
    cf = cfl.Cashflow(index, expiry)
    trades.append(Trade(Instrument(cashflow_legs=[[cf]])))

    # Asian option
    index = make_asian_option('ABC', 100.0, 'Call', valdate, expiry, freq='5D')
    cf = cfl.Cashflow(index, expiry)
    trades.append(Trade(Instrument(cashflow_legs=[[cf]])))

    # Worst-of barrier
    index = WorstOfBarrier(['ABC', 'XYZ'], expiry, 90.0, 'Call', 35.0)
    cf = cfl.Cashflow(index, expiry)
    trades.append(Trade(Instrument(cashflow_legs=[[cf]])))

    # Variance swap
    index = Variance('ABC', start_date, expiry)
    vstrike = 14.0
    payoff = index - vstrike * vstrike
    cf = cfl.Cashflow(payoff, expiry)
    trades.append(Trade(Instrument(cashflow_legs=[[cf]])))

    # Create book
    book.add_trades(trades)

    # Create LV map for testing
    lv = ConstantLocalVol(0.20)
    lv_map = {'ABC': lv, 'KLM': lv, 'XYZ': lv}

    ## Price ##
    ctx = default_pricing_context()
    mc_price = price_book(valdate, book, ctx, scramble=False, constr_type='brownianbridge',
                          rng_type='sobol', n_paths=2000, lv_map=lv_map)
    test = mc_price['pv']
    # print(test)
    ref = np.asarray([8.91971331055, 0.0, 5.04962052174, 0.00330715322, -53.11327812897])
    assert np.allclose(test, ref, rtol=0.0, atol=1e-8)


def test_path_interpolation():
    # Discretization
    disc_times = np.asarray([0, 1, 2])
    disc_paths = np.asarray([
        [[100, 10],[110, 11],[120, 12]],
        [[100, 10],[90, 9],[80, 8]],
        [[100, 10],[150, 15],[200, 20]],
        [[100, 10],[70, 7],[60, 6]]])

    # Event dates
    event_times = np.asarray([0.0, 0.2, 1.0, 1.4, 2.0, 2.5])

    # Interpolation
    idx, w0, w1 = path_interp_coeffs(disc_times, event_times)
    test = interp_paths(disc_paths, idx, w0, w1)

    ref = np.asarray([
        [[100., 10.], [102., 10.2], [110., 11.], [114., 11.4], [120., 12.], [125.,   12.5]],
        [[100., 10.], [98., 9.8], [90., 9.], [86., 8.6], [80., 8.], [75., 7.5]],
        [[100., 10.], [110., 11.], [150., 15.], [170., 17.], [200., 20.], [225., 22.5]],
        [[100., 10.], [94., 9.4], [70., 7.], [66., 6.6], [60., 6.], [55., 5.5]]])
    assert np.allclose(test, ref, rtol=0.0, atol=1e-8)


def price_worstof(strike: float, barrier: float) -> float:
    """ PV of a single worst-of barrier call on ABC/XYZ, using the same setup as test_mc """
    valdate = dt.datetime(2025, 12, 15)
    expiry = dt.datetime(2026, 12, 15)
    index = WorstOfBarrier(['ABC', 'XYZ'], expiry, strike, 'Call', barrier)
    cf = cfl.Cashflow(index, expiry)
    book = bk.Book()
    book.add_trades([Trade(Instrument(cashflow_legs=[[cf]]))])

    lv = ConstantLocalVol(0.20)
    lv_map = {'ABC': lv, 'XYZ': lv}
    res = price_book(valdate, book, default_pricing_context(), scramble=False, constr_type='brownianbridge',
                     rng_type='sobol', n_paths=2000, lv_map=lv_map)
    return float(res['pv'][0])


def test_worstof_barrier_knocks():
    # Strike 30 against a worst-of level around 50 (XYZ spot): clearly in the money, so the barrier matters
    no_barrier = price_worstof(strike=30.0, barrier=0.0) # Barrier 0: can never be crossed
    with_barrier = price_worstof(strike=30.0, barrier=45.0) # Close to XYZ's spot: knocks on many paths
    always_knocked = price_worstof(strike=30.0, barrier=1e9) # Above every path: always knocked

    assert with_barrier < 0.7 * no_barrier
    assert always_knocked == 0.0


# ── mcpricer: grid helpers, aggregation, timers, vanilla surface ──────────────

MC_KW = dict(scramble=False, constr_type='brownianbridge', rng_type='sobol')
VALDATE = dt.datetime(2025, 12, 15)


@pytest.mark.parametrize("grid, event", [([0.0, 0.0, 1.0], 0.0), ([0.0, 1.0, 1.0], 1.5)])
def test_path_interp_coeffs_duplicate_grid_raises(grid, event):
    """ Duplicates are caught where an event's interval is degenerate: at the ends, where idx is clipped """
    with pytest.raises(ValueError, match="Duplicate dates"):
        path_interp_coeffs(grid, [event])


def test_path_interp_coeffs_interior_duplicate_not_used():
    """ searchsorted never lands an event in an interior zero-length interval: weights stay well defined """
    idx, w0, w1 = path_interp_coeffs([0.0, 0.5, 0.5, 1.0], [0.25, 0.5, 0.75])
    assert idx.tolist() == [0, 0, 2]
    np.testing.assert_allclose(w1, [0.5, 1.0, 0.5], rtol=0, atol=1e-15)
    np.testing.assert_allclose(w0 + w1, 1.0, rtol=0, atol=1e-15)


def test_build_timegrid():
    eventdates = np.array([dt.datetime(2026, 6, 15), dt.datetime(2026, 12, 15), dt.datetime(2026, 3, 15)])
    grid = build_timegrid(VALDATE, eventdates, McConfig(n_timesteps=8))
    np.testing.assert_allclose(grid, np.linspace(0.0, timegrids.model_time(VALDATE, dt.datetime(2026, 12, 15)), 9),
                               rtol=0, atol=1e-15)
    assert McConfig().n_timesteps == 50


def _call(strike, expiry=dt.datetime(2026, 12, 15)):
    return cfl.Cashflow(make_vanilla_option('ABC', strike, 'Call', expiry), expiry)


def _price(trades, **kwargs):
    book = bk.Book()
    book.add_trades(trades)
    lv_map = {'ABC': ConstantLocalVol(0.20)}
    return price_book(VALDATE, book, default_pricing_context(), n_paths=1000, lv_map=lv_map, **MC_KW, **kwargs)['pv']


def test_price_book_notional_and_legs():
    """ Trade PV = notional x sum over legs and cash flows, on the same paths """
    single = _price([Trade(Instrument(cashflow_legs=[[_call(90.0)]])),
                     Trade(Instrument(cashflow_legs=[[_call(100.0)]])),
                     Trade(Instrument(cashflow_legs=[[_call(110.0)]]))])
    multi = _price([Trade(Instrument(cashflow_legs=[[_call(90.0), _call(100.0)], [_call(110.0)]]), notional=2.5)])
    assert multi[0] == pytest.approx(2.5 * sum(single), rel=1e-12)


def test_price_book_print_timers(capsys):
    _price([Trade(Instrument(cashflow_legs=[[_call(100.0)]]))], print_timers=True)
    out = capsys.readouterr().out
    for name in ("Generate spot paths", "Interpolate to event grid", "Payoff calculation"):
        assert f"Runtime({name}):" in out


@pytest.fixture(scope="module")
def vanilla_surface():
    """ Calls, puts and straddles on the same Sobol paths (same book layout, same seed) """
    expiries = [dt.datetime(2026, 6, 15), dt.datetime(2026, 12, 15)]
    strikes = [[90.0, 100.0, 110.0], [80.0, 100.0]]
    ctx = default_pricing_context()
    lv = ConstantLocalVol(0.20)
    prices = {ot: price_vanilla_surface(VALDATE, expiries, strikes, 'ABC', lv, ctx, option_type=ot, n_paths=20000,
                                        **MC_KW) for ot in ('Call', 'Put', 'Straddle')}
    prices['Default'] = price_vanilla_surface(VALDATE, expiries, strikes, 'ABC', lv, ctx, n_paths=20000, **MC_KW)
    mkt, calib = ctx.at(VALDATE)
    fwds = calib.get_eqforwardcurve('ABC', mkt).value(expiries)
    return expiries, strikes, fwds, prices


def test_vanilla_surface_layout(vanilla_surface):
    _, strikes, _, prices = vanilla_surface
    for p in prices.values():
        assert [len(row) for row in p] == [len(row) for row in strikes]
    assert prices['Default'] == prices['Straddle']  # straddle by default


def test_vanilla_surface_same_path_identities(vanilla_surface):
    """ Same paths for every option type: straddle = call + put exactly, and call - put is the same
        (simulated forward - strike) for every strike of an expiry """
    _, strikes, _, prices = vanilla_surface
    for i, row in enumerate(strikes):
        c, p, s = (np.asarray(prices[ot][i]) for ot in ('Call', 'Put', 'Straddle'))
        np.testing.assert_allclose(s, c + p, rtol=1e-12)
        np.testing.assert_allclose(c - p + np.asarray(row), (c - p + np.asarray(row))[0], rtol=1e-12)


def test_vanilla_surface_matches_black(vanilla_surface):
    """ Flat 20% local vol: forward prices match Black on the curve forward (MC error) """
    expiries, strikes, fwds, prices = vanilla_surface
    for i, (expiry, row) in enumerate(zip(expiries, strikes, strict=True)):
        t = timegrids.model_time(VALDATE, expiry)
        ref = black.price(t, np.asarray(row), True, fwds[i], 0.20)
        np.testing.assert_allclose(prices['Call'][i], ref, rtol=0, atol=0.05)
        c, p = np.asarray(prices['Call'][i]), np.asarray(prices['Put'][i])
        assert (c - p + np.asarray(row))[0] == pytest.approx(fwds[i], abs=0.05)  # simulated forward


def test_book_add_single_trade():
    trade = SimpleNamespace(instrument='instrument')
    book = bk.Book(trade)
    assert book.trades == [trade] and book.instruments == ['instrument']
