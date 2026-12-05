import datetime as dt
import numpy as np
import dataclasses
import pytest
from sdevpy.utilities import schedules as sch
from sdevpy.utilities import timegrids
from sdevpy.utilities.calendars import BDC
from sdevpy.utilities.daycounts import DayCount
from sdevpy.rates import bonds
from sdevpy.utilities.schedules import make_bond_scheduler, LegConvention, BondConvention, YieldType
from sdevpy.rates.bonds import (bond_flows, dirty_from_curve, flatten, dirty_prices,
    yields_from_dirty, dirty_from_yields, dv01s, dirty_from_yield, par_coupon, convert_yield,
    par_yield, g_spread)
from sdevpy.rates.bondquotes import bill_flows
from sdevpy.calibration.rates import yieldcurve as ycrv
from sdevpy.conventions.bondconventions import UST, GILT, JGB, BUND, BTP, ACGB, CAN


COMPOUND = dataclasses.replace(UST, simple_final_period=False)
VALDATEOLD = dt.datetime(2025, 12, 15)
SETTLE = dt.date(2025, 12, 16)
CORP = BondConvention(LegConvention('1Y', DayCount.D30_360, 'USD', bdc=BDC.F, adjust_accrual=False))
VALDATE = dt.datetime(2026, 10, 26)
BOND = sch.make_bond_scheduler(dt.date(2026, 2, 15), dt.date(2036, 2, 15), UST)
COUPON = 0.04


def final_period_note(conv=UST):
    """ 4.25% 15-Feb-2026 on 16-Dec-2025: only the last coupon left, 61 of the 184 days of the period to run """
    return bonds.bond_flows(sch.make_bond_scheduler(dt.date(2023, 2, 15), dt.date(2026, 2, 15), conv), SETTLE, VALDATE)


def test_treasury_formula():
    """ Dirty price = (100 + C/2) / (1 + (r/s) y/2), r = days to maturity, s = days in the period """
    bf = final_period_note()
    assert bf.simple_flows.tolist() == [True]
    assert bonds.dirty_from_yield(bf, 0.0425, 0.04) == pytest.approx(102.125 / (1 + 0.02 * 61 / 184), abs=1e-12)
    compound = final_period_note(COMPOUND)
    assert not compound.simple_flows.any()
    assert bonds.dirty_from_yield(compound, 0.0425, 0.04) == pytest.approx(102.125 * 1.02 ** (-61 / 184), abs=1e-12)


def gov_df(t):
    return np.exp(-(0.036 + 0.012 * (1 - np.exp(-t / 4))) * t)


def test_convert_yield():
    assert convert_yield(0.04, 1, 2) == pytest.approx(2 * (np.sqrt(1.04) - 1), abs=1e-15)
    assert convert_yield(convert_yield(0.05, 2, 12), 12, 2) == pytest.approx(0.05, abs=1e-15)
    assert convert_yield(0.05, 2, 2) == 0.05


def test_flows_on_coupon_date():
    # Coupon paid on the settlement date goes to the seller: nothing accrued, next coupon a full period away
    bf = bonds.bond_flows(BOND, dt.date(2026, 8, 15))
    assert len(bf.payment) == 19
    assert bf.accrued_fraction == 0.0
    assert np.allclose(bf.periods, np.arange(1, 20), rtol=0, atol=1e-12)
    assert abs(bonds.dirty_from_yield(bf, COUPON, COUPON) - 100.0) < 1e-10  # yield = coupon -> par


def test_accrued_interest():
    bf = bonds.bond_flows(BOND, dt.date(2026, 5, 15))  # 89 of 181 days since 15-Feb
    assert abs(bonds.accrued_interest(bf, COUPON) - 100 * COUPON * 0.5 * 89 / 181) < 1e-12
    assert abs(bf.periods[0] - 92 / 181) < 1e-12


def test_cashflows():
    bf = bonds.bond_flows(BOND, dt.date(2026, 5, 15))
    cf = bonds.cashflows(bf, COUPON)
    assert np.allclose(cf[:-1], 2.0, rtol=0, atol=1e-12)
    assert abs(cf[-1] - 102.0) < 1e-12
    assert bf.payment[0] == np.datetime64('2026-08-17')  # 15-Aug-2026 is a Saturday


def test_dirty_from_yield_treasury_formula():
    # US Treasury formula: P = sum_k CF_k / (1 + y/2)^(k + r/s), r = days to next coupon, s = days in period
    settle, y = dt.date(2026, 5, 15), 0.045
    bf = bonds.bond_flows(BOND, settle)
    r, s = 92, 181
    n = len(bf.payment)
    ref = sum((2.0 if k < n - 1 else 102.0) / (1 + y / 2) ** (k + r / s) for k in range(n))
    assert abs(bonds.dirty_from_yield(bf, COUPON, y) - ref) < 1e-10


def test_yield_round_trip():
    bf = bonds.bond_flows(BOND, dt.date(2026, 5, 15))
    for y in (0.0, 0.01, 0.045, 0.12):
        dirty = bonds.dirty_from_yield(bf, COUPON, y)
        assert abs(bonds.yield_from_dirty(bf, COUPON, dirty) - y) < 1e-10


def test_stub_accrued():
    # Issued 10-Jan-2026, short first coupon 15-Feb-2026, regular half-year 15-Aug-25 -> 15-Feb-26 (184 days)
    stub_bond = sch.make_bond_scheduler(dt.date(2026, 1, 10), dt.date(2031, 2, 15), GILT)
    bf = bonds.bond_flows(stub_bond, dt.date(2026, 1, 20))
    assert abs(bf.accrued_fraction - 10 / 368) < 1e-12
    assert abs(bf.periods[0] - 26 / 184) < 1e-12


def test_matured_bond_raises():
    with pytest.raises(ValueError):
        bonds.bond_flows(BOND, dt.date(2036, 3, 1))


def test_curve_pricing_requires_valdate():
    bf = bonds.bond_flows(BOND, dt.date(2026, 5, 15))
    with pytest.raises(ValueError):
        bonds.dirty_from_curve(bf, COUPON, lambda t: np.ones_like(t))


def test_curve_price_and_par_coupon():
    from sdevpy.calibration.rates import yieldcurve as ycrv
    valdate = dt.datetime(2026, 5, 14)
    zdates = [dt.datetime(2027, 5, 14), dt.datetime(2031, 5, 14), dt.datetime(2036, 5, 14)]
    zrs = np.array([0.035, 0.037, 0.040])
    curve = ycrv.InterpolatedYieldCurve(valdate=valdate, interp_var='zerorate', interp_type='linear')
    curve.set_data(zdates, np.exp(-zrs * timegrids.model_time(valdate, zdates)))
    df = curve.discount_float

    bf = bonds.bond_flows(BOND, dt.date(2026, 5, 15), valdate)
    dirty = bonds.dirty_from_curve(bf, COUPON, df)
    assert abs(dirty - 101.048973209) < 1e-8  # regression
    # Discounting forward to settlement: same as PV at valdate divided by P(settlement)
    pv = np.sum(bonds.cashflows(bf, COUPON) * df(bf.pay_times))
    assert abs(dirty - pv / df(np.array([1 / 365]))[0]) < 1e-12

    par = bonds.par_coupon(bf, df)
    clean = bonds.dirty_from_curve(bf, par, df) - bonds.accrued_interest(bf, par)
    assert abs(clean - 100.0) < 1e-10


################ FOR CURVE CONSTRUCTION ###############################################################################

def make_curve():
    dates = [dt.datetime(2027, 10, 26), dt.datetime(2031, 10, 26), dt.datetime(2036, 10, 26)]
    zrs = np.array([0.035, 0.037, 0.040])
    curve = ycrv.InterpolatedYieldCurve(valdate=VALDATE, interp_var='zerorate', interp_type='cubicspline')
    curve.set_data(dates, np.exp(-zrs * timegrids.model_time(VALDATE, dates)))
    return curve


def make_instruments():
    """ Bill, note and bond, with different settlement dates """
    s1, s2 = dt.date(2026, 10, 27), dt.date(2026, 10, 28)
    flows = [bill_flows(dt.date(2027, 1, 26), s1, VALDATE),
             bond_flows(make_bond_scheduler(dt.date(2026, 8, 15), dt.date(2036, 8, 15), UST), s2, VALDATE),
             bond_flows(make_bond_scheduler(dt.date(2025, 2, 28), dt.date(2030, 2, 28), UST), s1, VALDATE)]
    return flows, [0.0, 0.04125, 0.0375]


def test_flatten_layout():
    flows, coupons = make_instruments()
    ff = flatten(flows, coupons)
    sizes = [len(bf.alpha) for bf in flows]
    assert ff.n_bonds == 3 and ff.n_flows == sum(sizes)
    np.testing.assert_array_equal(ff.starts, [0, sizes[0], sizes[0] + sizes[1]])
    np.testing.assert_array_equal(np.bincount(ff.owner), sizes)
    assert np.all(np.diff(ff.times) > 0)  # distinct, increasing
    np.testing.assert_array_equal(ff.times[ff.flow_index], np.concatenate([bf.pay_times for bf in flows]))
    np.testing.assert_array_equal(ff.times[ff.settle_index], [bf.settle_time for bf in flows])
    assert ff.amounts[0] == 100.0  # bill: redemption only
    assert ff.amounts[ff.starts[2] - 1] == pytest.approx(100.0 + 100.0 * 0.04125 * flows[1].alpha[-1])


def test_flat_prices_match_per_bond():
    flows, coupons = make_instruments()
    curve = make_curve()
    flat = dirty_prices(flatten(flows, coupons), curve.discount_float)
    loop = [dirty_from_curve(bf, c, curve.discount_float) for bf, c in zip(flows, coupons, strict=True)]
    np.testing.assert_allclose(flat, loop, rtol=0, atol=1e-12)


def test_redemptions():
    flows, coupons = make_instruments()
    curve = make_curve()
    flat = dirty_prices(flatten(flows, coupons, [100.0, 101.0, 100.0]), curve.discount_float)
    assert flat[1] == pytest.approx(dirty_from_curve(flows[1], coupons[1], curve.discount_float, 101.0), abs=1e-12)


def test_flatten_needs_valdate():
    bf = bill_flows(dt.date(2027, 1, 26), dt.date(2026, 10, 27))
    with pytest.raises(ValueError):
        flatten([bf], [0.0])


def test_vectorized_yields_and_dv01():
    flows, coupons = make_instruments()
    ff = flatten(flows, coupons)
    dirty = dirty_prices(ff, make_curve().discount_float)
    y = yields_from_dirty(ff, dirty)
    expected = [bonds.yield_from_dirty(bf, c, p) for bf, c, p in zip(flows, coupons, dirty, strict=True)]
    np.testing.assert_allclose(y, expected, rtol=0, atol=1e-13)
    np.testing.assert_allclose(dirty_from_yields(ff, y), dirty, rtol=0, atol=1e-10)
    np.testing.assert_allclose(dv01s(ff, y), [bonds.dv01(bf, c, yi) for bf, c, yi in zip(flows, coupons, y, strict=True)],
                               rtol=1e-13)


@pytest.mark.parametrize("maturity", [dt.date(2026, 5, 15), dt.date(2030, 11, 15), dt.date(2036, 2, 15),
                                      dt.date(2055, 8, 15)])
def test_par_yield(maturity):
    """ The hypothetical bond issued at settlement prices at par at that yield, close to its coupon """
    y = par_yield(maturity, SETTLE, UST, gov_df, VALDATEOLD)
    bf = bond_flows(make_bond_scheduler(SETTLE, maturity, UST), SETTLE, VALDATEOLD)
    c = par_coupon(bf, gov_df)
    assert dirty_from_yield(bf, c, y) == pytest.approx(100.0, abs=1e-10)
    assert dirty_from_curve(bf, c, gov_df) == pytest.approx(100.0, abs=1e-10)
    assert abs(y - c) < 1e-4  # street yield != coupon over the short first period


def test_g_spread_of_par_government_bond_is_zero():
    maturity = dt.date(2036, 2, 15)
    bf = bond_flows(make_bond_scheduler(SETTLE, maturity, UST), SETTLE, VALDATEOLD)
    c = par_coupon(bf, gov_df)
    assert g_spread(bf, c, 100.0, gov_df, maturity, UST, VALDATEOLD) == pytest.approx(0.0, abs=1e-12)


def test_g_spread_of_corporate():
    """ Annual 30/360 bond: ~0 when priced on the government curve, ~ the spread when priced above it """
    maturity = dt.date(2035, 11, 15)
    bf = bond_flows(make_bond_scheduler(dt.date(2025, 11, 15), maturity, CORP), SETTLE, VALDATEOLD)
    on_curve = dirty_from_curve(bf, 0.05, gov_df)
    assert abs(g_spread(bf, 0.05, on_curve, gov_df, maturity, UST, VALDATEOLD)) < 1e-4  # coupon effect only
    gs = [g_spread(bf, 0.05, dirty_from_curve(bf, 0.05, lambda t, z=z: gov_df(t) * np.exp(-z * t)), gov_df,
                   maturity, UST, VALDATEOLD) for z in (0.005, 0.01, 0.02)]
    assert gs[0] < gs[1] < gs[2]
    assert gs[1] == pytest.approx(0.01, abs=5e-4)  # cc spread vs semi-annual yield spread


@pytest.mark.parametrize("conv", [UST, COMPOUND])
def test_final_period_yield_round_trip(conv):
    bf = final_period_note(conv)
    dirty = bonds.dirty_from_yield(bf, 0.0425, 0.04)
    assert bonds.yield_from_dirty(bf, 0.0425, dirty) == pytest.approx(0.04, abs=1e-13)


def test_more_than_one_coupon_left_is_compound():
    """ Same note one period earlier (two coupons left): the convention changes nothing """
    for conv in (UST, COMPOUND):
        bf = bonds.bond_flows(sch.make_bond_scheduler(dt.date(2023, 2, 15), dt.date(2026, 2, 15), conv),
                              dt.date(2025, 6, 16), dt.datetime(2025, 6, 13))
        assert not bf.simple_flows.any()
        assert bonds.dirty_from_yield(bf, 0.0425, 0.04) == pytest.approx(
            float(np.sum(bonds.cashflows(bf, 0.0425) * 1.02 ** -bf.periods)), abs=1e-12)


@pytest.mark.parametrize("conv", [UST, COMPOUND])
def test_risk_matches_finite_differences(conv):
    bf, c, y, h = final_period_note(conv), 0.0425, 0.04, 1e-5
    p = lambda yy: bonds.dirty_from_yield(bf, c, yy)
    assert bonds.modified_duration(bf, c, y) == pytest.approx(-(p(y + h) - p(y - h)) / (2 * h) / p(y), rel=1e-8)
    h2 = 1e-3  # second difference: larger step, rounding dominates at 1e-5
    assert bonds.convexity(bf, c, y) == pytest.approx((p(y + h2) - 2 * p(y) + p(y - h2)) / h2 ** 2 / p(y), rel=1e-6)
    assert bonds.dv01(bf, c, y) == pytest.approx(bonds.modified_duration(bf, c, y) * p(y) * 1e-4, rel=1e-14)
    assert bonds.macaulay_duration(bf, c, y) == pytest.approx(61 / 184 / 2, abs=1e-14)  # one flow: time to it


def test_vectorized_matches_single_bond():
    """ Mix of final-period (simple), compound final-period and long bonds """
    long_bond = bonds.bond_flows(sch.make_bond_scheduler(dt.date(2025, 11, 15), dt.date(2035, 11, 15), UST),
                                 SETTLE, VALDATEOLD)
    flows, coupons = [final_period_note(), final_period_note(COMPOUND), long_bond], [0.0425, 0.0425, 0.04]
    ff = bonds.flatten(flows, coupons)
    assert ff.simple.tolist() == [True, False] + [False] * len(long_bond.periods)
    y = np.array([0.04, 0.041, 0.043])
    dirty = bonds.dirty_from_yields(ff, y)
    np.testing.assert_allclose(dirty, [bonds.dirty_from_yield(bf, c, yi) for bf, c, yi in zip(flows, coupons, y, strict=True)],
                               rtol=0, atol=1e-12)
    np.testing.assert_allclose(bonds.yields_from_dirty(ff, dirty), y, rtol=0, atol=1e-13)
    np.testing.assert_allclose(bonds.dv01s(ff, y), [bonds.dv01(bf, c, yi) for bf, c, yi in zip(flows, coupons, y, strict=True)],
                               rtol=1e-13)


###################### EX-COUPON ######################################################################################
VALDATEEXCPN = dt.datetime(2026, 1, 9)
CPN = 0.04125
# UKT 4.125% 22-Jul-2029: coupons 22 Jan / 22 Jul. The 22-Jan-2026 coupon goes ex on 13-Jan-2026 (7 London
# business days before); the coupon period 22-Jul-2025 to 22-Jan-2026 has 184 days
GILT_2029 = sch.make_bond_scheduler(dt.date(2019, 1, 22), dt.date(2029, 7, 22), GILT)


def flows(settle):
    return bonds.bond_flows(GILT_2029, settle, VALDATEEXCPN)


def flat_curve(t):
    return np.exp(-0.04 * t)


def test_ex_coupon_date():
    i = int(np.searchsorted(GILT_2029.schedule.payment, np.datetime64('2026-01-22')))
    assert GILT_2029.ex_coupon_date(i) == dt.date(2026, 1, 13)
    ust = sch.make_bond_scheduler(dt.date(2026, 2, 15), dt.date(2036, 2, 15), UST)
    assert ust.ex_coupon_date(0) is None


@pytest.mark.parametrize("settle, ex, first_pay, n_flows, accrued", [
    (dt.date(2026, 1, 12), False, '2026-01-22', 8, 2.0625 * 174 / 184),  # day before the ex date: cum
    (dt.date(2026, 1, 13), True, '2026-07-22', 7, -2.0625 * 9 / 184),    # ex date: coupon gone, 9 days short
    (dt.date(2026, 1, 15), True, '2026-07-22', 7, -2.0625 * 7 / 184),
    (dt.date(2026, 1, 22), False, '2026-07-22', 7, 0.0),                  # coupon date: new period
])
def test_flows_around_ex_date(settle, ex, first_pay, n_flows, accrued):
    bf = flows(settle)
    assert bf.ex_coupon == ex
    assert bf.payment[0] == np.datetime64(first_pay)
    assert len(bf.payment) == n_flows
    assert bonds.accrued_interest(bf, CPN) == pytest.approx(accrued, abs=1e-12)


def test_dmo_ex_dividend_price():
    """ UK DMO price/yield formula for an ex-dividend gilt: no next coupon, first flow r/s + 1 periods away """
    bf, y = flows(dt.date(2026, 1, 15)), 0.045
    v = 1.0 / (1.0 + y / 2)
    n = 7  # coupons left after the ex one
    dmo = v ** (7 / 184) * (2.0625 * v * (1 - v ** n) / (1 - v) + 100.0 * v ** n)
    assert bonds.dirty_from_yield(bf, CPN, y) == pytest.approx(dmo, abs=1e-10)
    assert bonds.yield_from_dirty(bf, CPN, dmo) == pytest.approx(y, abs=1e-13)


def test_clean_price_continuous_across_ex_date():
    """ Dirty price drops by ~ the coupon at the ex date, clean price only moves by a day of carry """
    cum, ex = flows(dt.date(2026, 1, 12)), flows(dt.date(2026, 1, 13))
    dirty_cum, dirty_ex = bonds.dirty_from_curve(cum, CPN, flat_curve), bonds.dirty_from_curve(ex, CPN, flat_curve)
    assert dirty_cum - dirty_ex == pytest.approx(2.0625, abs=0.02)
    clean_cum = dirty_cum - bonds.accrued_interest(cum, CPN)
    clean_ex = dirty_ex - bonds.accrued_interest(ex, CPN)
    assert abs(clean_ex - clean_cum) < 0.01


def test_par_coupon_ex():
    bf = flows(dt.date(2026, 1, 15))
    c = bonds.par_coupon(bf, flat_curve)
    assert bonds.dirty_from_curve(bf, c, flat_curve) - bonds.accrued_interest(bf, c) == pytest.approx(100.0, abs=1e-10)


def test_flattened_ex_bond():
    bfs = [flows(dt.date(2026, 1, 12)), flows(dt.date(2026, 1, 15))]
    ff = bonds.flatten(bfs, [CPN, CPN])
    np.testing.assert_allclose(bonds.dirty_prices(ff, flat_curve),
                               [bonds.dirty_from_curve(bf, CPN, flat_curve) for bf in bfs], rtol=0, atol=1e-12)


def test_final_coupon_ex_period():
    """ In the ex period of its last coupon a gilt no longer trades: nothing left to buy """
    short = sch.make_bond_scheduler(dt.date(2016, 7, 22), dt.date(2026, 7, 22), GILT)
    ex_date = short.ex_coupon_date(len(short.schedule.payment) - 1)
    bonds.bond_flows(short, ex_date - dt.timedelta(days=1), VALDATEEXCPN)  # still cum
    with pytest.raises(ValueError):
        bonds.bond_flows(short, ex_date, VALDATEEXCPN)


def test_jgb_accrued_vs_coupon_basis():
    bond = make_bond_scheduler(dt.date(2026, 10, 1), dt.date(2036, 9, 20), JGB)
    bf = bond_flows(bond, dt.date(2028, 3, 19))  # 181 days into a 182-day period (29-Feb-2028 counted)
    assert abs(bf.accrued_fraction - 181 / 365) < 1e-12
    assert abs(bf.periods[0] - 1 / 182) < 1e-12  # yield exponent stays on the coupon basis
    bf = bond_flows(bond, dt.date(2028, 9, 19))  # 183 days into a 184-day period: capped at c/2
    assert bf.accrued_fraction == 0.5
    assert bf.periods[0] > 0.0


def test_simple_yield_time():
    d = dt.date
    assert bonds.simple_yield_time(d(2027, 6, 1), d(2028, 3, 21)) == pytest.approx(294 / 365, abs=1e-15)  # ACT
    assert bonds.simple_yield_time(d(2027, 6, 1), d(2028, 6, 1)) == pytest.approx(1.0, abs=1e-15)  # NL: 366 - 1
    assert bonds.simple_yield_time(d(2028, 2, 29), d(2029, 2, 27)) == pytest.approx(364 / 365, abs=1e-15)
    assert bonds.simple_yield_time(d(2028, 2, 29), d(2029, 2, 28)) == pytest.approx(1.0, abs=1e-15)


def test_jgb_simple_yield():
    bond = make_bond_scheduler(dt.date(2026, 10, 1), dt.date(2036, 9, 20), JGB)
    bf = bond_flows(bond, dt.date(2027, 6, 1))
    cpn, clean = 0.02, 99.5
    assert bf.maturity_years == pytest.approx(3396 / 365, abs=1e-14)
    assert bonds.accrued_interest(bf, cpn) == pytest.approx(0.4, abs=1e-12)  # 73 days
    dirty = clean + 0.4
    y = bonds.yield_from_dirty(bf, cpn, dirty)
    assert y == pytest.approx((2.0 + 0.5 / (3396 / 365)) / 99.5, abs=1e-14)
    assert dirty_from_yield(bf, cpn, y) == pytest.approx(dirty, abs=1e-12)
    assert bonds.yield_from_dirty(bf, cpn, 100.4) == pytest.approx(cpn, abs=1e-14)  # par: simple yield = coupon
    h = 1e-6
    fd = (dirty_from_yield(bf, cpn, y - h) - dirty_from_yield(bf, cpn, y + h)) / (2 * h) * 1e-4
    assert bonds.dv01(bf, cpn, y) == pytest.approx(fd, rel=1e-8)
    ys = bonds.yield_from_dirty(bf, cpn, dirty, kind=YieldType.STREET)  # compound yield still available
    assert dirty_from_yield(bf, cpn, ys, kind=YieldType.STREET) == pytest.approx(dirty, abs=1e-10)
    assert ys != pytest.approx(y, abs=1e-6)


def test_flat_yields_mixed_conventions():
    valdate, settle = dt.datetime(2027, 5, 31), dt.date(2027, 6, 1)
    flows = [bond_flows(make_bond_scheduler(dt.date(2026, 8, 15), dt.date(2036, 8, 15), UST), settle, valdate),
             bond_flows(make_bond_scheduler(dt.date(2026, 10, 1), dt.date(2036, 9, 20), JGB), settle, valdate)]
    cpns, dirty = np.array([0.04125, 0.02]), np.array([101.3, 99.9])
    ff = flatten(flows, cpns)
    y = yields_from_dirty(ff, dirty)
    for i, bf in enumerate(flows):
        assert y[i] == pytest.approx(bonds.yield_from_dirty(bf, cpns[i], dirty[i]), abs=1e-12)
        assert dv01s(ff, y)[i] == pytest.approx(bonds.dv01(bf, cpns[i], y[i]), rel=1e-12)
    np.testing.assert_allclose(dirty_from_yields(ff, y), dirty, atol=1e-10)


def test_bund_btp_flows():
    bund = make_bond_scheduler(dt.date(2025, 1, 10), dt.date(2035, 2, 15), BUND)
    assert abs(bund.schedule.accrual_fraction[0] - 36 / 366) < 1e-12  # short first, quasi-period of 366 days
    assert bund.schedule.payment[0] == np.datetime64('2025-02-17')  # 15th is a Saturday
    bf = bond_flows(bund, dt.date(2027, 5, 17))
    assert abs(bf.accrued_fraction - 91 / 365) < 1e-12 and bf.frequency == 1
    btp = make_bond_scheduler(dt.date(2025, 2, 1), dt.date(2035, 8, 1), BTP)
    bf = bond_flows(btp, dt.date(2027, 5, 17))
    assert abs(bf.accrued_fraction - 0.5 * 105 / 181) < 1e-12 and bf.frequency == 2


def test_btp_annual_yield():
    btp = make_bond_scheduler(dt.date(2025, 2, 1), dt.date(2035, 8, 1), BTP)
    btp_semi = make_bond_scheduler(dt.date(2025, 2, 1), dt.date(2035, 8, 1),
                                   dataclasses.replace(BTP, yield_frequency=None))
    settle, cpn, dirty = dt.date(2027, 5, 17), 0.0385, 102.4
    bf, bf_semi = bond_flows(btp, settle, VALDATE), bond_flows(btp_semi, settle, VALDATE)
    assert bf.compounding == 1 and bf_semi.compounding == 2
    y = bonds.yield_from_dirty(bf, cpn, dirty)
    y_semi = bonds.yield_from_dirty(bf_semi, cpn, dirty)
    assert y == pytest.approx(convert_yield(y_semi, 2, 1), abs=1e-13)  # identity flow by flow
    assert dirty_from_yield(bf, cpn, y) == pytest.approx(dirty, abs=1e-10)
    assert bonds.macaulay_duration(bf, cpn, y) == pytest.approx(bonds.macaulay_duration(bf_semi, cpn, y_semi),
                                                                abs=1e-12)  # same PV weights
    h = 1e-6
    fd = (dirty_from_yield(bf, cpn, y - h) - dirty_from_yield(bf, cpn, y + h)) / (2 * h) * 1e-4
    assert bonds.dv01(bf, cpn, y) == pytest.approx(fd, rel=1e-8)
    # vectorised path with a mix of compounding conventions
    flows = [bf, bond_flows(make_bond_scheduler(dt.date(2025, 1, 10), dt.date(2035, 2, 15), BUND), settle, VALDATE),
             bond_flows(make_bond_scheduler(dt.date(2026, 8, 15), dt.date(2036, 8, 15), UST), settle, VALDATE)]
    cpns, dirties = np.array([cpn, 0.025, 0.04125]), np.array([dirty, 98.7, 101.3])
    ff = flatten(flows, cpns)
    ys = yields_from_dirty(ff, dirties)
    for i, b in enumerate(flows):
        assert ys[i] == pytest.approx(bonds.yield_from_dirty(b, cpns[i], dirties[i]), abs=1e-12)
        assert dv01s(ff, ys)[i] == pytest.approx(bonds.dv01(b, cpns[i], ys[i]), rel=1e-12)


def test_acgb_ex_interest():
    bond = make_bond_scheduler(dt.date(2025, 5, 21), dt.date(2035, 11, 21), ACGB)
    assert bond.ex_coupon_date(2) == dt.date(2026, 11, 14)  # coupon Sat 21-Nov-2026, record date Fri 13-Nov
    cum = bond_flows(bond, dt.date(2026, 11, 13))  # settles on the record date: still gets the coupon
    assert not cum.ex_coupon and abs(cum.accrued_fraction - 0.5 * 176 / 184) < 1e-12
    assert cum.payment[0] == np.datetime64('2026-11-23')
    ex = bond_flows(bond, dt.date(2026, 11, 16))  # first settlement after the record date
    assert ex.ex_coupon and abs(ex.accrued_fraction + 0.5 * 5 / 184) < 1e-12
    assert ex.payment[0] == np.datetime64('2027-05-21')


def test_can_accrued_and_final_period():
    iiac = make_bond_scheduler(dt.date(2004, 8, 1), dt.date(2008, 2, 1), CAN)  # IIAC 6.1: 5% maturing 1-Feb-2008
    assert 100 * 0.05 * bond_flows(iiac, dt.date(2005, 12, 1)).accrued_fraction == pytest.approx(1.6712, abs=5e-5)
    assert 100 * 0.05 * bond_flows(iiac, dt.date(2006, 1, 31)).accrued_fraction == pytest.approx(2.4863, abs=5e-5)
    bond = make_bond_scheduler(dt.date(2024, 6, 1), dt.date(2034, 12, 1), CAN)  # 1-Jun-27 to 1-Dec-27: 183 days
    assert abs(bond_flows(bond, dt.date(2027, 11, 30)).accrued_fraction - 182 / 365) < 1e-12  # 182 < 182.5
    short = make_bond_scheduler(dt.date(2024, 12, 1), dt.date(2027, 12, 1), CAN)
    bf = bond_flows(short, dt.date(2027, 8, 3))  # single coupon left, 120 days to maturity
    cpn, y = 0.0325, 0.031
    assert dirty_from_yield(bf, cpn, y) == pytest.approx((100 + 100 * cpn / 2) / (1 + y * 120 / 365), abs=1e-10)
    assert bonds.yield_from_dirty(bf, cpn, dirty_from_yield(bf, cpn, y)) == pytest.approx(y, abs=1e-12)


LONG_SETTLE = dt.date(2026, 5, 15)
LONG_VALDATE = dt.datetime(2026, 5, 14)


def long_flows(valdate=LONG_VALDATE):
    return bonds.bond_flows(BOND, LONG_SETTLE, valdate)


def test_can_yield_basis():
    """ CAN before the final period: the yield sees accrued and odd coupons on the leg day count """
    bf = bond_flows(make_bond_scheduler(dt.date(2024, 6, 1), dt.date(2034, 12, 1), CAN), dt.date(2027, 8, 3))
    assert bf.yield_alpha is not None
    yb = bf.yield_basis()
    np.testing.assert_array_equal(yb.alpha, bf.yield_alpha)
    assert yb.accrued_fraction == bf.yield_accrued_fraction
    assert yb.yield_alpha is None and yb.yield_basis() is yb
    cpn, y = 0.0325, 0.031
    shift = bonds.accrued_interest(bf, cpn) - bonds.accrued_interest(yb, cpn)
    assert dirty_from_yield(bf, cpn, y) == pytest.approx(dirty_from_yield(yb, cpn, y) + shift, abs=1e-12)
    assert bonds.yield_from_dirty(bf, cpn, dirty_from_yield(bf, cpn, y)) == pytest.approx(y, abs=1e-12)


def test_interest_at_maturity_flows():
    start, mat, settle = dt.date(2026, 1, 15), dt.date(2027, 1, 15), dt.date(2026, 4, 15)
    bf = bonds.interest_at_maturity_flows(start, mat, settle, DayCount.ACT360, VALDATEOLD)
    assert len(bf.payment) == 1 and bf.frequency == 1 and bf.simple_flows.tolist() == [True]
    assert bf.alpha[0] == pytest.approx(365 / 360, abs=1e-14)
    assert bf.periods[0] == pytest.approx(275 / 360, abs=1e-14)
    assert bf.accrued_fraction == pytest.approx(90 / 360, abs=1e-14)
    np.testing.assert_allclose(bf.pay_times, timegrids.model_time(VALDATEOLD, bf.payment), rtol=0, atol=0)
    c, y = 0.04, 0.035
    expected = 100 * (1 + c * 365 / 360) / (1 + y * 275 / 360)
    assert dirty_from_yield(bf, c, y) == pytest.approx(expected, abs=1e-12)
    assert bonds.interest_at_maturity_flows(start, mat, start, DayCount.ACT360).accrued_fraction == 0.0
    assert bonds.interest_at_maturity_flows(start, mat, start, DayCount.ACT360).pay_times is None
    with pytest.raises(ValueError, match="matured"):
        bonds.interest_at_maturity_flows(start, mat, mat, DayCount.ACT360)


def test_treasury_yield():
    """ Simple interest to the next coupon, (1 + y/2) per period from there """
    bf, c, y = long_flows(), COUPON, 0.042
    x = bf.yield_exponents
    expected = np.sum(bonds.cashflows(bf, c) / (1 + y * x[0] / 2) * (1 + y / 2) ** -(x - x[0]))
    tsy = YieldType.TREASURY
    assert dirty_from_yield(bf, c, y, kind=tsy) == pytest.approx(expected, abs=1e-11)
    assert dirty_from_yield(bf, c, y, kind=tsy) != pytest.approx(dirty_from_yield(bf, c, y), abs=1e-6)
    p = bonds.dirty_from_yield(bf, c, y, kind=tsy)
    assert bonds.yield_from_dirty(bf, c, p, kind=tsy) == pytest.approx(y, abs=1e-13)
    h, h2 = 1e-5, 1e-3
    pf = lambda yy: bonds.dirty_from_yield(bf, c, yy, kind=tsy)  # noqa: E731
    assert bonds.modified_duration(bf, c, y, kind=tsy) == pytest.approx(-(pf(y + h) - pf(y - h)) / (2 * h) / p,
                                                                       rel=1e-8)
    assert bonds.convexity(bf, c, y, kind=tsy) == pytest.approx((pf(y + h2) - 2 * p + pf(y - h2)) / h2 ** 2 / p,
                                                               rel=1e-5)


def test_jp_compound_yield():
    """ Street formula with exponents 2 x simple_yield_time to each coupon date """
    bf = bond_flows(make_bond_scheduler(dt.date(2025, 3, 20), dt.date(2035, 3, 20), JGB), SETTLE)
    c, y, jpc = 0.015, 0.014, YieldType.JP_COMPOUND
    expected = np.sum(bonds.cashflows(bf, c) * (1 + y / 2) ** (-2 * bf.coupon_times))
    assert dirty_from_yield(bf, c, y, kind=jpc) == pytest.approx(expected, abs=1e-11)
    p = dirty_from_yield(bf, c, y, kind=jpc)
    assert bonds.yield_from_dirty(bf, c, p, kind=jpc) == pytest.approx(y, abs=1e-13)
    with pytest.raises(ValueError, match="coupon_times"):
        dirty_from_yield(dataclasses.replace(bf, coupon_times=None), c, y, kind=jpc)


def test_clean_yield_round_trip():
    bf, c = long_flows(), COUPON
    clean = bonds.clean_from_yield(bf, c, 0.045)
    assert clean == pytest.approx(dirty_from_yield(bf, c, 0.045) - bonds.accrued_interest(bf, c), abs=1e-12)
    assert bonds.yield_from_clean(bf, c, clean) == pytest.approx(0.045, abs=1e-13)


def test_curve_functions_require_valdate():
    bf, df = long_flows(None), make_curve().discount_float
    for fn in (lambda: par_coupon(bf, df), lambda: bonds.dirty_from_zspread(bf, COUPON, df, 0.01),
               lambda: bonds.z_spread(bf, COUPON, 100.0, df)):
        with pytest.raises(ValueError, match="valdate"):
            fn()


def test_no_convergence_raises():
    bf, df = long_flows(), make_curve().discount_float
    with pytest.raises(RuntimeError, match="Yield did not converge"):
        bonds.yield_from_dirty(bf, COUPON, 95.0, max_iter=1)
    with pytest.raises(RuntimeError, match="Z-spread did not converge"):
        bonds.z_spread(bf, COUPON, 95.0, df, max_iter=1)
    flows, coupons = make_instruments()
    ff = flatten(flows, coupons)
    with pytest.raises(RuntimeError, match="Yields did not converge"):
        yields_from_dirty(ff, dirty_prices(ff, make_curve().discount_float), max_iter=1)


def test_macaulay_duration_needs_street_yield():
    with pytest.raises(ValueError, match="street"):
        bonds.macaulay_duration(long_flows(), COUPON, 0.04, kind=YieldType.SIMPLE)


def test_g_spread_simple_government_convention():
    """ JGB convention: simple yield of the bond minus the simple par yield, no compounding conversion """
    maturity = dt.date(2035, 12, 20)
    bf = bond_flows(make_bond_scheduler(dt.date(2025, 6, 20), maturity, JGB), SETTLE, VALDATEOLD)
    c, dirty = 0.015, 99.0
    expected = (bonds.yield_from_dirty(bf, c, dirty, kind=YieldType.SIMPLE)
                - par_yield(maturity, SETTLE, JGB, gov_df, VALDATEOLD))
    assert g_spread(bf, c, dirty, gov_df, maturity, JGB, VALDATEOLD) == pytest.approx(expected, abs=1e-15)
