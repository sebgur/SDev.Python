""" Unit tests for sdevpy.montecarlo.payoffs (basic, cashflows, vanillas, exotics).
    Payoffs are evaluated on hand-built event paths, so expected values are exact. """
import datetime as dt
import numpy as np
import pytest
from sdevpy.montecarlo.marketstate import MarketState
from sdevpy.montecarlo.payoffs.basic import (list_payoff_eventdates, list_instrument_eventdates,
                                             list_payoff_names, list_instrument_names, Instrument,
                                             Trade, Payoff, ensure_payoff, Constant, Terminal, Average,
                                             Max, Min, Abs, Sqrt, Basket, WorstOf, Variance, Add, Sub,
                                             Mul, Div, Neg)
from sdevpy.montecarlo.payoffs.cashflows import Cashflow, DiscountEngine
from sdevpy.montecarlo.payoffs.vanillas import (make_vanilla_option_payoff, make_vanilla_option,
                                                vanilla_option)
from sdevpy.montecarlo.payoffs.exotics import WorstOfBarrier, make_asian_option, make_basket_option
from sdevpy.instruments.constants import OptionType


VALDATE = dt.datetime(2025, 12, 15)  # Monday
D1 = dt.datetime(2025, 12, 16)
D2 = dt.datetime(2025, 12, 17)
D3 = dt.datetime(2025, 12, 18)


class StubRepository:
    """ Minimal stand-in for MarketDataRepository: only get_fixings is used by payoffs """
    def __init__(self, fixings=None):
        self.fixings = fixings or {}
        self.calls = []

    def get_fixings(self, name, dates, **kwargs):
        self.calls.append((name, list(dates)))
        return [self.fixings[name][d] for d in dates]


def prepare(payoff, names, valdate=VALDATE, md=None, grid=None):
    """ Run the pricer lifecycle on a payoff and return the event grid """
    md = md or StubRepository()
    payoff.set_valuation_date(valdate, md)
    payoff.set_nameindexes(names)
    if grid is None:
        grid = list_payoff_eventdates([payoff])
    grid = np.asarray(grid)
    payoff.set_eventindexes(grid)
    return grid


def state(event_paths):
    event_paths = np.asarray(event_paths, dtype=float)
    return MarketState(event_paths, event_paths, None)


def paths_from(values_by_name):
    """ values_by_name: list (over names) of arrays (n_paths, n_events) -> (n_paths, n_events, n_names) """
    return np.stack([np.asarray(v, dtype=float) for v in values_by_name], axis=2)


########### Helpers ######################################################################

class _Named(Payoff):
    def __init__(self, names, eventdates):
        super().__init__()
        self.names = names
        self.eventdates = eventdates

    def evaluate(self, mkt_state):
        return None


def test_list_payoff_eventdates_sorted_unique():
    p1 = _Named(None, [D2, D1])
    p2 = _Named(None, [D1, D3])
    res = list_payoff_eventdates([p1, p2])
    assert list(res) == [D1, D2, D3]


def test_list_payoff_names_sorted_unique_skips_none():
    res = list_payoff_names([_Named(['XYZ', 'ABC'], []), _Named(None, []), _Named(['ABC'], [])])
    assert res == ['ABC', 'XYZ']


def test_list_instrument_helpers():
    i1 = Instrument([[Cashflow(_Named(['XYZ'], [D2]), D2)]])
    i2 = Instrument([[Cashflow(_Named(['ABC'], [D1]), D1)], [Cashflow(_Named(['XYZ'], [D2]), D2)]])
    assert list_instrument_names([i1, i2]) == ['ABC', 'XYZ']
    assert list(list_instrument_eventdates([i1, i2])) == [D1, D2]


########### Instrument / Trade ###########################################################

def test_instrument_propagates_lifecycle():
    t1, t2 = Terminal('ABC', D1), Terminal('XYZ', D2)
    instr = Instrument([[Cashflow(t1, D1)], [Cashflow(t2, D2)]], id='I1')
    assert instr.id == 'I1'
    assert instr.names() == ['ABC', 'XYZ']

    instr.set_valuation_date(VALDATE, StubRepository())
    assert list(instr.eventdates()) == [D1, D2]

    instr.set_nameindexes(['XYZ', 'ABC'])
    instr.set_eventindexes(np.asarray([VALDATE, D1, D2]))
    assert (t1.name_idx, t1.expiry_idx) == (1, 1)
    assert (t2.name_idx, t2.expiry_idx) == (0, 2)


def test_trade_defaults_and_kwargs():
    instr = Instrument([])
    t = Trade(instr)
    assert t.instrument is instr
    assert t.notional == 1.0
    assert isinstance(t.id, str) and len(t.id) > 0
    t = Trade(instr, notional=5.0, id='T1')
    assert (t.notional, t.id) == (5.0, 'T1')


########### Payoff base ##################################################################

def test_payoff_is_abstract():
    with pytest.raises(TypeError):
        Payoff()


def test_multiindexes_and_path_accessors():
    p = _Named(['XYZ', 'ABC'], [])
    p.set_multiindexes(['ABC', 'KLM', 'XYZ'])
    assert p.name_idxs == [2, 0]
    assert p.name_dic == {'XYZ': 2, 'ABC': 0}

    paths = np.arange(2 * 3 * 3, dtype=float).reshape(2, 3, 3)
    np.testing.assert_array_equal(p.paths_for_index(paths, 0), paths[:, :, 2])
    np.testing.assert_array_equal(p.paths_for_name(paths, 'ABC'), paths[:, :, 0])
    np.testing.assert_array_equal(p.paths_for_all(paths), paths[:, :, [2, 0]])


def test_multiindexes_missing_name_raises():
    p = _Named(['ABC', 'ZZZ'], [])
    with pytest.raises(ValueError, match="ZZZ"):
        p.set_multiindexes(['ABC'])


def test_multiindexes_no_names():
    p = _Named(None, [])
    p.set_multiindexes(['ABC'])
    assert p.name_idxs == [] and p.name_dic == {}


def test_ensure_payoff():
    c = Constant(1.0)
    assert ensure_payoff(c) is c
    wrapped = ensure_payoff(2.5)
    assert isinstance(wrapped, Constant) and wrapped.value == 2.5


########### Primitives ###################################################################

def test_constant():
    p = Constant(3.0)
    res = p.evaluate(state(np.zeros((4, 2, 1))))
    np.testing.assert_array_equal(res, np.full(4, 3.0))
    assert p.names is None


def test_terminal():
    p = Terminal('XYZ', D2)
    prepare(p, ['ABC', 'XYZ'], grid=[VALDATE, D1, D2, D3])
    assert p.eventdates == [D2]
    assert (p.name_idx, p.expiry_idx) == (1, 2)

    abc = [[1, 2, 3, 4], [5, 6, 7, 8]]
    xyz = [[10, 20, 30, 40], [50, 60, 70, 80]]
    res = p.evaluate(state(paths_from([abc, xyz])))
    np.testing.assert_array_equal(res, [30.0, 70.0])


def test_terminal_errors():
    p = Terminal('XYZ', D1)
    with pytest.raises(ValueError, match="Past trade"):
        p.set_valuation_date(D2, StubRepository())
    with pytest.raises(ValueError, match="XYZ"):
        p.set_nameindexes(['ABC'])
    p.set_valuation_date(VALDATE, StubRepository())
    with pytest.raises(ValueError, match="not found"):
        p.set_eventindexes(np.asarray([VALDATE, D2]))


def test_terminal_on_valdate_is_allowed():
    p = Terminal('ABC', VALDATE)
    prepare(p, ['ABC'])
    assert p.eventdates == [VALDATE]


def test_average_no_history():
    start, end = VALDATE, dt.datetime(2025, 12, 19)
    p = Average('ABC', start, end)
    md = StubRepository()
    prepare(p, ['ABC'], md=md)
    assert p.n_samples == 5
    assert p.eventdates == p.alldates
    assert p.current_sum == 0.0
    assert md.calls == [('ABC', [])]

    vals = np.asarray([[1, 2, 3, 4, 5], [10, 10, 10, 10, 20]], dtype=float)
    res = p.evaluate(state(paths_from([vals])))
    np.testing.assert_allclose(res, [3.0, 12.0])


def test_average_with_history():
    start, end = dt.datetime(2025, 12, 10), dt.datetime(2025, 12, 17)
    p = Average('ABC', start, end)
    hist = {dt.datetime(2025, 12, 10): 1.0, dt.datetime(2025, 12, 11): 2.0,
            dt.datetime(2025, 12, 12): 3.0}
    md = StubRepository({'ABC': hist})
    prepare(p, ['ABC'], md=md)
    assert p.n_samples == 6
    assert md.calls == [('ABC', sorted(hist))]
    assert p.current_sum == pytest.approx(6.0)
    assert p.eventdates == [VALDATE, D1, D2]

    vals = np.asarray([[4, 5, 6], [0, 0, 0]], dtype=float)
    res = p.evaluate(state(paths_from([vals])))
    np.testing.assert_allclose(res, [21.0 / 6.0, 6.0 / 6.0])


def test_average_uses_own_dates_in_larger_grid():
    p = Average('ABC', D1, D2)
    prepare(p, ['ABC'], grid=[VALDATE, D1, D2, D3])
    assert p.averageidxs == [1, 2]
    vals = np.asarray([[100, 1, 3, 100]], dtype=float)
    np.testing.assert_allclose(p.evaluate(state(paths_from([vals]))), [2.0])


def test_average_errors():
    p = Average('ABC', VALDATE, D1)
    with pytest.raises(ValueError, match="ABC"):
        p.set_nameindexes(['XYZ'])
    p.set_valuation_date(VALDATE, StubRepository())
    with pytest.raises(ValueError, match="not found"):
        p.set_eventindexes(np.asarray([VALDATE]))


@pytest.mark.parametrize("cls, expected", [(Max, [5.0, 2.0, 4.0]), (Min, [1.0, 0.0, 2.0])])
def test_max_min(cls, expected):
    p = cls([Terminal('ABC', D1), Terminal('XYZ', D2), 2.0])
    assert p.names == ['ABC', 'XYZ']
    assert isinstance(p.subpayoffs[2], Constant)
    prepare(p, ['ABC', 'XYZ'])
    assert list(p.eventdates) == [D1, D2]

    abc = [[5, 0], [1, 0], [3, 0]]  # Grid = [D1, D2]: ABC read at D1, XYZ at D2
    xyz = [[0, 1], [0, 0], [0, 4]]
    res = p.evaluate(state(paths_from([abc, xyz])))
    np.testing.assert_array_equal(res, expected)


def test_abs():
    p = Abs(Terminal('ABC', D1) - 10.0)
    assert p.names == ['ABC']
    prepare(p, ['ABC'])
    assert list(p.eventdates) == [D1]
    res = p.evaluate(state(paths_from([[[7.0], [12.0]]])))
    np.testing.assert_array_equal(res, [3.0, 2.0])


def test_sqrt_floors_negative_at_zero():
    p = Sqrt(Terminal('ABC', D1))
    assert p.names == ['ABC']
    prepare(p, ['ABC'])
    assert list(p.eventdates) == [D1]
    res = p.evaluate(state(paths_from([[[9.0], [-4.0], [0.0]]])))
    np.testing.assert_array_equal(res, [3.0, 0.0, 0.0])


def test_basket():
    p = Basket([Terminal('ABC', D1), Terminal('XYZ', D1)], [0.25, 0.75])
    assert p.names == ['ABC', 'XYZ']
    prepare(p, ['XYZ', 'ABC'])
    xyz = [[100.0], [0.0]]
    abc = [[40.0], [8.0]]
    res = p.evaluate(state(paths_from([xyz, abc])))
    np.testing.assert_allclose(res, [0.25 * 40 + 0.75 * 100, 0.25 * 8])


def test_basket_size_mismatch_raises():
    with pytest.raises(ValueError, match="Incompatible"):
        Basket([Terminal('ABC', D1)], [0.5, 0.5])


def test_worstof():
    p = WorstOf(['ABC', 'XYZ'], D2)
    prepare(p, ['KLM', 'XYZ', 'ABC'], grid=[D1, D2])
    assert p.expiry_idx == 1
    klm = [[0, 0], [0, 0]]  # Lower than all, but not part of the payoff
    xyz = [[0, 90], [0, 120]]
    abc = [[0, 95], [0, 110]]
    res = p.evaluate(state(paths_from([klm, xyz, abc])))
    np.testing.assert_array_equal(res, [90.0, 110.0])


def test_worstof_errors():
    p = WorstOf(['ABC'], D1)
    with pytest.raises(ValueError, match="Past trade"):
        p.set_valuation_date(D2, StubRepository())
    p.set_valuation_date(VALDATE, StubRepository())
    with pytest.raises(ValueError, match="not found"):
        p.set_eventindexes(np.asarray([D2]))


def _sum_sq_log_returns(x, axis=-1):
    return np.power(np.diff(np.log(x), axis=axis), 2).sum(axis=axis)


def test_variance_no_history():
    end = dt.datetime(2025, 12, 19)
    p = Variance('ABC', VALDATE, end)
    prepare(p, ['ABC'])
    assert p.n_returns == 4
    assert p.current_fixing is None and p.current_sum == 0.0

    vals = np.asarray([[100, 101, 99, 100, 102], [100, 100, 100, 100, 100]], dtype=float)
    res = p.evaluate(state(paths_from([vals])))
    expected = 10000 * 252 / 4 * _sum_sq_log_returns(vals)
    np.testing.assert_allclose(res, expected)
    assert res[1] == 0.0


def test_variance_with_history():
    start, end = dt.datetime(2025, 12, 11), D2
    p = Variance('ABC', start, end)
    hist = {dt.datetime(2025, 12, 11): 100.0, dt.datetime(2025, 12, 12): 102.0}
    prepare(p, ['ABC'], md=StubRepository({'ABC': hist}))
    assert p.n_returns == 4
    assert p.current_fixing == 102.0
    assert p.current_sum == pytest.approx(np.log(102.0 / 100.0) ** 2)

    vals = np.asarray([[101.0, 103.0, 100.0]])
    res = p.evaluate(state(paths_from([vals])))
    full = np.asarray([100.0, 102.0, 101.0, 103.0, 100.0])
    np.testing.assert_allclose(res, 10000 * 252 / 4 * _sum_sq_log_returns(full))


def test_variance_single_fixing():
    start, end = dt.datetime(2025, 12, 12), D1
    p = Variance('ABC', start, end)
    prepare(p, ['ABC'], md=StubRepository({'ABC': {start: 100.0}}))
    assert p.current_sum == 0.0 and p.current_fixing == 100.0
    vals = np.asarray([[105.0, 104.0]])
    res = p.evaluate(state(paths_from([vals])))
    full = np.asarray([100.0, 105.0, 104.0])
    np.testing.assert_allclose(res, 10000 * 252 / 2 * _sum_sq_log_returns(full))


def test_variance_fully_fixed():
    start, end = dt.datetime(2025, 12, 10), dt.datetime(2025, 12, 12)
    fixes = {dt.datetime(2025, 12, 10): 100.0, dt.datetime(2025, 12, 11): 110.0,
             dt.datetime(2025, 12, 12): 99.0}
    p = Variance('ABC', start, end)
    prepare(p, ['ABC'], md=StubRepository({'ABC': fixes}), grid=[VALDATE])
    assert p.varidxs == []
    res = p.evaluate(state(np.full((3, 1, 1), 50.0)))
    expected = 10000 * 252 / 2 * _sum_sq_log_returns(np.asarray(list(fixes.values())))
    assert np.all(np.isclose(res, expected))


def test_variance_errors():
    p = Variance('ABC', VALDATE, D1)
    with pytest.raises(ValueError, match="ABC"):
        p.set_nameindexes(['XYZ'])
    assert p.name_idx is None
    p.set_valuation_date(VALDATE, StubRepository())
    with pytest.raises(ValueError, match="not found"):
        p.set_eventindexes(np.asarray([VALDATE]))


########### Arithmetic nodes #############################################################

A_VALS = np.asarray([2.0, -3.0, 8.0])
B_VALS = np.asarray([4.0, 5.0, -2.0])


def _ab():
    a, b = Terminal('ABC', D1), Terminal('XYZ', D2)
    paths = np.zeros((3, 2, 2))
    paths[:, 0, 0] = A_VALS
    paths[:, 1, 1] = B_VALS
    return a, b, state(paths)


@pytest.mark.parametrize("build, cls, expected", [
    (lambda a, b: a + b, Add, A_VALS + B_VALS),
    (lambda a, b: a - b, Sub, A_VALS - B_VALS),
    (lambda a, b: a * b, Mul, A_VALS * B_VALS),
    (lambda a, b: a / b, Div, A_VALS / B_VALS),
    (lambda a, b: -a, Neg, -A_VALS),
])
def test_arithmetic_nodes(build, cls, expected):
    a, b, mkt = _ab()
    p = build(a, b)
    assert isinstance(p, cls)
    prepare(p, ['ABC', 'XYZ'])
    if cls is Neg:
        assert p.names == ['ABC'] and list(p.eventdates) == [D1]
    else:
        assert p.names == ['ABC', 'XYZ'] and list(p.eventdates) == [D1, D2]
    np.testing.assert_allclose(p.evaluate(mkt), expected)


@pytest.mark.parametrize("build, expected", [
    (lambda a: a + 1.0, A_VALS + 1.0),
    (lambda a: 1.0 + a, 1.0 + A_VALS),
    (lambda a: a - 1.0, A_VALS - 1.0),
    (lambda a: 1.0 - a, 1.0 - A_VALS),
    (lambda a: a * 3.0, A_VALS * 3.0),
    (lambda a: 3.0 * a, 3.0 * A_VALS),
    (lambda a: a / 4.0, A_VALS / 4.0),
    (lambda a: 4.0 / a, 4.0 / A_VALS),
    (lambda a: 2.0 * (a - 1.0) / 4.0 + -a, 2.0 * (A_VALS - 1.0) / 4.0 - A_VALS),
])
def test_arithmetic_with_scalars(build, expected):
    a, _, mkt = _ab()
    p = build(a)
    assert p.names == ['ABC']
    prepare(p, ['ABC', 'XYZ'])
    np.testing.assert_allclose(p.evaluate(mkt), expected)


########### Cashflows ####################################################################

def test_cashflow_calculate():
    a, _, mkt = _ab()
    prepare(a, ['ABC', 'XYZ'])
    cf = Cashflow(a, D3, notional=1e6, accrual=0.25)
    assert cf.paydate == D3
    np.testing.assert_allclose(cf.calculate(mkt), A_VALS * 1e6 * 0.25)
    np.testing.assert_allclose(Cashflow(a, D3).calculate(mkt), A_VALS)


def test_discount_engine():
    eng = DiscountEngine([0.0, 1.0, 2.0], [1.0, 0.95, 0.90])
    assert eng.df(0.5) == pytest.approx(0.975)
    np.testing.assert_allclose(eng.df(np.asarray([0.0, 1.5, 2.0])), [1.0, 0.925, 0.90])
    assert eng.df(3.0) == pytest.approx(0.90)  # Flat extrapolation (np.interp)


########### Vanillas #####################################################################

SPOTS = np.asarray([80.0, 100.0, 130.0])


@pytest.mark.parametrize("otype, expected", [
    (OptionType.CALL, [0.0, 0.0, 30.0]),
    (OptionType.PUT, [20.0, 0.0, 0.0]),
    (OptionType.STRADDLE, [20.0, 0.0, 30.0]),
])
def test_vanilla_option(otype, expected):
    np.testing.assert_array_equal(vanilla_option(SPOTS, 100.0, otype), expected)


def test_vanilla_option_invalid():
    with pytest.raises(ValueError):
        vanilla_option(SPOTS, 100.0, 'call')  # Expects an OptionType, not a string


@pytest.mark.parametrize("otype, expected", [
    ('Call', [0.0, 0.0, 30.0]),
    ('PUT', [20.0, 0.0, 0.0]),
    ('straddle', [20.0, 0.0, 30.0]),
])
def test_make_vanilla_option(otype, expected):
    p = make_vanilla_option('ABC', 100.0, otype, D1)
    assert p.names == ['ABC']
    prepare(p, ['ABC'])
    assert list(p.eventdates) == [D1]
    res = p.evaluate(state(SPOTS.reshape(3, 1, 1)))
    np.testing.assert_array_equal(res, expected)


@pytest.mark.parametrize("otype, expected", [
    ('call', [0.0, 0.0, 30.0]),
    ('put', [20.0, 0.0, 0.0]),
    ('straddle', [20.0, 0.0, 30.0]),
])
def test_make_vanilla_option_payoff(otype, expected):
    p = make_vanilla_option_payoff(Terminal('ABC', D1) * 2.0, 200.0, otype)
    prepare(p, ['ABC'])
    res = p.evaluate(state(SPOTS.reshape(3, 1, 1)))
    np.testing.assert_array_equal(res, 2.0 * np.asarray(expected))


@pytest.mark.parametrize("func", [
    lambda: make_vanilla_option('ABC', 100.0, 'digital', D1),
    lambda: make_vanilla_option_payoff(Terminal('ABC', D1), 100.0, 'digital'),
])
def test_vanilla_invalid_type(func):
    with pytest.raises(ValueError, match="digital"):
        func()


########### Exotics ######################################################################

def test_worstof_barrier():
    p = WorstOfBarrier(['ABC', 'XYZ'], D2, 100.0, 'call', 80.0)
    prepare(p, ['ABC', 'XYZ'])
    assert p.eventdates == [VALDATE, D1, D2]
    assert p.monitor_idxs == [0, 1, 2] and p.expiry_idx == 2

    #       not knocked      knocked on XYZ   worst below K    exactly at barrier
    abc = [[100, 110, 130], [100, 120, 150], [100, 100, 95], [100, 90, 140]]
    xyz = [[100, 105, 120], [100, 79, 150], [100, 100, 130], [100, 80, 125]]
    res = p.evaluate(state(paths_from([abc, xyz])))
    np.testing.assert_array_equal(res, [20.0, 0.0, 0.0, 25.0])


def test_worstof_barrier_monitors_own_dates_only():
    p = WorstOfBarrier(['ABC'], D1, 100.0, 'put', 50.0)
    # Grid contains a later date (from another trade) where the spot is below the barrier
    prepare(p, ['ABC'], grid=[VALDATE, D1, D2])
    assert p.monitor_idxs == [0, 1] and p.expiry_idx == 1
    abc = [[100, 90, 10]]
    np.testing.assert_array_equal(p.evaluate(state(paths_from([abc]))), [10.0])


def test_worstof_barrier_errors():
    p = WorstOfBarrier(['ABC'], D1, 100.0, 'call', 50.0)
    with pytest.raises(ValueError, match="Past trade"):
        p.set_valuation_date(D2, StubRepository())
    p.set_valuation_date(VALDATE, StubRepository())
    with pytest.raises(ValueError, match="not found"):
        p.set_eventindexes(np.asarray([VALDATE]))
    with pytest.raises(ValueError):
        WorstOfBarrier(['ABC'], D1, 100.0, 'digital', 50.0)


@pytest.mark.xfail(strict=True, reason="Expiry on a non-business day: schedule end is rolled forward "
                   "(BDC.F) past expiry, so expiry_idx = monitor_idxs[-1] points after expiry")
def test_worstof_barrier_weekend_expiry():
    valdate, expiry = dt.datetime(2025, 12, 29), dt.datetime(2026, 1, 3)  # Saturday
    p = WorstOfBarrier(['ABC'], expiry, 100.0, 'call', 50.0)
    grid = prepare(p, ['ABC'], valdate=valdate)
    assert grid[p.expiry_idx] == expiry
    assert max(p.eventdates) == expiry


def test_make_asian_option():
    end = dt.datetime(2025, 12, 19)
    p = make_asian_option('ABC', 100.0, 'call', VALDATE, end)
    assert p.names == ['ABC']
    prepare(p, ['ABC'])
    assert len(p.eventdates) == 5
    vals = np.asarray([[100, 105, 110, 115, 120], [100, 90, 95, 100, 105]], dtype=float)
    res = p.evaluate(state(paths_from([vals])))
    np.testing.assert_allclose(res, [10.0, 0.0])


def test_make_basket_option():
    p = make_basket_option(['XYZ', 'ABC'], [0.5, 0.5], 100.0, 'put', D1)
    assert p.names == ['ABC', 'XYZ']
    prepare(p, ['ABC', 'XYZ'])
    abc = [[80.0], [150.0]]
    xyz = [[100.0], [100.0]]
    res = p.evaluate(state(paths_from([abc, xyz])))
    np.testing.assert_allclose(res, [10.0, 0.0])
