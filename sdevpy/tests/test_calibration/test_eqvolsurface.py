""" Tests for sdevpy.calibration.eq.eqvolsurface """
import datetime as dt
import numpy as np
import pytest
from sdevpy.analytics import black
from sdevpy.calibration.eq import eqvolsurface as eqvs
from sdevpy.calibration.eq.eqforward import EqForwardCurve
from sdevpy.market.eq.eqforwarddata import EqForwardData
from sdevpy.market.eq.eqvoldata import EqVolData
from sdevpy.utilities import timegrids


VALDATE = dt.datetime(2025, 12, 15)
SPOT = 100.0
EXPIRIES = [dt.datetime(2026, 3, 16), dt.datetime(2026, 12, 15), dt.datetime(2027, 12, 15)]
FWDS = [101.0, 103.5, 106.0]
# Ragged sections: not all expiries have the same number of strikes
REL_STRIKES = [[0.9, 1.0, 1.1], [0.8, 0.9, 1.0, 1.1, 1.2], [0.7, 1.0, 1.3, 1.6]]
VOLS = [[0.24, 0.20, 0.18], [0.27, 0.23, 0.21, 0.20, 0.205], [0.30, 0.22, 0.19, 0.185]]
ABS_STRIKES = [[k * f for k in ks] for ks, f in zip(REL_STRIKES, FWDS, strict=True)]


def make_fwd_curve():
    pillars = [{'expiry': e, 'forward': f} for e, f in zip(EXPIRIES, FWDS, strict=True)]
    curve = EqForwardCurve(valdate=VALDATE, interp_var='forward', interp_type='linear')
    curve.calibrate(EqForwardData(VALDATE, pillars), SPOT)
    return curve


def make_vol_data(strike_input_type='absolute', reverse=False):
    strikes = ABS_STRIKES if strike_input_type.lower() == 'absolute' else REL_STRIKES
    sections = [{'expiry': e, 'strikes': k, 'vols': v} for e, k, v in zip(EXPIRIES, strikes, VOLS, strict=True)]
    if reverse:
        sections = sections[::-1]
    return EqVolData(VALDATE, sections, name='ABC', strike_input_type=strike_input_type)


FWD_CURVE = make_fwd_curve()


def test_forward_curve_reprices_pillars():
    # Sanity check of the test setup
    np.testing.assert_allclose(FWD_CURVE.value(EXPIRIES), FWDS, rtol=1e-14)


############ get_strikes ##########################################################################

@pytest.mark.parametrize("input_type, ref", [('absolute', ABS_STRIKES), ('relative', REL_STRIKES)])
def test_get_strikes_same_type_needs_no_forward(input_type, ref):
    vol_data = make_vol_data(input_type)
    strikes = eqvs.get_strikes(vol_data, None, to_type=input_type)
    assert strikes is vol_data.input_strikes
    for s, r in zip(strikes, ref, strict=True):
        np.testing.assert_array_equal(s, r)


def test_get_strikes_default_is_absolute():
    vol_data = make_vol_data('absolute')
    assert eqvs.get_strikes(vol_data) is vol_data.input_strikes


def test_get_strikes_relative_to_absolute():
    strikes = eqvs.get_strikes(make_vol_data('relative'), FWD_CURVE, to_type='absolute')
    assert [len(s) for s in strikes] == [len(s) for s in REL_STRIKES]
    for s, r in zip(strikes, ABS_STRIKES, strict=True):
        np.testing.assert_allclose(s, r, rtol=1e-14)


def test_get_strikes_absolute_to_relative():
    strikes = eqvs.get_strikes(make_vol_data('absolute'), FWD_CURVE, to_type='relative')
    for s, r in zip(strikes, REL_STRIKES, strict=True):
        np.testing.assert_allclose(s, r, rtol=1e-14)


@pytest.mark.parametrize("input_type, other_type", [('absolute', 'relative'), ('relative', 'absolute')])
def test_get_strikes_round_trip(input_type, other_type):
    vol_data = make_vol_data(input_type)
    other = eqvs.get_strikes(vol_data, FWD_CURVE, to_type=other_type)
    conv = make_vol_data(input_type)
    conv.input_strikes, conv.strike_input_type = other, other_type
    back = eqvs.get_strikes(conv, FWD_CURVE, to_type=input_type)
    for b, s in zip(back, vol_data.input_strikes, strict=True):
        np.testing.assert_allclose(b, s, rtol=1e-14)


def test_get_strikes_case_insensitive():
    vol_data = make_vol_data('Relative')  # lower-cased by EqVolData
    assert vol_data.strike_input_type == 'relative'
    assert eqvs.get_strikes(vol_data, None, to_type='RELATIVE') is vol_data.input_strikes
    strikes = eqvs.get_strikes(vol_data, FWD_CURVE, to_type='Absolute')
    np.testing.assert_allclose(strikes[1], ABS_STRIKES[1], rtol=1e-14)


def test_get_strikes_follow_sorted_expiries():
    # Sections given in reverse order are sorted by EqVolData: conversion uses the matching forwards
    strikes = eqvs.get_strikes(make_vol_data('relative', reverse=True), FWD_CURVE, to_type='absolute')
    for s, r in zip(strikes, ABS_STRIKES, strict=True):
        np.testing.assert_allclose(s, r, rtol=1e-14)


def test_get_strikes_conversion_without_forward_raises():
    with pytest.raises(ValueError, match="Forward curve required.*ABC"):
        eqvs.get_strikes(make_vol_data('relative'), None, to_type='absolute')


def test_get_strikes_unknown_type_raises():
    with pytest.raises(ValueError, match="Unknown strike type"):
        eqvs.get_strikes(make_vol_data('absolute'), FWD_CURVE, to_type='moneyness')


def test_get_strikes_unknown_input_type_raises():
    vol_data = make_vol_data('absolute')
    vol_data.strike_input_type = 'logmoneyness'
    with pytest.raises(ValueError, match="Unknown strike type"):
        eqvs.get_strikes(vol_data, FWD_CURVE, to_type='absolute')


############ get_prices ###########################################################################

def _black_prices(is_call):
    prices = []
    for e, f, ks, vs in zip(EXPIRIES, FWDS, ABS_STRIKES, VOLS, strict=True):
        t = timegrids.model_time(VALDATE, e)
        prices.append(black.price(t, np.asarray(ks), is_call, f, np.asarray(vs)))
    return prices


@pytest.mark.parametrize("option_type, is_call", [('call', True), ('put', False), ('CALL', True), ('Put', False)])
def test_get_prices_match_black(option_type, is_call):
    prices = eqvs.get_prices(make_vol_data('absolute'), FWD_CURVE, option_type=option_type)
    assert [len(p) for p in prices] == [len(k) for k in ABS_STRIKES]
    for p, r in zip(prices, _black_prices(is_call), strict=True):
        np.testing.assert_allclose(p, r, rtol=1e-14)


def test_get_prices_default_is_call():
    prices = eqvs.get_prices(make_vol_data('absolute'), FWD_CURVE)
    for p, r in zip(prices, _black_prices(True), strict=True):
        np.testing.assert_allclose(p, r, rtol=1e-14)


def test_get_prices_straddle_is_call_plus_put():
    vol_data = make_vol_data('absolute')
    straddle = eqvs.get_prices(vol_data, FWD_CURVE, option_type='straddle')
    calls = eqvs.get_prices(vol_data, FWD_CURVE, option_type='call')
    puts = eqvs.get_prices(vol_data, FWD_CURVE, option_type='put')
    for s, c, p in zip(straddle, calls, puts, strict=True):
        np.testing.assert_allclose(s, c + p, rtol=1e-14)


def test_get_prices_put_call_parity():
    # Undiscounted (forward) prices: C - P = F - K
    vol_data = make_vol_data('absolute')
    calls = eqvs.get_prices(vol_data, FWD_CURVE, option_type='call')
    puts = eqvs.get_prices(vol_data, FWD_CURVE, option_type='put')
    for c, p, f, ks in zip(calls, puts, FWDS, ABS_STRIKES, strict=True):
        np.testing.assert_allclose(c - p, f - np.asarray(ks), rtol=0, atol=1e-12)


@pytest.mark.parametrize("option_type", ['call', 'put', 'straddle'])
def test_get_prices_relative_input_same_as_absolute(option_type):
    p_abs = eqvs.get_prices(make_vol_data('absolute'), FWD_CURVE, option_type=option_type)
    p_rel = eqvs.get_prices(make_vol_data('relative'), FWD_CURVE, option_type=option_type)
    for a, r in zip(p_abs, p_rel, strict=True):
        np.testing.assert_allclose(a, r, rtol=1e-13)


def test_get_prices_round_trip_to_vols():
    vol_data = make_vol_data('relative')
    prices = eqvs.get_prices(vol_data, FWD_CURVE, option_type='call')
    for e, f, ks, p, vs in zip(EXPIRIES, FWDS, ABS_STRIKES, prices, VOLS, strict=True):
        t = timegrids.model_time(VALDATE, e)
        iv = black.implied_vol(t, np.asarray(ks), True, f, p)
        np.testing.assert_allclose(iv, vs, rtol=1e-8)


def test_get_prices_positive_and_bounded():
    vol_data = make_vol_data('absolute')
    calls = eqvs.get_prices(vol_data, FWD_CURVE, option_type='call')
    for c, f, ks in zip(calls, FWDS, ABS_STRIKES, strict=True):
        ks = np.asarray(ks)
        assert np.all(c > np.maximum(f - ks, 0.0)) and np.all(c < f)


def test_get_prices_invalid_type_raises():
    with pytest.raises(ValueError, match="Invalid option type: digital"):
        eqvs.get_prices(make_vol_data('absolute'), FWD_CURVE, option_type='digital')


def test_get_prices_relative_without_forward_raises():
    with pytest.raises(ValueError, match="Forward curve required"):
        eqvs.get_prices(make_vol_data('relative'), None)
