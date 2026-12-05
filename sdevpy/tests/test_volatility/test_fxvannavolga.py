import pytest
import datetime as dt
import numpy as np
from itertools import pairwise
from sdevpy.analytics import black
from sdevpy.volatility.fx.fxvannavolga import (VannaVolgaSmile, smile_from_quotes, vv_weights,
                                               lagrange_weights, bs_vega)
from sdevpy.volatility.fx.fxstrangle import market_strangle, calibrate_smile_strangle
from sdevpy.volatility.fx.fxdeltastrike import atm_strike
from sdevpy.volatility.fx.fxdeltastrike import strike_from_delta
from sdevpy.conventions.fxconventions import fx_market_yearfraction
from sdevpy.volatility.fx.fxdeltastrike import bs_delta
from sdevpy.volatility.fx.fxstrangle import wingvols_from_butterfly, wingvols_from_market_strangle


SPOT, R_D, R_F, EXPIRY = 1.10, 0.04, 0.02, 1.0
ATM_VOL, RR, BF = 0.10, -0.01, 0.0025
VALDATE = dt.datetime(2025, 12, 15)
EXPIRY_DT = dt.datetime(2026, 12, 15)
PAIR = "USDJPY"
VIEW_EXPIRY_IDX = 0


def _smile(**kwargs):
    df_f, df_d = np.exp(-EXPIRY * R_F), np.exp(-EXPIRY * R_D)
    params = dict(valdate=VALDATE, expiry=EXPIRY_DT, spot=SPOT, df_f=df_f, df_d=df_d, atm_vol=ATM_VOL, rr=RR, bf=BF,
                  delta=0.25, prem_adjusted=False, spot_delta=True)
    params.update(kwargs)
    return smile_from_quotes(**params)


def _vv_build_smile(rr=RR, prem_adjusted=False, spot_delta=True):
    """ build_smile for calibrate_smile_strangle: rebuilds a VannaVolgaSmile from a candidate
        smile strangle. `rr` must match whatever rr is passed to calibrate_smile_strangle at
        the same call site -- the objective function needs both to describe the same skew. """
    def build_smile(bf):
        return _smile(rr=rr, bf=bf, prem_adjusted=prem_adjusted, spot_delta=spot_delta, extrapolation='none')
    return build_smile


class TestPillarConstruction:
    def test_quote_triple_maps_to_pillar_vols(self):
        s = _smile()
        assert s.vol_call == pytest.approx(ATM_VOL + BF + 0.5 * RR)
        assert s.vol_put == pytest.approx(ATM_VOL + BF - 0.5 * RR)

    def test_pillar_strikes_are_increasing(self):
        s = _smile()
        assert s.k_put < s.k_atm < s.k_call

    def test_negative_rr_puts_skew_on_the_put_wing(self):
        assert _smile().vol_put > _smile().vol_call

    def test_atm_strike_above_forward_when_not_prem_adjusted(self):
        assert atm_strike(VALDATE, EXPIRY_DT, 1.12, 0.10, prem_adj=False) > 1.12

    def test_atm_strike_below_forward_when_prem_adjusted(self):
        assert atm_strike(VALDATE, EXPIRY_DT, 1.12, 0.10, prem_adj=True) < 1.12

    def test_non_increasing_pillars_raise(self):
        with pytest.raises(ValueError):
            VannaVolgaSmile(valdate=VALDATE, expiry_dt=EXPIRY_DT, fwd=1.12, k_put=1.2, k_atm=1.1, k_call=1.0,
                            vol_put=0.11, atm_vol=0.10, vol_call=0.098, prem_adjusted=False,
                            spot_delta=True)

    def test_bad_extrapolation_mode_raises(self):
        with pytest.raises(ValueError):
            _smile(extrapolation='quadratic')


class TestWeights:
    def test_weights_are_kronecker_delta_at_pillars(self):
        s = _smile()
        for i, k in enumerate([s.k_put, s.k_atm, s.k_call]):
            w = np.asarray(vv_weights(k, s.k_put, s.k_atm, s.k_call,
                                      s.fwd, s.expiry, s.atm_vol)).ravel()
            expected = np.zeros(3)
            expected[i] = 1.0
            assert np.allclose(w, expected, atol=1e-12)

    def test_lagrange_weights_sum_to_one(self):
        s = _smile()
        w1, w2, w3 = lagrange_weights(np.linspace(0.90, 1.40, 21), s.k_put, s.k_atm, s.k_call)
        assert np.allclose(w1 + w2 + w3, 1.0, atol=1e-12)

    def test_vega_is_positive_and_peaks_near_the_forward(self):
        strikes = np.linspace(0.90, 1.40, 51)
        vega = bs_vega(1.12, strikes, 1.0, 0.10)
        assert np.all(vega > 0.0)
        assert strikes[np.argmax(vega)] == pytest.approx(1.12, abs=0.05)


class TestExactSmile:
    def test_reprices_pillars_exactly(self):
        s = _smile(extrapolation='none')
        strikes = np.array([s.k_put, s.k_atm, s.k_call])
        assert np.allclose(s.vol(strikes),
                           np.array([s.vol_put, s.atm_vol, s.vol_call]), atol=1e-10)

    def test_flat_input_smile_stays_flat(self):
        s = _smile(rr=0.0, bf=0.0, extrapolation='none')
        assert np.allclose(s.vol(np.linspace(0.85, 1.55, 15)), ATM_VOL, atol=1e-10)

    def test_call_and_put_prices_satisfy_forward_parity(self):
        s = _smile(extrapolation='none')
        strikes = np.linspace(0.95, 1.35, 9)
        assert np.allclose(s.price(strikes, True) - s.price(strikes, False),
                           s.fwd - strikes, atol=1e-10)

    def test_scalar_and_array_queries_agree(self):
        s = _smile()
        assert float(s.vol(1.15)) == pytest.approx(float(np.atleast_1d(s.vol(np.array([1.15])))[0]))


class TestFirstOrder:
    def test_first_order_also_reprices_pillars(self):
        s = _smile(extrapolation='none')
        strikes = np.array([s.k_put, s.k_atm, s.k_call])
        assert np.allclose(s.vol(strikes, method='first_order'),
                           np.array([s.vol_put, s.atm_vol, s.vol_call]), atol=1e-12)

    def test_first_order_tracks_exact_inside_the_quoted_range(self):
        s = _smile(extrapolation='none')
        strikes = np.linspace(s.k_put, s.k_call, 11)
        assert np.max(np.abs(s.vol(strikes) - s.vol(strikes, method='first_order'))) < 1e-4

    def test_unknown_method_raises(self):
        with pytest.raises(ValueError):
            _smile().vol(1.15, method='second_order')


class TestExtrapolation:
    def test_flat_extrapolation_below_put_pillar(self):
        s = _smile(extrapolation='flat')
        assert float(s.vol(0.80)) == pytest.approx(s.vol_put)

    def test_flat_extrapolation_above_call_pillar(self):
        s = _smile(extrapolation='flat')
        assert float(s.vol(1.80)) == pytest.approx(s.vol_call)

    def test_flat_extrapolation_leaves_interior_untouched(self):
        flat, raw = _smile(extrapolation='flat'), _smile(extrapolation='none')
        strikes = np.linspace(flat.k_put * 1.01, flat.k_call * 0.99, 9)
        assert np.allclose(flat.vol(strikes), raw.vol(strikes), atol=1e-12)

    def test_raw_extrapolation_diverges_from_first_order_in_the_wings(self):
        # Why 'flat' is the default: outside the pillars neither construction is pinned by
        # market information, and they stop agreeing.
        s = _smile(extrapolation='none')
        assert abs(float(s.vol(0.95)) - float(s.vol(0.95, method='first_order'))) > 1e-3


class TestMarketStrangleCalibration:
    def test_zero_risk_reversal_leaves_butterfly_unchanged(self):
        # With no skew the pillar strikes coincide with the market-strangle strikes, so the
        # calibration is a provable no-op -- the strongest check on the routine.
        df_f, df_d = np.exp(-EXPIRY * R_F), np.exp(-EXPIRY * R_D)
        bf = calibrate_smile_strangle(VALDATE, EXPIRY_DT, SPOT, df_f, df_d, ATM_VOL, rr=0.0, ms=0.0025,
                                      build_smile=_vv_build_smile(rr=0.0), delta=0.25, prem_adjusted=False,
                                      spot_delta=True)
        assert bf == pytest.approx(0.0025, abs=1e-11)

    def test_calibrated_smile_reprices_the_market_strangle(self):
        s = _smile(rr=-0.01, bf=0.0025, market_strangle_quote=True, extrapolation='none')
        t = fx_market_yearfraction(VALDATE, EXPIRY_DT)
        df_f, df_d = np.exp(-t * R_F), np.exp(-t * R_D)
        k_put, k_call, target, _ = market_strangle(VALDATE, EXPIRY_DT, SPOT, df_f, df_d, ATM_VOL, 0.0025,
                                                   delta=0.25, prem_adjusted=False, spot_delta=True)
        priced = (black.price(t, k_call, True, s.fwd, float(s.vol(k_call)))
                  + black.price(t, k_put, False, s.fwd, float(s.vol(k_put))))
        assert priced == pytest.approx(target, abs=1e-10)

    def test_market_strangle_strikes_straddle_the_forward(self):
        df_f, df_d = np.exp(-EXPIRY * R_F), np.exp(-EXPIRY * R_D)
        k_put, k_call, price, vol_ms = market_strangle(VALDATE, EXPIRY_DT, SPOT, df_f, df_d, ATM_VOL, 0.0025,
                                                       delta=0.25, prem_adjusted=False, spot_delta=False)
        fwd = SPOT * np.exp((R_D - R_F) * EXPIRY)
        assert k_put < fwd < k_call
        assert price > 0.0
        assert vol_ms == pytest.approx(ATM_VOL + 0.0025)

    def test_smile_butterfly_exceeds_market_butterfly_when_skewed(self):
        df_f, df_d = np.exp(-EXPIRY * R_F), np.exp(-EXPIRY * R_D)
        assert calibrate_smile_strangle(VALDATE, EXPIRY_DT, SPOT, df_f, df_d, ATM_VOL, rr=-0.02, ms=0.0025,
                                        build_smile=_vv_build_smile(rr=-0.02), delta=0.25, prem_adjusted=False,
                                        spot_delta=False) > 0.0025

    def test_correction_grows_with_skew(self):
        df_f, df_d = np.exp(-EXPIRY * R_F), np.exp(-EXPIRY * R_D)
        gaps = [calibrate_smile_strangle(VALDATE, EXPIRY_DT, SPOT, df_f, df_d, ATM_VOL, rr=r, ms=0.0025,
                                         build_smile=_vv_build_smile(rr=r), delta=0.25, prem_adjusted=False,
                                         spot_delta=False)
                for r in (-0.005, -0.01, -0.02, -0.04)]
        assert all(b > a for a, b in pairwise(gaps))

    def test_flag_off_uses_the_quote_directly(self):
        s = _smile(rr=-0.02, bf=0.0025, market_strangle_quote=False)
        assert s.smile_butterfly == pytest.approx(0.0025)
        assert s.market_butterfly is None

    def test_flag_on_records_both_butterflies(self):
        s = _smile(rr=-0.02, bf=0.0025, market_strangle_quote=True)
        assert s.market_butterfly == pytest.approx(0.0025)
        assert s.smile_butterfly > 0.0025

    def test_correction_is_not_symmetric_in_the_skew(self):
        # The DNS ATM strike sits above the forward by 0.5*sigma^2*T, so the three-strike grid
        # is not symmetric in log-moneyness and flipping the skew does not mirror it. The gap
        # is ~4% at T=1Y and grows with sigma^2*T (2% at 3M, 6% at 2Y).
        t = fx_market_yearfraction(VALDATE, EXPIRY_DT)
        df_f, df_d = np.exp(-t * R_F), np.exp(-t * R_D)
        pos = calibrate_smile_strangle(VALDATE, EXPIRY_DT, SPOT, df_f, df_d, ATM_VOL, rr=0.02, ms=0.0025,
                                       build_smile=_vv_build_smile(rr=0.02), delta=0.25, prem_adjusted=False,
                                       spot_delta=False)
        neg = calibrate_smile_strangle(VALDATE, EXPIRY_DT, SPOT, df_f, df_d, ATM_VOL, rr=-0.02, ms=0.0025,
                                       build_smile=_vv_build_smile(rr=-0.02), delta=0.25, prem_adjusted=False,
                                       spot_delta=False)
        assert pos != pytest.approx(neg, abs=1e-6)
        assert abs(pos - neg) / neg == pytest.approx(0.044, abs=0.005)


class TestPremiumAdjusted:
    def test_prem_adjusted_smile_reprices_pillars(self):
        # Guards the double-root trap: the PA call delta is non-monotonic, and the deep-ITM
        # root (0.286 vs a 1.122 forward) would give non-monotonic pillars.
        df_f, df_d = np.exp(-EXPIRY * R_F), np.exp(-EXPIRY * R_D)
        s = smile_from_quotes(VALDATE, EXPIRY_DT, SPOT, df_f, df_d, ATM_VOL, RR, BF, delta=0.25,
                              prem_adjusted=True, spot_delta=False, extrapolation='none')
        strikes = np.array([s.k_put, s.k_atm, s.k_call])
        assert np.allclose(s.vol(strikes),
                           np.array([s.vol_put, s.atm_vol, s.vol_call]), atol=1e-10)

    def test_prem_adjusted_call_pillar_is_the_otm_root(self):
        df_f, df_d = np.exp(-EXPIRY * R_F), np.exp(-EXPIRY * R_D)
        s = smile_from_quotes(VALDATE, EXPIRY_DT, SPOT, df_f, df_d, ATM_VOL, RR, BF, delta=0.25,
                              prem_adjusted=True, spot_delta=False)
        assert s.k_call > s.fwd

    def test_prem_adjusted_market_strangle_calibration(self):
        t = fx_market_yearfraction(VALDATE, EXPIRY_DT)
        df_f, df_d = np.exp(-t * R_F), np.exp(-t * R_D)
        bf = calibrate_smile_strangle(VALDATE, EXPIRY_DT, SPOT, df_f, df_d, ATM_VOL, rr=-0.01, ms=0.0025,
                                      build_smile=_vv_build_smile(rr=-0.01, prem_adjusted=True),
                                      delta=0.25, prem_adjusted=True, spot_delta=True)
        assert bf == pytest.approx(0.00284682, abs=1e-7)


class TestRegression:
    """ Reference values from an independent implementation (erf-based normal CDF, closed-form
        plain-delta strike inversion), cross-checked against the machine-precision structural
        properties above. Re-derive independently if the model changes -- do not rebase. """

    def test_pillar_strikes(self):
        s = _smile()
        assert s.k_put == pytest.approx(1.05156560, abs=1e-6)
        assert s.k_atm == pytest.approx(1.12784663, abs=1e-6)
        assert s.k_call == pytest.approx(1.20235808, abs=1e-6)

    def test_smile_values(self):
        s = _smile(extrapolation='none')
        strikes = np.array([1.00, 1.05, 1.10, 1.15, 1.20, 1.25, 1.30])
        expected = np.array([0.11487651, 0.10770597, 0.10212950, 0.09879267,
                             0.09751381, 0.09806641, 0.10026222])
        assert np.allclose(s.vol(strikes), expected, atol=1e-7)

    @pytest.mark.parametrize("rr, ms, expected", [
        (-0.005, 0.0025, 0.00252780),
        (-0.010, 0.0025, 0.00265021),
        (-0.020, 0.0025, 0.00317565),
        (-0.040, 0.0025, 0.00528512),
        (-0.010, 0.0050, 0.00510236),
    ])
    def test_calibrated_butterfly(self, rr, ms, expected):
        df_f, df_d = np.exp(-EXPIRY * R_F), np.exp(-EXPIRY * R_D)
        bf = calibrate_smile_strangle(VALDATE, EXPIRY_DT, SPOT, df_f, df_d, ATM_VOL, rr=rr, ms=ms,
                                      build_smile=_vv_build_smile(rr=rr), delta=0.25, prem_adjusted=False,
                                      spot_delta=True)
        assert bf == pytest.approx(expected, abs=1e-7)


# ---------------------------------------------------------------------------------------------------------------
# Vol at delta (fixed point on the smile strike)
# ---------------------------------------------------------------------------------------------------------------
@pytest.mark.parametrize("spot_delta", [True, False])
@pytest.mark.parametrize("prem_adjusted", [False, True])
def test_vol_at_delta_reproduces_pillar_vols(spot_delta, prem_adjusted):
    """ The pillar strikes were solved at the pillar vols for the quoted delta: the fixed point is the pillar """
    smile = _smile(spot_delta=spot_delta, prem_adjusted=prem_adjusted)
    assert smile.vol_at_delta(0.25, True) == pytest.approx(smile.vol_call, abs=1e-10)
    assert smile.vol_at_delta(0.25, False) == pytest.approx(smile.vol_put, abs=1e-10)


@pytest.mark.parametrize("delta, is_call", [(0.15, True), (0.35, False), (0.40, True)])
def test_vol_at_delta_is_a_fixed_point(delta, is_call):
    """ The strike at that delta and vol has that vol on the smile """
    smile = _smile()
    vol = smile.vol_at_delta(delta, is_call)
    sol = strike_from_delta(VALDATE, EXPIRY_DT, smile.spot, smile.df_f, smile.df_d, vol, delta if is_call else -delta,
                            'C' if is_call else 'P', False, True)
    assert float(smile.vol(float(sol.k))) == pytest.approx(vol, abs=1e-9)


def test_vol_at_delta_flat_beyond_the_wing():
    """ 10-delta call strike lies beyond the 25-delta pillar: flat extrapolation returns the call pillar vol """
    smile = _smile()
    assert smile.vol_at_delta(0.10, True) == pytest.approx(smile.vol_call, abs=1e-12)


def test_vol_at_delta_needs_market_data():
    t = fx_market_yearfraction(VALDATE, EXPIRY_DT)
    smile = VannaVolgaSmile(valdate=VALDATE, fwd=1.12, expiry_dt=EXPIRY_DT, k_put=1.05, k_atm=1.12, k_call=1.20,
                            vol_put=0.11, atm_vol=0.10, vol_call=0.095)
    assert smile.expiry == pytest.approx(t)
    with pytest.raises(ValueError, match="spot/df_f/df_d not set"):
        smile.vol_at_delta(0.25, True)


def test_vol_at_delta_unreachable_delta_raises():
    """ Spot call delta is capped at df_f < 0.99 """
    with pytest.raises(ValueError, match="No valid strike for delta=0.99"):
        _smile().vol_at_delta(0.99, True)


def test_vol_at_delta_no_convergence_raises():
    with pytest.raises(RuntimeError, match="did not converge for delta=0.1 after 1 iterations"):
        _smile().vol_at_delta(0.10, True, max_iter=1)


def test_unsolvable_pillar_strikes_raise():
    """ A 90-delta premium-adjusted call has no strike """
    with pytest.raises(ValueError, match="Could not solve pillar strikes for 0.9-delta quotes"):
        _smile(delta=0.9, prem_adjusted=True)


# ---------------------------------------------------------------------------------------------------------------
# fxdeltastrike: strike_from_delta edge cases
# ---------------------------------------------------------------------------------------------------------------
def _dfs():
    t = fx_market_yearfraction(VALDATE, EXPIRY_DT)
    return t, np.exp(-t * R_F), np.exp(-t * R_D)


def _sfd(delta, option_type, prem_adjusted=False, spot_delta=True, **kwargs):
    _, df_f, df_d = _dfs()
    return strike_from_delta(VALDATE, EXPIRY_DT, SPOT, df_f, df_d, ATM_VOL, delta, option_type, prem_adjusted,
                             spot_delta, **kwargs)


class TestStrikeFromDeltaEdgeCases:
    def test_numeric_option_types(self):
        # +1/-1 map to call/put, 0 is treated as a call
        sol_num = _sfd(np.array([0.25, -0.25, 0.25]), np.array([1, -1, 0]))
        sol_str = _sfd(np.array([0.25, -0.25, 0.25]), np.array(['C', 'P', 'C']))
        np.testing.assert_allclose(sol_num.k, sol_str.k, rtol=1e-15)
        assert np.all(sol_num.valid)

    def test_option_type_strings_use_first_letter(self):
        sol = _sfd(np.array([0.25, -0.25]), np.array([' call', 'Put']))
        ref = _sfd(np.array([0.25, -0.25]), np.array(['C', 'P']))
        np.testing.assert_allclose(sol.k, ref.k, rtol=1e-15)

    def test_invalid_option_type_raises(self):
        with pytest.raises(ValueError, match="option_type entries must be 'C'/'P'"):
            _sfd(0.25, 'X')

    def test_invalid_double_root_preference_raises(self):
        with pytest.raises(ValueError, match="double_root_preference must be 'small' or 'large'"):
            _sfd(0.25, 'C', double_root_preference='middle')

    @pytest.mark.parametrize("vol, expiry", [(0.0, EXPIRY_DT), (-0.1, EXPIRY_DT), (0.1, VALDATE)])
    def test_non_positive_vol_or_time_raises(self, vol, expiry):
        _, df_f, df_d = _dfs()
        with pytest.raises(ValueError, match="sigma and T must be strictly positive"):
            strike_from_delta(VALDATE, expiry, SPOT, df_f, df_d, vol, 0.25, 'C', False, True)

    def test_repr(self):
        text = repr(_sfd(0.25, 'C'))
        assert text.startswith("StrikeSolution(K=") and "n_solutions=1" in text and "valid=True" in text

    def test_plain_delta_out_of_range_is_invalid(self):
        # Spot call delta is capped at df_f, put delta at -df_f; 0 delta has no finite strike
        sol = _sfd(np.array([0.995, -0.995, 0.0]), np.array(['C', 'P', 'C']))
        assert np.all(np.isnan(sol.k)) and not np.any(sol.valid)
        np.testing.assert_array_equal(sol.n_solutions, [0, 0, 0])

    @pytest.mark.parametrize("prem_adjusted", [False, True])
    def test_wrong_sign_put_delta_is_invalid(self, prem_adjusted):
        sol = _sfd(0.25, 'P', prem_adjusted=prem_adjusted)
        assert np.isnan(sol.k) and not sol.valid and sol.n_solutions == 0

    @pytest.mark.parametrize("delta", [-0.9, -1e-6])
    def test_prem_adjusted_put_bracket_expansion(self, delta):
        # Narrow initial brackets force the geometric expansion on either side of the forward
        t, df_f, df_d = _dfs()
        sol = _sfd(delta, 'P', prem_adjusted=True, bracket_width_floor=0.01, bracket_width_sigma_mult=0.1)
        ref = _sfd(delta, 'P', prem_adjusted=True)
        assert sol.valid
        assert float(sol.k) == pytest.approx(float(ref.k), rel=1e-10)
        fwd = SPOT * df_f / df_d
        assert float(bs_delta(fwd, sol.k, ATM_VOL, t, -1.0, df_f, True)) == pytest.approx(delta, abs=1e-10)

    def test_prem_adjusted_put_huge_delta(self):
        # PA put delta is unbounded: even |delta| >> 1 has a (far ITM) strike
        sol = _sfd(-50.0, 'P', prem_adjusted=True)
        assert sol.valid and float(sol.k) > 40.0 * SPOT

    def test_prem_adjusted_call_two_roots_and_preference(self):
        large = _sfd(0.25, 'C', prem_adjusted=True, spot_delta=False)
        small = _sfd(0.25, 'C', prem_adjusted=True, spot_delta=False, double_root_preference='small')
        assert large.n_solutions == 2 and small.n_solutions == 2
        assert float(large.k) > float(large.k_alt)
        assert float(small.k) == pytest.approx(float(large.k_alt), rel=1e-10)
        assert float(small.k_alt) == pytest.approx(float(large.k), rel=1e-10)

    def test_prem_adjusted_call_at_max_delta_has_one_root(self):
        ref = _sfd(0.25, 'C', prem_adjusted=True, spot_delta=False)
        sol = _sfd(float(ref.delta_max_abs), 'C', prem_adjusted=True, spot_delta=False)
        assert sol.n_solutions == 1 and sol.valid and np.isnan(sol.k_alt)
        assert float(ref.k_alt) < float(sol.k) < float(ref.k)

    def test_prem_adjusted_call_above_max_delta_has_no_root(self):
        sol = _sfd(0.9, 'C', prem_adjusted=True, spot_delta=False)
        assert sol.n_solutions == 0 and not sol.valid
        assert np.isnan(sol.k) and np.isnan(sol.k_alt)
        assert 0.0 < float(sol.delta_max_abs) < 0.9

    def test_delta_max_only_for_prem_adjusted_calls(self):
        sol = strike_from_delta(VALDATE, EXPIRY_DT, SPOT, *_dfs()[1:], ATM_VOL, np.array([0.25, -0.25, 0.25]),
                                np.array(['C', 'P', 'C']), np.array([True, True, False]), True)
        assert np.isfinite(sol.delta_max_abs[0])
        assert np.all(np.isnan(sol.delta_max_abs[1:]))

    def test_spot_and_forward_delta_conventions_agree(self):
        # Spot delta = df_f * forward delta: the same strike solves both quotes
        _, df_f, _ = _dfs()
        spot = _sfd(np.array([0.25 * df_f, -0.25 * df_f]), np.array(['C', 'P']), spot_delta=True)
        fwd = _sfd(np.array([0.25, -0.25]), np.array(['C', 'P']), spot_delta=False)
        np.testing.assert_allclose(spot.k, fwd.k, rtol=1e-12)
        assert np.all(spot.used_spot_delta) and not np.any(fwd.used_spot_delta)

    def test_mixed_grid_broadcast(self):
        # (n_maturities, 1) x (n_deltas,) grid with mixed conventions per element
        _, df_f, df_d = _dfs()
        vols = np.array([[0.09], [0.11]])
        deltas = np.array([-0.25, 0.25])
        sol = strike_from_delta(VALDATE, EXPIRY_DT, SPOT, df_f, df_d, vols, deltas, np.array(['P', 'C']),
                                np.array([False, True]), True)
        assert sol.k.shape == (2, 2) and np.all(sol.valid)
        np.testing.assert_array_equal(sol.prem_adjusted, [[False, True], [False, True]])
        assert np.all(np.abs(sol.residual) < 1e-10)


@pytest.mark.parametrize("prem_adjusted", [False, True])
def test_atm_strike_is_delta_neutral(prem_adjusted):
    t, df_f, df_d = _dfs()
    fwd = SPOT * df_f / df_d
    k = atm_strike(VALDATE, EXPIRY_DT, fwd, ATM_VOL, prem_adjusted)
    call = bs_delta(fwd, k, ATM_VOL, t, 1.0, df_f, prem_adjusted)
    put = bs_delta(fwd, k, ATM_VOL, t, -1.0, df_f, prem_adjusted)
    assert float(call + put) == pytest.approx(0.0, abs=1e-14)


# ---------------------------------------------------------------------------------------------------------------
# fxstrangle: solver edge cases with stub smiles
# ---------------------------------------------------------------------------------------------------------------
class _ShiftedFlatSmile:
    """ Flat smile at atm + bf + shift: shift = 0 reprices the market strangle exactly at bf = ms """
    def __init__(self, bf, shift=0.0, nan_above=None):
        self.level = ATM_VOL + bf + shift
        self.nan = nan_above is not None and bf > nan_above

    def vol(self, k):
        return np.nan if self.nan else self.level


def _calib(build_smile, ms=0.0025, rr=-0.01, **kwargs):
    _, df_f, df_d = _dfs()
    return calibrate_smile_strangle(VALDATE, EXPIRY_DT, SPOT, df_f, df_d, ATM_VOL, rr, ms, build_smile, 0.25,
                                    False, spot_delta=True, **kwargs)


class TestStrangleSolverEdgeCases:
    def test_wingvols_from_butterfly(self):
        vol_put, vol_call = wingvols_from_butterfly(0.10, -0.01, 0.003)
        assert vol_put == pytest.approx(0.108) and vol_call == pytest.approx(0.098)

    def test_unsolvable_market_strangle_strikes_raise(self):
        _, df_f, df_d = _dfs()
        with pytest.raises(ValueError, match="Could not solve market-strangle strikes at 0.9-delta"):
            market_strangle(VALDATE, EXPIRY_DT, SPOT, df_f, df_d, ATM_VOL, 0.0025, 0.9, True, spot_delta=True)

    def test_exact_at_quoted_strangle_returns_it(self):
        assert _calib(lambda bf: _ShiftedFlatSmile(bf)) == 0.0025

    @pytest.mark.parametrize("shift", [0.004, -0.0005])
    def test_flat_smile_offset_is_removed(self, shift):
        # Flat smile at atm + bf + shift reprices the market strangle at bf = ms - shift (both directions)
        assert _calib(lambda bf: _ShiftedFlatSmile(bf, shift)) == pytest.approx(0.0025 - shift, abs=1e-10)

    def test_non_finite_smile_at_quoted_strangle_raises(self):
        with pytest.raises(ValueError, match="Smile is not arbitrage-free"):
            _calib(lambda bf: _ShiftedFlatSmile(bf, nan_above=0.0))

    def test_non_finite_trial_halves_the_step(self):
        # Root at bf = 0.0045 is reached upwards; trials above 0.005 return NaN vols and are retried with half steps
        bf = _calib(lambda bf: _ShiftedFlatSmile(bf, -0.002, nan_above=0.005))
        assert bf == pytest.approx(0.0045, abs=1e-10)

    def test_non_finite_everywhere_above_gives_up(self):
        with pytest.raises(ValueError, match="Could not bracket"):
            _calib(lambda bf: _ShiftedFlatSmile(bf, -0.002, nan_above=0.0025 + 1e-12))

    def test_floor_reached_without_bracket_raises(self):
        # Smile far too expensive: the search walks down to the wing-vol floor and stops there
        with pytest.raises(ValueError, match="Could not bracket the smile strangle"):
            _calib(lambda bf: _ShiftedFlatSmile(bf, 0.5))

    def test_max_expand_exhausted_raises(self):
        with pytest.raises(ValueError, match="Could not bracket the smile strangle"):
            _calib(lambda bf: _ShiftedFlatSmile(bf, -0.05), max_expand=2)

    def test_wingvols_from_market_strangle(self):
        # Flat stub with a +0.001 offset: smile strangle = ms - 0.001, then wings from atm/rr/bf
        _, df_f, df_d = _dfs()
        vol_put, vol_call = wingvols_from_market_strangle(VALDATE, EXPIRY_DT, SPOT, df_f, df_d, ATM_VOL, -0.01,
                                                          0.0025, lambda bf: _ShiftedFlatSmile(bf, 0.001),
                                                          spot_delta=True)
        assert vol_put == pytest.approx(ATM_VOL + 0.0015 + 0.005, abs=1e-10)
        assert vol_call == pytest.approx(ATM_VOL + 0.0015 - 0.005, abs=1e-10)
