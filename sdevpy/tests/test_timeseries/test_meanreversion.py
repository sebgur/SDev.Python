import numpy as np
import pandas as pd
import pytest
import statsmodels.api as sm
from statsmodels.tsa.adfvalues import mackinnonp
from statsmodels.tsa.stattools import adfuller
from sdevpy.timeseries.meanreversion import (compute_mean_reversion_params, mr_expected_and_variance_change,
    compute_sharpe_ratio, rolling_mean_reversion_params, df_pvalue, mean_reversion_diagnostics)


MR_LEVEL = 100.0
MR_RATE = -0.008  # negative → mean-reverting
NORMAL_VOL = 2.0


######### HELPERS #################################################################################
def _make_ou_series(n=252 * 5, s0=100.0, sbar=100.0, kappa=2.0,
                    sigma_daily=2.0, seed=42) -> pd.Series:
    """ Discrete OU process: ds = kappa*(sbar-s)*dt + sigma*dW, dt=1/252. """
    rng = np.random.RandomState(seed)
    dt = 1.0 / 252.0
    vals = [s0]
    for g in rng.normal(size=n):
        ds = kappa * (sbar - vals[-1]) * dt + sigma_daily * g
        vals.append(vals[-1] + ds)
    return pd.Series(vals)


######### TESTS #################################################################################
def test_mr_compute_mr_params_rate_is_negative():
    s = _make_ou_series()
    res = compute_mean_reversion_params(s)
    assert res['MR Rate'] < 0.0


def test_mr_compute_params_half_life_is_positive():
    s = _make_ou_series()
    res = compute_mean_reversion_params(s)
    assert res['Half Life'] > 0.0


def test_mr_compute_params_half_life_formula():
    s = _make_ou_series()
    res = compute_mean_reversion_params(s)
    assert np.isclose((1.0 + res['MR Rate']) ** res['Half Life'], 0.5)

def test_mr_compute_params_pvalues_in_unit_interval():
    s = _make_ou_series()
    res = compute_mean_reversion_params(s)
    assert 0.0 < res['DF p-value'] < 1.0


def test_mr_compute_params_too_short():
    with pytest.raises(ValueError, match="at least 4 points"):
        compute_mean_reversion_params(pd.Series([1.0, 2.0, 1.5]))


def test_mr_ev_at_time_zero():
    edx, vardx = mr_expected_and_variance_change(MR_LEVEL, MR_RATE, 0, 95.0, NORMAL_VOL)
    assert np.isclose(edx, 0.0)
    assert np.isclose(vardx, 0.0)


def test_mr_ev_below_mean_expects_positive_return():
    edx, _ = mr_expected_and_variance_change(MR_LEVEL, MR_RATE, 5, 90.0, NORMAL_VOL)
    assert edx > 0.0


def test_mr_ev_above_mean_expects_negative_return():
    edx, _ = mr_expected_and_variance_change(MR_LEVEL, MR_RATE, 5, 110.0, NORMAL_VOL)
    assert edx < 0.0


def test_mr_ev_at_mean_expects_zero_return():
    edx, _ = mr_expected_and_variance_change(MR_LEVEL, MR_RATE, 5, MR_LEVEL, NORMAL_VOL)
    assert np.isclose(edx, 0.0)


def test_mr_ev_variance_increases_with_time():
    _, var5 = mr_expected_and_variance_change(MR_LEVEL, MR_RATE, 5, 90.0, NORMAL_VOL)
    _, var10 = mr_expected_and_variance_change(MR_LEVEL, MR_RATE, 10, 90.0, NORMAL_VOL)
    assert var10 > var5


def test_mr_sharpe_return_keys():
    res = compute_sharpe_ratio(MR_LEVEL, MR_RATE, 5, 90.0, NORMAL_VOL, direction=1.0)
    assert set(res.keys()) == {'Sharpe Ratio', 'Return Expectation', 'Return SD'}


def test_mr_sharpe_return_sd_positive():
    res = compute_sharpe_ratio(MR_LEVEL, MR_RATE, 5, 90.0, NORMAL_VOL, direction=1)
    assert res['Return SD'] > 0.0


def test_mr_sharpe_positive_when_buying_below_mean():
    # below mean → zscore < 0 → we buy → price expected to rise → positive sharpe
    res = compute_sharpe_ratio(MR_LEVEL, MR_RATE, 5, 90.0, NORMAL_VOL, direction=1)
    assert res['Sharpe Ratio'] > 0.0
    assert res['Return Expectation'] > 0.0


def test_mr_sharpe_positive_when_shorting_above_mean():
    # above mean → zscore > 0 → we short → price expected to fall → positive sharpe
    res = compute_sharpe_ratio(MR_LEVEL, MR_RATE, 5, 110.0, NORMAL_VOL, direction=-1)
    assert res['Sharpe Ratio'] > 0.0
    assert res['Return Expectation'] > 0.0


def test_mr_sharpe_expectation_flips_sign_with_direction():
    buy = compute_sharpe_ratio(MR_LEVEL, MR_RATE, 5, 90.0, NORMAL_VOL, direction=1)
    sell = compute_sharpe_ratio(MR_LEVEL, MR_RATE, 5, 90.0, NORMAL_VOL, direction=-1)
    assert np.isclose(buy['Return Expectation'], -sell['Return Expectation'])


def test_mr_sharpe_sd_consistent_with_variance():
    _, vardx = mr_expected_and_variance_change(MR_LEVEL, MR_RATE, 5, 90.0, NORMAL_VOL)
    res = compute_sharpe_ratio(MR_LEVEL, MR_RATE, 5, 90.0, NORMAL_VOL, direction=1)
    assert np.isclose(res['Return SD'], np.sqrt(vardx))


def test_compute_mr_params_zscore_of_last_point():
    s = _make_ou_series()
    res = compute_mean_reversion_params(s)
    expected = (s.iloc[-1] - res['MR Level']) / res['Stationary SD']
    assert res['Z-Score'] == pytest.approx(expected, rel=1e-14)


def test_compute_mr_params_keeps_input_name():
    s = _make_ou_series().rename('Basket')
    compute_mean_reversion_params(s)
    assert s.name == 'Basket'


@pytest.mark.parametrize("window", [20, 60, 250])
def test_rolling_mr_params_last_window_matches_ols(window):
    """ Last row = statsmodels OLS of ds(u) on s(u-1) over the last window + 1 points """
    s = _make_ou_series(kappa=20.0)
    values = s.to_numpy()[-window - 1:]
    reg = sm.OLS(np.diff(values), sm.add_constant(values[:-1])).fit()
    a, b = reg.params
    last = rolling_mean_reversion_params(s, window).iloc[-1]
    assert last['MR Rate'] == pytest.approx(b, rel=1e-10)
    assert last['MR Level'] == pytest.approx(-a / b, rel=1e-10)
    assert last['Half Life'] == pytest.approx(-np.log(2) / np.log(1.0 + b), rel=1e-10)
    assert last['Stationary SD'] == pytest.approx(np.sqrt(reg.scale / (1.0 - (1.0 + b) ** 2)), rel=1e-10)


@pytest.mark.parametrize("kappa", [0.0, 2.0, 20.0])
@pytest.mark.parametrize("window", [20, 60, 250])
def test_rolling_mr_params_df_matches_adfuller(window, kappa):
    """ DF t-stat and p-value = statsmodels adfuller without lags, on several windows of a random
        walk (kappa = 0), a slow and a fast OU """
    s = _make_ou_series(kappa=kappa)
    res = rolling_mean_reversion_params(s, window)
    for end in range(window, len(s), 100):
        ref = adfuller(s.iloc[end - window:end + 1], maxlag=0, regression='c', autolag=None, result_object=False)
        assert res['DF t-stat'].iloc[end] == pytest.approx(ref[0], rel=1e-8, abs=1e-8)
        assert res['DF p-value'].iloc[end] == pytest.approx(ref[1], rel=1e-8, abs=1e-12)


@pytest.mark.parametrize("t_stat", [-20.0, -5.0, -2.86, -1.61, -1.6, 0.0, 2.0, 3.0])
def test_df_pvalue_matches_mackinnon(t_stat):
    """ Both branches of the MacKinnon surface and its two cut-offs """
    p = df_pvalue(pd.Series([t_stat])).iloc[0]
    assert p == pytest.approx(mackinnonp(t_stat, regression='c', N=1), rel=1e-12)


def test_rolling_mr_params_no_look_ahead():
    s = _make_ou_series(kappa=20.0)
    bumped = s.copy()
    bumped.iloc[500:] += 10.0
    res, res_bumped = rolling_mean_reversion_params(s, 60), rolling_mean_reversion_params(bumped, 60)
    pd.testing.assert_frame_equal(res.iloc[:500], res_bumped.iloc[:500])
    assert not np.isclose(res['MR Level'].iloc[500], res_bumped['MR Level'].iloc[500])


def test_rolling_mr_params_warm_up():
    res = rolling_mean_reversion_params(_make_ou_series(kappa=20.0), 60)
    assert res.iloc[:60].isna().all().all()
    assert res.iloc[60:].notna().all().all()


def test_rolling_mr_params_recovers_ou():
    """ AR(1) with b = -kappa dt and eps sd sigma: stationary sd = sigma / sqrt(1 - (1 + b)^2) """
    kappa, sigma, sbar, dt = 50.0, 2.0, 100.0, 1.0 / 252.0
    s = _make_ou_series(n=20_000, sbar=sbar, kappa=kappa, sigma_daily=sigma, seed=1)
    last = rolling_mean_reversion_params(s, len(s) - 1).iloc[-1]
    b = -kappa * dt
    assert last['MR Rate'] == pytest.approx(b, rel=0.05)
    assert last['MR Level'] == pytest.approx(sbar, abs=0.5)
    assert last['Stationary SD'] == pytest.approx(sigma / np.sqrt(1.0 - (1.0 + b) ** 2), rel=0.03)


def test_rolling_mr_params_not_mean_reverting_is_nan():
    """ Exponential growth: b > 0, no level, half-life, SD or z-score """
    s = pd.Series(100.0 * np.exp(0.01 * np.arange(200)))
    res = rolling_mean_reversion_params(s, 60).iloc[60:]
    assert (res['MR Rate'] > 0.0).all()
    assert res.drop(columns=['MR Rate', 'DF t-stat', 'DF p-value']).isna().all().all()
    assert (res['DF t-stat'].dropna() > 0.0).all()
    assert (res['DF p-value'].dropna() == 1.0).all()


def test_rolling_mr_params_zscore():
    s = _make_ou_series(kappa=20.0)
    res = rolling_mean_reversion_params(s, 60)
    expected = (s - res['MR Level']) / res['Stationary SD']
    np.testing.assert_allclose(res['Z-Score'], expected, rtol=1e-14, equal_nan=True)


@pytest.mark.parametrize("direction", [0, 2, -0.5])
def test_mr_sharpe_rejects_invalid_direction(direction):
    with pytest.raises(ValueError, match="Expected direction"):
        compute_sharpe_ratio(MR_LEVEL, MR_RATE, 5, 90.0, NORMAL_VOL, direction)


@pytest.mark.parametrize("mr_rate", [-0.008, -0.142, -0.9])
def test_mr_ev_matches_ar1_recursion(mr_rate):
    """ Expected change and variance after n steps of s(u) - L = (1 + b) (s(u-1) - L) + eps """
    dev, var = -10.0, 0.0
    for _ in range(5):
        dev, var = (1.0 + mr_rate) * dev, (1.0 + mr_rate) ** 2 * var + NORMAL_VOL**2
    edx, vardx = mr_expected_and_variance_change(MR_LEVEL, mr_rate, 5, 90.0, NORMAL_VOL)
    assert edx == pytest.approx(dev + 10.0, rel=1e-12)
    assert vardx == pytest.approx(var, rel=1e-12)


######### mean_reversion_diagnostics ##############################################################
def test_mr_diagnostics():
    """ The fit, plus the state at the last point. Long Sharpe: expected change over one half-life, which
        is half the distance to the MR level, over its SD """
    s = _make_ou_series(kappa=10.0)
    fit, diag = compute_mean_reversion_params(s), mean_reversion_diagnostics(s)
    assert {key: diag[key] for key in fit} == fit
    assert set(diag) - set(fit) == {'Level', 'Long Sharpe', 'RSI 14'}
    assert diag['Level'] == s.iloc[-1]
    vol = s.diff().iloc[-15:].std()
    sd = vol * np.sqrt(0.75 / (1.0 - (1.0 + fit['MR Rate']) ** 2))  # Decay of 1/2: variance factor 1 - 1/4
    assert diag['Long Sharpe'] == pytest.approx(0.5 * (fit['MR Level'] - s.iloc[-1]) / sd, rel=1e-10)
    assert 0.0 <= diag['RSI 14'] <= 100.0


def test_mr_diagnostics_mirrored_series():
    """ Rich instead of cheap: the z-score and the Sharpe of a long position change sign """
    s = _make_ou_series(kappa=10.0)
    diag, mirror = mean_reversion_diagnostics(s), mean_reversion_diagnostics(200.0 - s)
    assert diag['Z-Score'] * diag['Long Sharpe'] < 0.0
    for key in ('Z-Score', 'Long Sharpe'):
        assert mirror[key] == pytest.approx(-diag[key], rel=1e-8)
    assert mirror['RSI 14'] == pytest.approx(100.0 - diag['RSI 14'], rel=1e-8)


def test_mr_diagnostics_not_mean_reverting():
    diag = mean_reversion_diagnostics(pd.Series(1.01 ** np.arange(100.0)))
    assert np.isnan(diag['Z-Score']) and np.isnan(diag['Long Sharpe'])
