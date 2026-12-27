import pytest
from unittest.mock import patch
import numpy as np
import pandas as pd
from statsmodels.tsa.vector_ar.vecm import coint_johansen
from sdevpy.timeseries.cointegration import johansen_test, norm_1st_eigvec
from sdevpy.timeseries.fxbasket import coint_diagnostics, create_position, is_inverted_quote_bbg
from sdevpy.timeseries.meanreversion import compute_mean_reversion_params
from sdevpy.tests.test_timeseries.test_cointegration import make_cointegrated


_MOD = "sdevpy.timeseries.fxbasket"

# ── Fixtures ──────────────────────────────────────────────────────────────────

@pytest.fixture(scope="module")
def diag_inputs():
    """Run Johansen once and share across all coint_diagnostics tests."""
    df = make_cointegrated(n=300)
    res_jo = coint_johansen(df, 0, 1)
    weights = norm_1st_eigvec(res_jo)
    test = {
        'trace (5%)': True, 'trace (10%)': True,
        'eigen (5%)': True, 'eigen (10%)': True,
        'weights': weights, '_raw': res_jo,
    }
    return df, test


# ── coint_diagnostics ─────────────────────────────────────────────────────────

def _make_mr_fit(zscore):
    return {'MR Rate': -0.05, 'MR Level': 0.01, 'Half Life': 15.0, 'Stationary SD': 0.003,
            'Z-Score': zscore, 'DF t-stat': -3.0, 'DF p-value': 0.02}


def _make_position_df(notionals):
    return pd.DataFrame({
        'market convention notional': notionals,
        'PX_LAST': [100.0] * len(notionals),
    })


def _run_diagnostics(diag_inputs, zscore, notionals=None, **kwargs):
    if notionals is None:
        notionals = [10.0, -5.0]
    df, test = diag_inputs
    position_df = _make_position_df(notionals)

    with patch(f"{_MOD}.mr.compute_mean_reversion_params", return_value=_make_mr_fit(zscore)), \
         patch(f"{_MOD}.tst.last_daily_hist_normal_vol", return_value=0.002), \
         patch(f"{_MOD}.mr.compute_sharpe_ratio", return_value={'Sharpe Ratio': 1.5}), \
         patch(f"{_MOD}.create_position", return_value=(position_df, 50000.0)), \
         patch(f"{_MOD}.mr.RSIIndicator"):
        return coint_diagnostics(test, df, verbose=False, **kwargs)


class TestCointDiagnostics:
    _EXPECTED_KEYS = {
        'Half life', 'Rounded weights', 'What you should trade',
        'What you should trade USD amount', 'Current zscore',
        'Trace (5%)', 'Eigen (5%)', 'Trace (10%)', 'Eigen (10%)',
        'Johansen Series', '1mio 1SD in USD', 'PX_LAST',
        'Series stdev', 'MR level', 'Half life Sharpe Ratio', 'RSI 14',
    }

    def test_returned_dict_has_all_keys(self, diag_inputs):
        result = _run_diagnostics(diag_inputs, zscore=-0.5)
        assert self._EXPECTED_KEYS == set(result.keys())

    def test_positive_zscore_flips_trade_amounts(self, diag_inputs):
        result = _run_diagnostics(diag_inputs, zscore=+2.0, notionals=[10.0, -5.0])
        assert result['What you should trade'] == [-10.0, 5.0]
        assert result['What you should trade USD amount'] == pytest.approx(-50000.0)

    def test_negative_zscore_keeps_trade_amounts(self, diag_inputs):
        result = _run_diagnostics(diag_inputs, zscore=-2.0, notionals=[10.0, -5.0])
        assert result['What you should trade'] == [10.0, -5.0]
        assert result['What you should trade USD amount'] == pytest.approx(50000.0)

    def test_zero_zscore_does_not_flip(self, diag_inputs):
        result = _run_diagnostics(diag_inputs, zscore=0.0, notionals=[10.0, -5.0])
        assert result['What you should trade'] == [10.0, -5.0]

    def test_weights_rounded_to_8_decimals(self, diag_inputs):
        result = _run_diagnostics(diag_inputs, zscore=-0.5)
        for w in result['Rounded weights']:
            assert w == round(w, 8)

    def test_trade_amounts_rounded_to_4_decimals(self, diag_inputs):
        result = _run_diagnostics(diag_inputs, zscore=-0.5,
                                  notionals=[10.123456789, -5.987654321])
        for t in result['What you should trade']:
            assert t == round(t, 4)

    def test_half_life_taken_from_mr(self, diag_inputs):
        result = _run_diagnostics(diag_inputs, zscore=-0.5)
        assert result['Half life'] == pytest.approx(15.0)

    def test_current_zscore_in_result(self, diag_inputs):
        result = _run_diagnostics(diag_inputs, zscore=1.23)
        assert result['Current zscore'] == pytest.approx(1.23)

    def test_johansen_series_is_pandas_series(self, diag_inputs):
        result = _run_diagnostics(diag_inputs, zscore=-0.5)
        assert isinstance(result['Johansen Series'], pd.Series)

    def test_1mio_1sd_scales_stdev(self, diag_inputs):
        result = _run_diagnostics(diag_inputs, zscore=-0.5)
        assert result['1mio 1SD in USD'] == pytest.approx(1e6 * 0.003)


# ── coint_diagnostics end to end (no mocks) ───────────────────────────────────

def make_fx_cointegrated(n=300, seed=7):
    """ Two cointegrated FX spots under XXXUSD tickers (create_position needs them): EURUSD around 1.10, and
        JPYUSD (inverted pair) tied to it with weight -0.006 """
    rng = np.random.default_rng(seed)
    eur = 1.10 + np.cumsum(rng.normal(0, 0.005, n))
    jpy = 0.006 * eur + rng.normal(0, 1e-5, n)
    dates = pd.date_range("2020-01-01", periods=n, freq="B")
    return pd.DataFrame({"EURUSD Curncy": eur, "JPYUSD Curncy": jpy}, index=dates)


@pytest.fixture(scope="module")
def fx_diagnostics():
    df = make_fx_cointegrated()
    test = johansen_test(df)
    return df, test, coint_diagnostics(test, df, verbose=False)


def test_coint_diagnostics_end_to_end(fx_diagnostics):
    df, test, res = fx_diagnostics
    pd.testing.assert_series_equal(res['Johansen Series'], pd.Series(df.values @ test['weights'], index=df.index,
                                                                     name='Series'))
    assert res['Rounded weights'] == [round(w, 8) for w in test['weights']]
    assert res['Rounded weights'][0] == 1.0 and res['Rounded weights'][1] == pytest.approx(-1 / 0.006, rel=1e-2)
    assert res['PX_LAST'] == [round(df.iloc[-1, 0], 4), round(1 / df.iloc[-1, 1], 4)]  # JPY flipped to USDJPY
    assert res['Half life'] > 0 and res['Series stdev'] > 0
    assert res['1mio 1SD in USD'] == pytest.approx(1e6 * res['Series stdev'], rel=1e-15)

    fit = compute_mean_reversion_params(res['Johansen Series'])
    assert res['Series stdev'] == fit['Stationary SD']
    assert res['Current zscore'] == fit['Z-Score']
    assert 0.0 <= res['RSI 14'] <= 100.0
    for key in ('Trace (5%)', 'Eigen (5%)', 'Trace (10%)', 'Eigen (10%)'):
        assert res[key] is test[key.lower()]
    assert res['Trace (5%)'] and res['Eigen (5%)']


def test_coint_diagnostics_trade_direction(fx_diagnostics):
    """ Trades are the market-convention notionals, sold (sign flipped) when the basket is rich (zscore > 0) """
    df, test, res = fx_diagnostics
    position_df, usd = create_position(df, test['weights'])
    sign = -1.0 if res['Current zscore'] > 0 else 1.0
    expected = [round(sign * v, 4) for v in position_df['market convention notional']]
    assert res['What you should trade'] == expected
    assert res['What you should trade USD amount'] == pytest.approx(sign * usd, abs=1e-12)


def test_coint_diagnostics_verbose(fx_diagnostics, capsys):
    df, test, res = fx_diagnostics
    verbose_res = coint_diagnostics(test, df, verbose=True)
    out = capsys.readouterr().out
    for line in ('Pass trace test (5%) = True', 'Pass eigen test (10%) = True',
                 f"Half life = {round(res['Half life'], 3)}", f"Current zscore = {round(res['Current zscore'], 3)}",
                 f"RSI 14 = {round(res['RSI 14'], 3)}", 'DF p-value = ', 'MR rate = '):
        assert line in out
    assert 'r<=1' in out and 'trace' in out and 'eigen' in out  # trace_stats / eigen_stats tables printed
    assert 'JPYUSD Curncy' in out  # position table
    assert verbose_res['What you should trade'] == res['What you should trade']


def _fx_prices():
    """ XXXUSD-style Bloomberg tickers: EUR and GBP are quoted XXX/USD, JPY and SGD are inverted (USD/XXX) """
    idx = pd.date_range('2024-01-01', periods=3, freq='B')
    return pd.DataFrame({'EURUSD': [1.08, 1.09, 1.10], 'JPYUSD': [0.0066, 0.0068, 0.0067],
                         'GBPUSD': [1.25, 1.26, 1.27], 'SGDUSD': [0.74, 0.75, 0.745]}, index=idx)


def test_is_inverted_quote_bbg_needs_usd():
    with pytest.raises(ValueError, match="Unrecognized FX ticker"):
        is_inverted_quote_bbg('EURGBP Curncy')


def test_is_inverted_quote_bbg_usd_first_ticker_raises():
    with pytest.raises(ValueError, match="Unrecognized FX ticker"):
        is_inverted_quote_bbg('USDJPY Curncy')


def test_is_inverted_quote():
    assert not is_inverted_quote_bbg('EURUSD Curncy')
    assert is_inverted_quote_bbg('JPYUSD Curncy')


def test_create_position():
    """ Inverted pairs: price flipped to USD/XXX, notional in USD = -last * weight. USD amount = -sum(w * last) """
    df, weights = _fx_prices(), [1.0, 2.0, -0.5, 3.0]
    res, usd = create_position(df, weights)
    assert res.index.tolist() == ['EURUSD', 'JPYUSD', 'GBPUSD', 'SGDUSD']
    assert res.columns.tolist() == ['weights', 'PX_LAST', 'market convention notional']
    np.testing.assert_allclose(res['weights'], weights, rtol=0, atol=0)
    np.testing.assert_allclose(res['PX_LAST'], [1.10, 1 / 0.0067, 1.27, 1 / 0.745], rtol=1e-15)
    np.testing.assert_allclose(res['market convention notional'], [1.0, -2.0 * 0.0067, -0.5, -3.0 * 0.745],
                               rtol=1e-15)
    assert usd == pytest.approx(-np.dot(weights, df.iloc[-1].values), abs=1e-14)


def test_create_position_does_not_modify_inputs():
    df, weights = _fx_prices(), [1.0, 2.0, -0.5, 3.0]
    before = df.copy()
    create_position(df, weights)
    pd.testing.assert_frame_equal(df, before)
    assert weights == [1.0, 2.0, -0.5, 3.0]


def test_create_position_integer_weights():
    df = _fx_prices()
    res_int, usd_int = create_position(df, [1, 2, -1, 3])
    res_flt, usd_flt = create_position(df, [1.0, 2.0, -1.0, 3.0])
    np.testing.assert_allclose(res_int['market convention notional'], res_flt['market convention notional'],
                               rtol=1e-15)
    assert usd_int == pytest.approx(usd_flt, abs=1e-14)


def test_coint_diagnostics_not_mean_reverting_raises(diag_inputs):
    with pytest.raises(ValueError, match="not mean reverting"):
        _run_diagnostics(diag_inputs, zscore=np.nan)
