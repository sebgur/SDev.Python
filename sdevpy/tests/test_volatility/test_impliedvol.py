import numpy as np
import pytest
from scipy.integrate import quad
from scipy.stats import norm as scipy_norm
from sdevpy.analytics import bachelier, black
from sdevpy.maths import constants
from sdevpy.utilities import jsonmanager as jsm
from sdevpy.volatility.impliedvol.impliedvol import ImpliedVol, LvMethod
from sdevpy.volatility.impliedvol.optionsurface import OptionQuoteType
from sdevpy.volatility.impliedvol.parametric_impliedvol import ParametricImpliedVol


class _StubIv(ImpliedVol):
    """ ImpliedVol driven by a function value_fn(t, k, f), interpreted according to calculate_type """
    def __init__(self, value_fn, calculate_type=OptionQuoteType.LogNormalVol, shift=0.0):
        super().__init__()
        self.value_fn = value_fn
        self.calculate_type = calculate_type
        self.shift = shift

    def calculate(self, t, k, is_call, f):
        return self.value_fn(t, np.asarray(k, dtype=float), f)

    def dump_data(self):
        return {'type': 'stub', 'shift': self.shift}


def _flat_iv(vol=0.2, **kwargs):
    return _StubIv(lambda t, k, f: np.full(np.shape(k), vol), **kwargs)


def _smile_iv(a=0.2, b=-0.1, c=0.15):
    """ Quadratic smile in moneyness x = k / f: central differences are exact for it """
    return _StubIv(lambda t, k, f: a + b * (k / f - 1.0) + c * (k / f - 1.0) ** 2)


def test_impliedvol_defaults():
    iv = _flat_iv()
    assert iv.calculate_type == OptionQuoteType.LogNormalVol
    assert iv.shift == 0.0 and iv.base_date is None
    assert iv.lv_method == LvMethod.ImpliedVol
    assert iv.eps == constants.EPS


def test_impliedvol_abstract():
    with pytest.raises(TypeError):
        ImpliedVol()


def test_impliedvol_dump(tmp_path):
    file = tmp_path / "iv.json"
    _flat_iv(shift=0.01).dump(file)
    assert jsm.deserialize(file) == {'type': 'stub', 'shift': 0.01}


def test_impliedvol_volatility_is_moneyness_black_vol():
    iv = _smile_iv()
    x = np.array([0.5, 1.0, 1.5])
    np.testing.assert_allclose(iv.volatility(1.0, x), 0.2 - 0.1 * (x - 1.0) + 0.15 * (x - 1.0) ** 2)


def test_impliedvol_dvariance_dt():
    iv = _StubIv(lambda t, k, f: 0.2 + 0.05 * t + 0.0 * k)
    x = np.array([0.9, 1.1])
    ts, te = 0.5, 2.0
    vs, ve = 0.2 + 0.05 * ts, 0.2 + 0.05 * te
    np.testing.assert_allclose(iv.dvariance_dt(ts, te, x), (ve ** 2 * te - vs ** 2 * ts) / (te - ts))
    np.testing.assert_allclose(_flat_iv(0.3).dvariance_dt(ts, te, x), 0.09)  # Flat vol: variance rate is vol^2


def test_impliedvol_moneyness_derivatives():
    a, b, c = 0.2, -0.1, 0.15
    iv = _smile_iv(a, b, c)
    x = np.array([0.6, 1.0, 1.4])
    vol, dvol, d2vol = iv.taylor_dx(1.0, x)
    np.testing.assert_allclose(vol, a + b * (x - 1.0) + c * (x - 1.0) ** 2)
    np.testing.assert_allclose(dvol, b + 2.0 * c * (x - 1.0), atol=1e-12)
    np.testing.assert_allclose(d2vol, 2.0 * c, rtol=1e-8)
    np.testing.assert_allclose(iv.dvolatility_dx(1.0, x), dvol)
    np.testing.assert_allclose(iv.d2volatility_dx2(1.0, x), d2vol)


def test_impliedvol_density_flat_is_lognormal():
    t, fwd, vol = 1.5, 100.0, 0.25
    iv = _flat_iv(vol)
    k = np.linspace(40.0, 250.0, 15)
    sd = vol * np.sqrt(t)
    expected = scipy_norm.pdf((np.log(k / fwd) + 0.5 * sd ** 2) / sd) / (k * sd)
    np.testing.assert_allclose(iv.density(t, fwd, k), expected, rtol=1e-6)


def test_impliedvol_density_matches_breeden_litzenberger():
    t, fwd = 1.0, 100.0
    iv = _smile_iv()

    def call(k):
        return black.price(t, k, True, fwd, iv.volatility(t, k / fwd))

    k = np.array([70.0, 90.0, 100.0, 110.0, 140.0])
    h = 0.01
    bl = (call(k + h) - 2.0 * call(k) + call(k - h)) / h ** 2
    np.testing.assert_allclose(iv.density(t, fwd, k), bl, rtol=1e-4)


def test_impliedvol_density_integrates_to_one():
    t, fwd = 1.0, 100.0
    for iv in (_flat_iv(0.2), _smile_iv()):
        total, _ = quad(lambda k, iv=iv: iv.density(t, fwd, k), 1e-3, 1000.0, limit=200)
        assert total == pytest.approx(1.0, abs=1e-4)


def test_impliedvol_density_degenerate_points():
    iv = _flat_iv(0.2)
    out = iv.density(1.0, 100.0, np.array([0.0, 100.0]))
    assert out[0] == 0.0 and out[1] > 0.0
    assert _flat_iv(0.0).density(1.0, 100.0, np.array([90.0, 110.0])).tolist() == [0.0, 0.0]  # Zero stdev
    with pytest.raises(ValueError, match="t = 0"):
        iv.density(0.0, 100.0, np.array([100.0]))


def test_impliedvol_cumulative_flat():
    t, fwd, vol = 2.0, 100.0, 0.2
    iv = _flat_iv(vol)
    sd = vol * np.sqrt(t)
    for k in (60.0, 100.0, 150.0):
        d2 = (np.log(fwd / k) - 0.5 * sd ** 2) / sd
        assert iv.cumulative(t, fwd, k) == pytest.approx(scipy_norm.cdf(-d2), abs=1e-12)


def test_impliedvol_cumulative_is_integral_of_density():
    t, fwd = 1.0, 100.0
    iv = _smile_iv()
    for k in (80.0, 100.0, 125.0):
        integral, _ = quad(lambda s: iv.density(t, fwd, s), 1e-3, k, limit=200)
        assert iv.cumulative(t, fwd, k) == pytest.approx(integral, abs=1e-4)


@pytest.mark.parametrize("p", [0.01, 0.25, 0.5, 0.9, 0.999])
def test_impliedvol_cumulative_inverse(p):
    iv = _smile_iv()
    x = iv.cumulative_inverse(1.0, p)
    assert iv.cumulative(1.0, 1.0, x) == pytest.approx(p, abs=1e-8)


def test_impliedvol_cumulative_inverse_edge_cases():
    iv = _flat_iv()
    assert iv.cumulative_inverse(1.0, 0.0) == 0.0
    with pytest.raises(ValueError, match="t = 0"):
        iv.cumulative_inverse(0.0, 0.5)


T_PV, K_PV, F_PV = 1.5, np.array([0.02, 0.03, 0.04]), 0.03


@pytest.mark.parametrize("quote_type, value, expected", [
    (OptionQuoteType.ForwardPremium, 0.004, lambda: 0.004),
    (OptionQuoteType.LogNormalVol, 0.25, lambda: black.price(T_PV, K_PV, True, F_PV, 0.25)),
    (OptionQuoteType.NormalVol, 0.008, lambda: bachelier.price(T_PV, K_PV, True, F_PV, 0.008)),
    (OptionQuoteType.ShiftedLogNormalVol, 0.15, lambda: black.price(T_PV, K_PV + 0.02, True, F_PV + 0.02, 0.15)),
])
def test_impliedvol_to_price_and_forward_price(quote_type, value, expected):
    iv = _flat_iv(value, calculate_type=quote_type, shift=0.02)
    np.testing.assert_allclose(iv.to_price(T_PV, K_PV, F_PV, True, value), expected())
    np.testing.assert_allclose(iv.forward_price(T_PV, K_PV, True, F_PV), expected())


def test_impliedvol_to_price_invalid_type():
    iv = _flat_iv()
    iv.calculate_type = "LogNormal"
    with pytest.raises(TypeError, match="Invalid modelled type"):
        iv.to_price(1.0, 0.03, 0.03, True, 0.2)


def test_impliedvol_black_volatility_conversions():
    t, f, k = 1.5, 0.03, np.array([0.02, 0.03, 0.045])
    np.testing.assert_allclose(_flat_iv(0.25).black_volatility(t, k, f), 0.25)  # Passthrough

    normal = _flat_iv(0.008, calculate_type=OptionQuoteType.NormalVol)
    bvols = normal.black_volatility(t, k, f)
    np.testing.assert_allclose(black.price(t, k, True, f, bvols), bachelier.price(t, k, True, f, 0.008), rtol=1e-9)

    shifted = _flat_iv(0.25, calculate_type=OptionQuoteType.ShiftedLogNormalVol, shift=0.0)
    np.testing.assert_allclose(shifted.black_volatility(t, k, f), 0.25, rtol=1e-8)


def test_impliedvol_bachelier_volatility_conversions():
    t, f = 1.5, 0.03
    assert _flat_iv(0.008, calculate_type=OptionQuoteType.NormalVol).bachelier_volatility(t, 0.025, f) == 0.008
    lognormal = _flat_iv(0.25)
    for k in (0.02, 0.03, 0.045):
        nvol = lognormal.bachelier_volatility(t, k, f)
        assert bachelier.price(t, k, True, f, nvol) == pytest.approx(black.price(t, k, True, f, 0.25), rel=1e-8)


def test_impliedvol_shifted_black_volatility_conversions():
    t, f, k, shift = 1.5, 0.01, np.array([0.0, 0.01, 0.02]), 0.02
    shifted = _flat_iv(0.15, calculate_type=OptionQuoteType.ShiftedLogNormalVol, shift=shift)
    np.testing.assert_allclose(shifted.shifted_black_volatility(t, k, f), 0.15)  # Passthrough

    normal = _flat_iv(0.006, calculate_type=OptionQuoteType.NormalVol, shift=shift)
    svols = normal.shifted_black_volatility(t, k, f)
    np.testing.assert_allclose(black.price(t, k + shift, True, f + shift, svols),
                               bachelier.price(t, k, True, f, 0.006), rtol=1e-8)


class _StubParametricIv(ParametricImpliedVol):
    def calculate(self, t, k, is_call, f):
        return np.zeros_like(k)

    def dump_data(self):
        return {}

    def bounds(self, keep_feasible=False):
        return None

    def initial_point(self):
        return [0.2]


def test_parametric_default_check_params_accepts_any_parameters():
    iv = _StubParametricIv()
    iv.update_params([-1.0, 1e9])
    assert iv.check_params() == (True, 0.0)
    np.testing.assert_array_equal(iv.params, [-1.0, 1e9])
