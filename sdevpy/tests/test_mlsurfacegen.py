import pytest
from unittest.mock import MagicMock, patch
import pandas as pd
import numpy as np
from sdevpy.volatility.impliedvol.models import fbsabr
from sdevpy.volatility.impliedvol.models import mcheston
from sdevpy.volatility.impliedvol.models import mcsabr
from sdevpy.volatility.impliedvol.models import mczabr
from sdevpy.volatility.mlsurfacegen.smilegenerator import SmileGenerator
from sdevpy.volatility.mlsurfacegen.sabrgenerator import SabrGenerator, sabr_obj
from sdevpy.volatility.mlsurfacegen.mcsabrgenerator import McSabrGenerator
from sdevpy.volatility.mlsurfacegen.fbsabrgenerator import FbSabrGenerator
from sdevpy.volatility.mlsurfacegen.mczabrgenerator import McZabrGenerator
from sdevpy.volatility.mlsurfacegen.mchestongenerator import McHestonGenerator
from sdevpy.volatility.mlsurfacegen import stovolfactory
from scipy.stats import norm
from sdevpy.analytics import bachelier
from sdevpy.volatility.mlsurfacegen.smilegenerator import NVOL_FAILED


SABR_PARAMS = {'LnVol': 0.20, 'Beta': 0.5, 'Nu': 0.55, 'Rho': -0.25}


# ── SmileGenerator ───────────────────────────────────────────────────────────

class ConcreteSmileGen(SmileGenerator):
    """Minimal concrete subclass for testing SmileGenerator non-abstract methods."""
    def generate_samples(self, num_samples, rg): pass
    def generate_samples_inverse(self, num_samples, rg, spreads): pass
    def price(self, expiries, strikes, are_calls, fwd, parameters): return MagicMock()
    def price_straddles_ref(self, expiries, strikes, fwd, parameters): pass
    def retrieve_datasets_no_shuffle(self, data_df): pass
    def retrieve_inverse_datasets_no_shuffle(self, data_df): pass
    def price_surface_mod(self, model, expiries, strikes, are_calls, fwd, parameters): pass


class TestSmileGeneratorInit:
    def test_surface_size_is_expiries_times_strikes(self):
        g = ConcreteSmileGen(num_expiries=5, num_strikes=3)
        assert g.surface_size == 15

    def test_defaults(self):
        g = ConcreteSmileGen()
        assert g.shift == 0.0
        assert g.num_expiries == 15
        assert g.num_strikes == 10

    def test_is_call_false_by_default(self):
        g = ConcreteSmileGen()
        assert g.is_call is False
        assert g.target_is_call() is False

    def test_are_calls_shape(self):
        g = ConcreteSmileGen(num_expiries=3, num_strikes=4)
        assert len(g.are_calls) == 3
        assert len(g.are_calls[0]) == 4


class TestSmileGeneratorConvertStrikes:
    def setup_method(self):
        self.g = ConcreteSmileGen(shift=0.0)

    def test_strikes_passthrough(self):
        strikes = np.array([[0.01, 0.02], [0.03, 0.04]])
        result = self.g.convert_strikes(None, strikes, 0.02, {}, 'Strikes')
        np.testing.assert_array_equal(result, strikes)

    def test_spreads_converts_to_absolute(self):
        fwd = 0.02
        spreads = np.array([[100.0, -100.0]])
        result = self.g.convert_strikes(None, spreads, fwd, {}, 'Spreads')
        np.testing.assert_array_almost_equal(result, fwd + spreads / 10000.0)

    def test_percentiles_at_50th(self):
        g = ConcreteSmileGen(shift=0.0)
        expiries = np.array([[1.0]])
        fwd, lnvol = 0.03, 0.2
        # norm.ppf(0.5) = 0 → strike = fwd * exp(-0.5*stdev^2)
        result = g.convert_strikes(expiries, np.array([[0.5]]), fwd, {'LnVol': lnvol}, 'Percentiles')
        stdev = lnvol * np.sqrt(1.0)
        expected = fwd * np.exp(-0.5 * stdev**2)
        np.testing.assert_array_almost_equal(result, expected)

    def test_percentiles_with_shift(self):
        shift = 0.03
        g = ConcreteSmileGen(shift=shift)
        expiries = np.array([[1.0]])
        fwd, lnvol = 0.01, 0.2
        result = g.convert_strikes(expiries, np.array([[0.5]]), fwd, {'LnVol': lnvol}, 'Percentiles')
        sfwd = fwd + shift
        stdev = lnvol * np.sqrt(1.0)
        expected = sfwd * np.exp(-0.5 * stdev**2) - shift
        np.testing.assert_array_almost_equal(result, expected)

    def test_percentiles_raises_without_lnvol(self):
        with pytest.raises(RuntimeError, match="Lognormal vol"):
            self.g.convert_strikes(np.array([[1.0]]), np.array([[0.5]]), 0.02, {}, 'Percentiles')

    def test_invalid_method_raises(self):
        with pytest.raises(ValueError, match="Invalid strike input method"):
            self.g.convert_strikes(None, None, 0.02, {}, 'BadMethod')


class TestSmileGeneratorPriceSurfaceRef:
    def test_delegates_to_price(self):
        g = ConcreteSmileGen()
        g.price = MagicMock(return_value=np.array([1.0]))
        result = g.price_surface_ref("exp", "str", "calls", 0.02, {})
        g.price.assert_called_once_with("exp", "str", "calls", 0.02, {})
        np.testing.assert_array_equal(result, np.array([1.0]))


class TestSmileGeneratorFromToFile:
    def test_roundtrip(self, tmp_path):
        df = pd.DataFrame({'A': [1.0, 2.0], 'B': [3.0, 4.0]})
        path = tmp_path / "data.tsv"
        SmileGenerator.to_file(df, path)
        loaded = SmileGenerator.from_file(path)
        pd.testing.assert_frame_equal(df, loaded)

    def test_from_file_shuffle_preserves_values(self, tmp_path):
        df = pd.DataFrame({'A': np.arange(100, dtype=float)})
        path = tmp_path / "data.tsv"
        SmileGenerator.to_file(df, path)
        loaded = SmileGenerator.from_file(path, shuffle=True)
        assert set(loaded['A']) == set(df['A'])
        assert loaded['A'].tolist() != df['A'].tolist()  # order should differ


class TestSmileGeneratorRetrieveDatasets:
    def test_retrieve_datasets_from_df_calls_no_shuffle(self):
        g = ConcreteSmileGen()
        df = pd.DataFrame({'X': [1, 2]})
        g.retrieve_datasets_no_shuffle = MagicMock(return_value=("x", "y"))
        result = g.retrieve_datasets_from_df(df, shuffle=False)
        g.retrieve_datasets_no_shuffle.assert_called_once_with(df)
        assert result == ("x", "y")

    def test_retrieve_inverse_datasets_from_df_calls_no_shuffle(self):
        g = ConcreteSmileGen()
        df = pd.DataFrame({'X': [1, 2]})
        g.retrieve_inverse_datasets_no_shuffle = MagicMock(return_value=("x", "y"))
        result = g.retrieve_inverse_datasets_from_df(df, shuffle=False)
        g.retrieve_inverse_datasets_no_shuffle.assert_called_once_with(df)
        assert result == ("x", "y")


class BareSmileGen(SmileGenerator):
    """ Implements only the abstract methods, so the base-class defaults are exercised """
    def generate_samples(self, num_samples, rg):
        return None

    def price(self, expiries, strikes, are_calls, fwd, parameters):
        return None

    def retrieve_datasets_no_shuffle(self, data_df):
        return data_df[['X']].to_numpy(), data_df[['Y']].to_numpy()

    def price_surface_mod(self, model, expiries, strikes, are_calls, fwd, parameters):
        return None


class TestSmileGeneratorBaseDefaults:
    def test_generate_samples_inverse_not_implemented(self):
        with pytest.raises(NotImplementedError):
            BareSmileGen().generate_samples_inverse(10, {}, None)

    def test_price_straddles_ref_not_implemented(self):
        with pytest.raises(NotImplementedError):
            BareSmileGen().price_straddles_ref(None, None, 0.02, {})

    def test_retrieve_inverse_datasets_no_shuffle_not_implemented(self):
        with pytest.raises(NotImplementedError):
            BareSmileGen().retrieve_inverse_datasets_no_shuffle(pd.DataFrame())

    def test_abstract_class_cannot_be_instantiated(self):
        with pytest.raises(TypeError):
            SmileGenerator()

    def test_seed_drives_rng(self):
        draws = [BareSmileGen(seed=s).rng.uniform(size=3) for s in (7, 7, 8)]
        np.testing.assert_array_equal(draws[0], draws[1])
        assert not np.array_equal(draws[0], draws[2])


class TestSmileGeneratorRetrieveFromFile:
    def _write(self, tmp_path, n=20):
        df = pd.DataFrame({'X': np.arange(n, dtype=float), 'Y': 10.0 * np.arange(n)})
        path = tmp_path / "data.tsv"
        SmileGenerator.to_file(df, path)
        return df, path

    def test_retrieve_datasets(self, tmp_path):
        df, path = self._write(tmp_path)
        x, y, data_df = BareSmileGen().retrieve_datasets(path)
        pd.testing.assert_frame_equal(data_df, df)
        np.testing.assert_array_equal(x[:, 0], df.X)
        np.testing.assert_array_equal(y[:, 0], df.Y)

    def test_retrieve_datasets_shuffle_keeps_rows_aligned(self, tmp_path):
        df, path = self._write(tmp_path, n=100)
        x, y, data_df = BareSmileGen().retrieve_datasets(path, shuffle=True)
        assert data_df.X.tolist() != df.X.tolist()
        np.testing.assert_array_equal(y, 10.0 * x)

    def test_retrieve_inverse_datasets(self, tmp_path):
        df, path = self._write(tmp_path)
        g = BareSmileGen()
        g.retrieve_inverse_datasets_no_shuffle = MagicMock(return_value=("x", "y"))
        x, y, data_df = g.retrieve_inverse_datasets(path)
        assert (x, y) == ("x", "y")
        pd.testing.assert_frame_equal(g.retrieve_inverse_datasets_no_shuffle.call_args[0][0], df)
        pd.testing.assert_frame_equal(data_df, df)

    @pytest.mark.parametrize("method", ["retrieve_datasets_from_df", "retrieve_inverse_datasets_from_df"])
    def test_from_df_shuffle_uses_shuffle_dataframe(self, method):
        g = BareSmileGen()
        df, shuffled = pd.DataFrame({'X': [1, 2]}), pd.DataFrame({'X': [2, 1]})
        g.retrieve_datasets_no_shuffle = MagicMock(return_value=("x", "y"))
        g.retrieve_inverse_datasets_no_shuffle = MagicMock(return_value=("x", "y"))
        with patch("sdevpy.volatility.mlsurfacegen.smilegenerator.datasets.shuffle_dataframe",
                   return_value=shuffled) as mock_shuffle:
            getattr(g, method)(df, shuffle=True)
        mock_shuffle.assert_called_once_with(df)
        target = g.retrieve_datasets_no_shuffle if "inverse" not in method else g.retrieve_inverse_datasets_no_shuffle
        assert target.call_args[0][0] is shuffled


class TestSmileGeneratorToNvol:
    T = np.array([0.5, 1.0, 2.0, 5.0])
    K = np.array([0.010, 0.020, 0.030, 0.045])
    NVOLS = np.array([0.0050, 0.0080, 0.0120, 0.0090])
    FWD = 0.025

    def _df(self, is_call=False, nvols=None):
        nvols = self.NVOLS if nvols is None else nvols
        prices = bachelier.price(self.T, self.K, is_call, self.FWD, nvols)
        return pd.DataFrame({'Ttm': self.T, 'K': self.K, 'F': self.FWD, 'Price': prices})

    def test_recovers_vols_puts(self):
        out = BareSmileGen().to_nvol(self._df(), cleanse=False)
        np.testing.assert_allclose(out.NVol, self.NVOLS, rtol=1e-8)

    def test_recovers_vols_calls(self):
        g = BareSmileGen()
        g.is_call = True
        out = g.to_nvol(self._df(is_call=True), cleanse=False)
        np.testing.assert_allclose(out.NVol, self.NVOLS, rtol=1e-8)

    def test_atm_point(self):
        df = pd.DataFrame({'Ttm': [1.0], 'K': [self.FWD], 'F': [self.FWD],
                           'Price': bachelier.price(1.0, self.FWD, False, self.FWD, 0.007)})
        assert BareSmileGen().to_nvol(df, cleanse=False).NVol.iloc[0] == pytest.approx(0.007, rel=1e-8)

    def test_cleanse_drops_out_of_range(self):
        nvols = np.array([0.00005, 0.0080, 0.2000, 0.0090])  # below min, ok, above max, ok
        out = BareSmileGen().to_nvol(self._df(nvols=nvols), min_vol=0.0001, max_vol=0.1)
        np.testing.assert_allclose(out.K, self.K[[1, 3]])
        np.testing.assert_allclose(out.NVol, nvols[[1, 3]], rtol=1e-8)

    def test_failed_inversion_flagged_then_cleansed(self):
        df = self._df()
        df.loc[1, 'Ttm'] = 0.0  # Division by zero in the inversion
        raw = BareSmileGen().to_nvol(df.copy(), cleanse=False)
        assert raw.NVol.iloc[1] == NVOL_FAILED
        cleansed = BareSmileGen().to_nvol(df.copy())
        assert len(cleansed) == 3 and 1 not in cleansed.index

    def test_cleanse_requires_positive_min_vol(self):
        with pytest.raises(ValueError, match="min_vol must be positive"):
            BareSmileGen().to_nvol(self._df(), min_vol=0.0)

    def test_no_cleanse_allows_zero_min_vol(self):
        out = BareSmileGen().to_nvol(self._df(), cleanse=False, min_vol=0.0)
        assert len(out) == 4

    @pytest.mark.xfail(strict=True, reason="to_nvol reads inputs by index label (t[i]) but assigns NVol by "
                       "position, so a shuffled or filtered dataframe gets misaligned or failed vols")
    def test_non_default_index(self):
        df = self._df().iloc[[2, 0, 3, 1]]  # e.g. after from_file(shuffle=True)
        out = BareSmileGen().to_nvol(df.copy(), cleanse=False)
        np.testing.assert_allclose(out.NVol, self.NVOLS[[2, 0, 3, 1]], rtol=1e-8)


# ── McSabrGenerator ──────────────────────────────────────────────────────────

_MCSABR_MOD = "sdevpy.volatility.mlsurfacegen.mcsabrgenerator"


class TestMcSabrGeneratorInit:
    def test_stores_mc_params(self):
        g = McSabrGenerator(shift=0.03, num_mc=5000, points_per_year=20)
        assert g.num_mc == 5000
        assert g.points_per_year == 20
        assert g.shift == 0.03


class TestMcSabrGeneratorPrice:
    @patch(f"{_MCSABR_MOD}.mcsabr.price")
    def test_delegates_to_mcsabr(self, mock_price):
        mock_price.return_value = np.ones((2, 2))
        g = McSabrGenerator(shift=0.03, num_mc=100, points_per_year=10)
        result = g.price(
            np.array([[0.5], [1.0]]), np.ones((2, 2)) * 0.02,
            [[False, False], [False, False]], 0.01, SABR_PARAMS
        )
        mock_price.assert_called_once()
        np.testing.assert_array_equal(result, np.ones((2, 2)))

    @patch(f"{_MCSABR_MOD}.mcsabr.price")
    def test_shift_applied_to_strikes_and_fwd(self, mock_price):
        mock_price.return_value = np.ones((1, 1))
        shift, fwd = 0.03, 0.01
        strike = np.array([[0.02]])
        g = McSabrGenerator(shift=shift, num_mc=100, points_per_year=10)
        g.price(np.array([[1.0]]), strike, [[False]], fwd, SABR_PARAMS)
        args = mock_price.call_args[0]
        np.testing.assert_array_almost_equal(args[1], strike + shift)  # shifted_k
        assert args[3] == pytest.approx(fwd + shift)                   # shifted_f


# ── FbSabrGenerator ──────────────────────────────────────────────────────────

_FBSABR_MOD = "sdevpy.volatility.mlsurfacegen.fbsabrgenerator"


class TestFbSabrGeneratorInit:
    def test_shift_hardcoded_to_003(self):
        g = FbSabrGenerator(num_mc=100, points_per_year=10)
        assert g.shift == pytest.approx(0.03)

    def test_stores_mc_params(self):
        g = FbSabrGenerator(num_mc=2000, points_per_year=15)
        assert g.num_mc == 2000
        assert g.points_per_year == 15


class TestFbSabrGeneratorPrice:
    @patch(f"{_FBSABR_MOD}.fbsabr.price")
    def test_delegates_to_fbsabr(self, mock_price):
        mock_price.return_value = np.ones((1, 2))
        g = FbSabrGenerator(num_mc=100, points_per_year=10)
        result = g.price(np.array([[1.0]]), np.array([[0.01, 0.02]]), [[False, False]], 0.01, SABR_PARAMS)
        mock_price.assert_called_once()
        np.testing.assert_array_equal(result, np.ones((1, 2)))

    @patch(f"{_FBSABR_MOD}.fbsabr.price")
    def test_passes_num_mc_and_points_per_year(self, mock_price):
        mock_price.return_value = np.ones((1, 1))
        g = FbSabrGenerator(num_mc=500, points_per_year=25)
        g.price(np.array([[1.0]]), np.array([[0.02]]), [[False]], 0.01, SABR_PARAMS)
        args = mock_price.call_args[0]
        assert args[5] == 500
        assert args[6] == 25


# ── McZabrGenerator ──────────────────────────────────────────────────────────

_MCZABR_MOD = "sdevpy.volatility.mlsurfacegen.mczabrgenerator"
ZABR_PARAMS = {'LnVol': 0.20, 'Beta': 0.5, 'Nu': 0.55, 'Rho': -0.25, 'Gamma': 0.7}


class TestMcZabrGeneratorInit:
    def test_stores_mc_params(self):
        g = McZabrGenerator(shift=0.02, num_mc=3000, points_per_year=12)
        assert g.num_mc == 3000
        assert g.points_per_year == 12
        assert g.shift == 0.02


class TestMcZabrGeneratorPrice:
    @patch(f"{_MCZABR_MOD}.mczabr.price")
    def test_delegates_to_mczabr(self, mock_price):
        mock_price.return_value = np.ones((2, 2))
        g = McZabrGenerator(shift=0.03, num_mc=100, points_per_year=10)
        result = g.price(
            np.array([[1.0], [2.0]]), np.ones((2, 2)) * 0.02,
            [[False, False], [False, False]], 0.01, ZABR_PARAMS
        )
        mock_price.assert_called_once()
        np.testing.assert_array_equal(result, np.ones((2, 2)))

    @patch(f"{_MCZABR_MOD}.mczabr.price")
    def test_shift_applied_to_fwd(self, mock_price):
        mock_price.return_value = np.ones((1, 1))
        shift, fwd = 0.03, 0.01
        g = McZabrGenerator(shift=shift, num_mc=100, points_per_year=10)
        g.price(np.array([[1.0]]), np.array([[0.02]]), [[False]], fwd, ZABR_PARAMS)
        assert mock_price.call_args[0][3] == pytest.approx(fwd + shift)


class TestMcZabrGeneratorRetrieveDatasetsNoShuffle:
    def _make_df(self, n=5):
        return pd.DataFrame({
            'Ttm': np.ones(n), 'K': np.ones(n) * 0.02, 'F': np.ones(n) * 0.025,
            'LnVol': np.ones(n) * 0.2, 'Beta': np.ones(n) * 0.5, 'Nu': np.ones(n) * 0.5,
            'Rho': np.ones(n) * -0.25, 'Gamma': np.ones(n) * 0.7, 'NVol': np.ones(n) * 0.005,
        })

    def test_x_set_has_8_columns(self):
        x, _ = McZabrGenerator().retrieve_datasets_no_shuffle(self._make_df())
        assert x.shape[1] == 8

    def test_y_set_shape(self):
        _, y = McZabrGenerator().retrieve_datasets_no_shuffle(self._make_df(n=7))
        assert y.shape == (7, 1)


class TestMcZabrGeneratorPriceSurfaceMod:
    @patch(f"{_MCZABR_MOD}.bachelier.price")
    def test_output_shape(self, mock_bach):
        mock_bach.return_value = 0.001
        model = MagicMock()
        n_exp, n_str = 2, 3
        model.predict.return_value = np.ones(n_exp * n_str) * 0.005
        expiries = np.array([0.5, 1.0])
        strikes = np.ones((n_exp, n_str)) * 0.025
        result = McZabrGenerator().price_surface_mod(
            model, expiries, strikes, [[False] * n_str] * n_exp, 0.025, ZABR_PARAMS
        )
        assert result.shape == (n_exp, n_str)

    @patch(f"{_MCZABR_MOD}.bachelier.price")
    def test_model_receives_8_column_input(self, mock_bach):
        mock_bach.return_value = 0.001
        model = MagicMock()
        n_exp, n_str = 2, 3
        model.predict.return_value = np.ones(n_exp * n_str) * 0.005
        McZabrGenerator().price_surface_mod(
            model, np.array([0.5, 1.0]), np.ones((n_exp, n_str)) * 0.025,
            [[False] * n_str] * n_exp, 0.025, ZABR_PARAMS
        )
        assert model.predict.call_args[0][0].shape[1] == 8


def _fake_mc_price(expiries, strikes, are_calls, fwd, parameters):
    """ Deterministic stand-in for the MC pricer: encodes expiry and strike in the price """
    return np.asarray(expiries).reshape(-1, 1) * 100.0 + np.asarray(strikes)


def _check_generated_samples(gen, df, rg, param_names, num_surfaces):
    """ Structural checks shared by the McZabr and McHeston generate_samples tests """
    n_exp, n_str, shift = gen.num_expiries, gen.num_strikes, gen.shift
    assert len(df) == num_surfaces * gen.surface_size

    for name in ['Ttm', 'F'] + param_names:
        assert df[name].between(rg[name][0], rg[name][1]).all(), name

    for j in range(num_surfaces):
        block = df.iloc[j * gen.surface_size:(j + 1) * gen.surface_size]
        # Model parameters and forward are constant on a surface
        for name in ['F'] + param_names:
            assert block[name].nunique() == 1, name
        # Expiries sorted, each repeated num_strikes times
        ttm = block.Ttm.to_numpy().reshape(n_exp, n_str)
        assert np.all(ttm == ttm[:, :1])
        assert np.all(np.diff(ttm[:, 0]) > 0)
        # Strikes come from percentiles in the K range under a shifted lognormal with LnVol
        fwd, vol = block.F.iloc[0], block.LnVol.iloc[0]
        stdev = vol * np.sqrt(block.Ttm.to_numpy())
        pct = norm.cdf((np.log((block.K + shift) / (fwd + shift)) + 0.5 * stdev ** 2) / stdev)
        assert np.all((pct >= rg['K'][0] - 1e-12) & (pct <= rg['K'][1] + 1e-12))


ZABR_RANGES = {'Ttm': [0.25, 5.0], 'K': [0.05, 0.95], 'F': [0.01, 0.04], 'LnVol': [0.10, 0.30],
               'Beta': [0.2, 0.8], 'Nu': [0.2, 0.6], 'Rho': [-0.4, 0.4], 'Gamma': [0.5, 1.0]}
ZABR_NAMES = ['LnVol', 'Beta', 'Nu', 'Rho', 'Gamma']


class TestMcZabrGeneratorGenerateSamples:
    def _gen(self, seed=42):
        return McZabrGenerator(shift=0.03, num_expiries=3, num_strikes=4, num_mc=10, points_per_year=5, seed=seed)

    def test_structure(self):
        g = self._gen()
        with patch.object(g, 'price', side_effect=_fake_mc_price):
            df = g.generate_samples(30, ZABR_RANGES)  # 30 // 12 -> 2 surfaces
        _check_generated_samples(g, df, ZABR_RANGES, ZABR_NAMES, num_surfaces=2)
        assert list(df.columns) == ['Ttm', 'K', 'F', 'LnVol', 'Beta', 'Nu', 'Rho', 'Gamma', 'Price']

    def test_prices_flattened_in_row_order(self):
        g = self._gen()
        with patch.object(g, 'price', side_effect=_fake_mc_price) as mock_price:
            df = g.generate_samples(24, ZABR_RANGES)
        np.testing.assert_allclose(df.Price, df.Ttm * 100.0 + df.K)
        assert mock_price.call_count == 2
        expiries, strikes, are_calls, fwd, params = mock_price.call_args_list[0][0]
        assert strikes.shape == (3, 4) and are_calls == g.are_calls
        assert set(params) == set(ZABR_NAMES)
        assert params['Gamma'] == df.Gamma.iloc[0] and fwd == df.F.iloc[0]

    def test_fewer_samples_than_surface_gives_empty(self):
        g = self._gen()
        with patch.object(g, 'price', side_effect=_fake_mc_price) as mock_price:
            df = g.generate_samples(11, ZABR_RANGES)
        assert df.empty and 'Gamma' in df.columns
        mock_price.assert_not_called()

    def test_reproducible_with_seed(self):
        dfs = []
        for seed in (1, 1, 2):
            g = self._gen(seed)
            with patch.object(g, 'price', side_effect=_fake_mc_price):
                dfs.append(g.generate_samples(12, ZABR_RANGES))
        pd.testing.assert_frame_equal(dfs[0], dfs[1])
        assert not dfs[0].equals(dfs[2])

    def test_with_real_mc_pricer(self):
        g = self._gen()
        df = g.generate_samples(12, ZABR_RANGES)
        assert len(df) == 12
        assert np.all(np.isfinite(df.Price)) and np.all(df.Price >= 0.0)


# ── McHestonGenerator ────────────────────────────────────────────────────────

_MCHESTON_MOD = "sdevpy.volatility.mlsurfacegen.mchestongenerator"
HESTON_PARAMS = {'LnVol': 0.20, 'Kappa': 1.0, 'Theta': 0.04, 'Xi': 0.30, 'Rho': -0.25}


class TestMcHestonGeneratorInit:
    def test_stores_mc_params(self):
        g = McHestonGenerator(shift=0.02, num_mc=4000, points_per_year=15)
        assert g.num_mc == 4000
        assert g.points_per_year == 15
        assert g.shift == 0.02


class TestMcHestonGeneratorPrice:
    @patch(f"{_MCHESTON_MOD}.mcheston.price")
    def test_delegates_to_mcheston(self, mock_price):
        mock_price.return_value = np.ones((2, 2))
        g = McHestonGenerator(shift=0.03, num_mc=100, points_per_year=10)
        result = g.price(
            np.array([[1.0], [2.0]]), np.ones((2, 2)) * 0.02,
            [[False, False], [False, False]], 0.01, HESTON_PARAMS
        )
        mock_price.assert_called_once()
        np.testing.assert_array_equal(result, np.ones((2, 2)))

    @patch(f"{_MCHESTON_MOD}.mcheston.price")
    def test_shift_applied_to_fwd(self, mock_price):
        mock_price.return_value = np.ones((1, 1))
        shift, fwd = 0.03, 0.01
        g = McHestonGenerator(shift=shift, num_mc=100, points_per_year=10)
        g.price(np.array([[1.0]]), np.array([[0.02]]), [[False]], fwd, HESTON_PARAMS)
        assert mock_price.call_args[0][3] == pytest.approx(fwd + shift)


class TestMcHestonGeneratorRetrieveDatasetsNoShuffle:
    def _make_df(self, n=5):
        return pd.DataFrame({
            'Ttm': np.ones(n), 'K': np.ones(n) * 0.02, 'F': np.ones(n) * 0.025,
            'LnVol': np.ones(n) * 0.2, 'Kappa': np.ones(n) * 1.0, 'Theta': np.ones(n) * 0.04,
            'Xi': np.ones(n) * 0.3, 'Rho': np.ones(n) * -0.25, 'NVol': np.ones(n) * 0.005,
        })

    def test_x_set_has_8_columns(self):
        x, _ = McHestonGenerator().retrieve_datasets_no_shuffle(self._make_df())
        assert x.shape[1] == 8

    def test_y_set_shape(self):
        _, y = McHestonGenerator().retrieve_datasets_no_shuffle(self._make_df(n=6))
        assert y.shape == (6, 1)


class TestMcHestonGeneratorPriceSurfaceMod:
    @patch(f"{_MCHESTON_MOD}.bachelier.price")
    def test_output_shape(self, mock_bach):
        mock_bach.return_value = 0.001
        model = MagicMock()
        n_exp, n_str = 2, 3
        model.predict.return_value = np.ones(n_exp * n_str) * 0.005
        expiries = np.array([0.5, 1.0])
        strikes = np.ones((n_exp, n_str)) * 0.025
        result = McHestonGenerator().price_surface_mod(
            model, expiries, strikes, [[False] * n_str] * n_exp, 0.025, HESTON_PARAMS
        )
        assert result.shape == (n_exp, n_str)

    @patch(f"{_MCHESTON_MOD}.bachelier.price")
    def test_model_receives_8_column_input(self, mock_bach):
        mock_bach.return_value = 0.001
        model = MagicMock()
        n_exp, n_str = 2, 3
        model.predict.return_value = np.ones(n_exp * n_str) * 0.005
        McHestonGenerator().price_surface_mod(
            model, np.array([0.5, 1.0]), np.ones((n_exp, n_str)) * 0.025,
            [[False] * n_str] * n_exp, 0.025, HESTON_PARAMS
        )
        assert model.predict.call_args[0][0].shape[1] == 8


HESTON_RANGES = {'Ttm': [0.25, 5.0], 'K': [0.05, 0.95], 'F': [0.01, 0.04], 'LnVol': [0.10, 0.30],
                 'Kappa': [0.5, 3.0], 'Theta': [0.01, 0.06], 'Xi': [0.1, 0.5], 'Rho': [-0.4, 0.4]}
HESTON_NAMES = ['LnVol', 'Kappa', 'Theta', 'Xi', 'Rho']


class TestMcHestonGeneratorGenerateSamples:
    def _gen(self, seed=42):
        return McHestonGenerator(shift=0.03, num_expiries=3, num_strikes=4, num_mc=10, points_per_year=5,
                                 seed=seed)

    def test_structure(self):
        g = self._gen()
        with patch.object(g, 'price', side_effect=_fake_mc_price):
            df = g.generate_samples(30, HESTON_RANGES)  # 30 // 12 -> 2 surfaces
        _check_generated_samples(g, df, HESTON_RANGES, HESTON_NAMES, num_surfaces=2)
        assert list(df.columns) == ['Ttm', 'K', 'F', 'LnVol', 'Kappa', 'Theta', 'Xi', 'Rho', 'Price']

    def test_prices_flattened_in_row_order(self):
        g = self._gen()
        with patch.object(g, 'price', side_effect=_fake_mc_price) as mock_price:
            df = g.generate_samples(24, HESTON_RANGES)
        np.testing.assert_allclose(df.Price, df.Ttm * 100.0 + df.K)
        assert mock_price.call_count == 2
        expiries, strikes, are_calls, fwd, params = mock_price.call_args_list[1][0]
        assert strikes.shape == (3, 4) and are_calls == g.are_calls
        assert set(params) == set(HESTON_NAMES)
        assert params['Kappa'] == df.Kappa.iloc[-1] and fwd == df.F.iloc[-1]

    def test_fewer_samples_than_surface_gives_empty(self):
        g = self._gen()
        with patch.object(g, 'price', side_effect=_fake_mc_price) as mock_price:
            df = g.generate_samples(11, HESTON_RANGES)
        assert df.empty and 'Kappa' in df.columns
        mock_price.assert_not_called()

    def test_reproducible_with_seed(self):
        dfs = []
        for seed in (1, 1, 2):
            g = self._gen(seed)
            with patch.object(g, 'price', side_effect=_fake_mc_price):
                dfs.append(g.generate_samples(12, HESTON_RANGES))
        pd.testing.assert_frame_equal(dfs[0], dfs[1])
        assert not dfs[0].equals(dfs[2])

    def test_with_real_mc_pricer(self):
        g = self._gen()
        df = g.generate_samples(12, HESTON_RANGES)
        assert len(df) == 12
        assert np.all(np.isfinite(df.Price)) and np.all(df.Price >= 0.0)


# ── stovolfactory ────────────────────────────────────────────────────────────

class TestStovolFactory:
    def test_sabr_returns_sabr_generator(self):
        assert isinstance(stovolfactory.set_generator("SABR"), SabrGenerator)

    def test_mcsabr_returns_mcsabr_generator(self):
        assert isinstance(stovolfactory.set_generator("McSABR"), McSabrGenerator)

    def test_fbsabr_returns_fbsabr_generator(self):
        assert isinstance(stovolfactory.set_generator("FbSABR"), FbSabrGenerator)

    def test_mczabr_returns_mczabr_generator(self):
        assert isinstance(stovolfactory.set_generator("McZABR"), McZabrGenerator)

    def test_mcheston_returns_mcheston_generator(self):
        assert isinstance(stovolfactory.set_generator("McHeston"), McHestonGenerator)

    def test_unknown_type_raises_value_error(self):
        with pytest.raises(ValueError, match="Unknown model"):
            stovolfactory.set_generator("UnknownModel")

    def test_params_forwarded_to_sabr(self):
        g = stovolfactory.set_generator("SABR", shift=0.02, num_expiries=5, num_strikes=3)
        assert g.shift == pytest.approx(0.02)
        assert g.num_expiries == 5
        assert g.num_strikes == 3

    def test_mc_params_forwarded(self):
        g = stovolfactory.set_generator("McSABR", num_mc=500, points_per_year=20)
        assert g.num_mc == 500
        assert g.points_per_year == 20


######################## PREVIOUS ##############
FWD = 0.05

############# MC FBSABR ###########################################################################
FBSABR_PARAMS = {'LnVol': 0.30, 'Beta': 0.5, 'Nu': 0.50, 'Rho': 0.0}


def test_mcfbsabr_calculate_alpha():
    result = fbsabr.calculate_fbsabr_alpha(0.30, 0.05, 0.5)
    expected = 0.30 * (0.05 ** 0.5)
    assert np.isclose(result, expected)


def test_mcfbsabr_price_output_shape():
    expiries = np.asarray([0.5, 1.0])
    strikes = [[FWD * 0.9, FWD, FWD * 1.1]] * 2
    are_calls = [[True, True, True]] * 2
    result = fbsabr.price(expiries, strikes, are_calls, FWD, FBSABR_PARAMS, num_mc=10, points_per_year=5)
    assert result.shape == (2, 3)


def test_mcfbsabr_euler_scheme():
    expiries = np.asarray([1.0])
    strikes = [[FWD]]
    are_calls = [[True]]
    result = fbsabr.price(expiries, strikes, are_calls, FWD, FBSABR_PARAMS, num_mc=10, points_per_year=5,
                   scheme='Euler')
    assert result.shape == (1, 1)
    assert result[0, 0] >= 0.0


############# MC HESTON ###########################################################################
HESTON_PARAMS = {'LnVol': 0.25, 'Kappa': 1.0, 'Theta': 0.0625, 'Xi': 0.50, 'Rho': -0.25}


def test_mcheston_calculate_v0():
    assert np.isclose(mcheston.calculate_v0(0.25), 0.0625)


def test_mcheston_price_output_shape():
    expiries = np.asarray([0.5, 1.0])
    strikes = [[FWD * 0.9, FWD, FWD * 1.1]] * 2
    are_calls = [[True, True, True]] * 2
    result = mcheston.price(expiries, strikes, are_calls, FWD, HESTON_PARAMS, num_mc=10, points_per_year=5)
    assert result.shape == (2, 3)


def test_mcheston_price_nonnegative():
    expiries = np.asarray([1.0])
    strikes = [[FWD * 0.8, FWD, FWD * 1.2]]
    are_calls = [[True, True, True]]
    result = mcheston.price(expiries, strikes, are_calls, FWD, HESTON_PARAMS, num_mc=10, points_per_year=5)
    assert np.all(result >= 0.0)


############# MC SABR ###########################################################################
MCSABR_PARAMS = {'LnVol': 0.25, 'Beta': 0.5, 'Nu': 0.50, 'Rho': -0.25}


def test_mcsabr_price_output_shape():
    expiries = np.asarray([0.5, 1.0])
    strikes = [[FWD * 0.9, FWD, FWD * 1.1]] * 2
    are_calls = [[True, True, True]] * 2
    result = mcsabr.price(expiries, strikes, are_calls, FWD, MCSABR_PARAMS, num_mc=10, points_per_year=5)
    assert result.shape == (2, 3)


def test_mcsabr_price_nonnegative():
    expiries = np.asarray([1.0])
    strikes = [[FWD * 0.8, FWD, FWD * 1.2]]
    are_calls = [[True, True, True]]
    result = mcsabr.price(expiries, strikes, are_calls, FWD, MCSABR_PARAMS, num_mc=10, points_per_year=5)
    assert np.all(result >= 0.0)


def test_mcsabr_log_euler_scheme():
    expiries = np.asarray([1.0])
    result = mcsabr.price(expiries, [[FWD]], [[True]], FWD, MCSABR_PARAMS, num_mc=10, points_per_year=5,
                   scheme='LogEuler')
    assert result.shape == (1, 1)
    assert result[0, 0] >= 0.0


def test_mcsabr_andersen_scheme():
    expiries = np.asarray([1.0])
    result = mcsabr.price(expiries, [[FWD]], [[True]], FWD, MCSABR_PARAMS, num_mc=10, points_per_year=5,
                   scheme='Andersen')
    assert result.shape == (1, 1)
    assert result[0, 0] >= 0.0


############# MC ZABR ###########################################################################
MCZABR_PARAMS = {'LnVol': 0.25, 'Beta': 0.7, 'Nu': 0.47, 'Rho': -0.48, 'Gamma': 1.0}


def test_mczabr_calculate_alpha():
    result = mczabr.calculate_zabr_alpha(0.25, 0.05, 0.7)
    expected = 0.25 * (0.05 ** 0.3)
    assert np.isclose(result, expected)
    # beta=1: alpha = ln_vol * fwd^0 = ln_vol
    assert np.isclose(mczabr.calculate_zabr_alpha(0.25, 0.05, 1.0), 0.25)


def test_mczabr_price_output_shape():
    expiries = np.asarray([0.5, 1.0])
    strikes = [[FWD * 0.9, FWD, FWD * 1.1]] * 2
    are_calls = [[True, True, True]] * 2
    result = mczabr.price(expiries, strikes, are_calls, FWD, MCZABR_PARAMS, num_mc=10, points_per_year=5)
    assert result.shape == (2, 3)


def test_mczabr_price_nonnegative():
    expiries = np.asarray([1.0])
    strikes = [[FWD * 0.8, FWD, FWD * 1.2]]
    are_calls = [[True, True, True]]
    result = mczabr.price(expiries, strikes, are_calls, FWD, MCZABR_PARAMS, num_mc=10, points_per_year=5)
    assert np.all(result >= 0.0)


def test_mczabr_price_gamma_one_close_to_mcsabr():
    # ZABR with gamma=1 reduces to SABR (LogEuler scheme) — prices should be close
    sabr_params = {k: v for k, v in MCZABR_PARAMS.items() if k != 'Gamma'}
    expiries = np.asarray([1.0])
    strikes = [[FWD]]
    are_calls = [[True]]
    z = mczabr.price(expiries, strikes, are_calls, FWD, MCZABR_PARAMS, num_mc=2000, points_per_year=10)
    s = mcsabr.price(expiries, strikes, are_calls, FWD, sabr_params, num_mc=2000, points_per_year=10,
                   scheme='LogEuler')
    assert np.abs(z[0, 0] - s[0, 0]) < 5e-4  # within 0.5bp forward


#######################################################################################################################
############################### SABR ##################################################################################
#######################################################################################################################
SABR_PARAMS = {'LnVol': 0.20, 'Beta': 0.5, 'Nu': 0.55, 'Rho': -0.25}
_SABR_MOD = "sdevpy.volatility.mlsurfacegen.sabrgenerator"


class TestSabrGeneratorPriceStraddlesRefNvol:
    """Tests for the output_nvol=True branch of price_straddles_ref."""

    @patch(f"{_SABR_MOD}.bachelier.implied_vol_jaeckel")
    @patch(f"{_SABR_MOD}.black.price")
    @patch(f"{_SABR_MOD}.sabr.sabr_from_dict")
    def test_output_nvol_shape(self, mock_sabr, mock_black, mock_jaeckel):
        mock_sabr.return_value = 0.20
        mock_black.return_value = np.array([0.001])
        mock_jaeckel.return_value = np.array([0.005])
        g = SabrGenerator(shift=0.0)
        expiries = np.array([0.5, 1.0])
        strikes = np.array([[0.02, 0.03], [0.02, 0.03]])
        result = g.price_straddles_ref(expiries, strikes, 0.025, SABR_PARAMS, output_nvol=True)
        assert result.shape == (2, 2)

    @patch(f"{_SABR_MOD}.bachelier.implied_vol_jaeckel")
    @patch(f"{_SABR_MOD}.black.price")
    @patch(f"{_SABR_MOD}.sabr.sabr_from_dict")
    def test_output_nvol_value_from_jaeckel(self, mock_sabr, mock_black, mock_jaeckel):
        mock_sabr.return_value = 0.20
        mock_black.return_value = np.array([0.001])
        mock_jaeckel.return_value = np.array([0.0072])
        g = SabrGenerator(shift=0.0)
        result = g.price_straddles_ref(
            np.array([1.0]), np.array([[0.025]]), 0.025, SABR_PARAMS, output_nvol=True)
        assert result[0][0] == pytest.approx(0.0072)

    @patch(f"{_SABR_MOD}.bachelier.implied_vol_jaeckel")
    @patch(f"{_SABR_MOD}.black.price")
    @patch(f"{_SABR_MOD}.sabr.sabr_from_dict")
    def test_output_nvol_exception_returns_sentinel(self, mock_sabr, mock_black, mock_jaeckel):
        """When implied_vol_jaeckel raises any exception the value must be -9999."""
        mock_sabr.return_value = 0.20
        mock_black.return_value = np.array([0.001])
        mock_jaeckel.side_effect = RuntimeError("convergence failure")
        g = SabrGenerator(shift=0.0)
        result = g.price_straddles_ref(
            np.array([1.0]), np.array([[0.025]]), 0.025, SABR_PARAMS, output_nvol=True)
        assert result[0][0] == -9999

    @patch(f"{_SABR_MOD}.bachelier.implied_vol_jaeckel")
    @patch(f"{_SABR_MOD}.black.price")
    @patch(f"{_SABR_MOD}.sabr.sabr_from_dict")
    def test_noise_applied_when_prob_is_one(self, mock_sabr, mock_black, mock_jaeckel):
        """noise_prob=1.0 always applies noise; control rand via mock."""
        mock_sabr.return_value = 0.20
        mock_black.return_value = np.array([0.001])
        mock_jaeckel.return_value = np.array([0.005])
        g = SabrGenerator(shift=0.0)
        with patch.object(g, "rng") as mock_rng:
            mock_rng.rand.side_effect = [0.0, 0.9]
            # First call: gate (0.0 < 1.0 → noise on)
            # Second call: magnitude  noise = (0.9-0.5)*0.1/0.5 = 0.08
            result = g.price_straddles_ref(
                np.array([1.0]), np.array([[0.025]]), 0.025, SABR_PARAMS,
                output_nvol=True, rel_noise=0.1, noise_prob=1.0)
        expected = 0.005 * (1.0 + (0.9 - 0.5) * 0.1 / 0.5)
        assert result[0][0] == pytest.approx(expected)

    @patch(f"{_SABR_MOD}.bachelier.implied_vol_jaeckel")
    @patch(f"{_SABR_MOD}.black.price")
    @patch(f"{_SABR_MOD}.sabr.sabr_from_dict")
    def test_no_noise_when_prob_is_zero(self, mock_sabr, mock_black, mock_jaeckel):
        mock_sabr.return_value = 0.20
        mock_black.return_value = np.array([0.001])
        mock_jaeckel.return_value = np.array([0.005])
        g = SabrGenerator(shift=0.0)
        result = g.price_straddles_ref(
            np.array([1.0]), np.array([[0.025]]), 0.025, SABR_PARAMS,
            output_nvol=True, rel_noise=0.5, noise_prob=0.0)  # prob=0 → never noised
        assert result[0][0] == pytest.approx(0.005)


class TestSabrGeneratorPriceStraddlesMod:
    """Tests for price_straddles_mod (entirely uncovered)."""

    def _make_gen_and_model(self, n_exp, n_str):
        g = SabrGenerator()
        model = MagicMock()
        model.predict.return_value = np.tile([0.2, 0.5, 0.55, -0.25], (n_exp, 1))
        g.price_straddles_ref = MagicMock(
            return_value=np.array([[0.002] * n_str]))
        return g, model

    def test_mod_params_and_prices_shape(self):
        n_exp, n_str = 2, 3
        g, model = self._make_gen_and_model(n_exp, n_str)
        expiries = np.array([0.5, 1.0])
        strikes = np.ones((n_exp, n_str)) * 0.025
        mkt_prices = np.ones((n_exp, n_str)) * 0.001
        mod_params, mod_prices = g.price_straddles_mod(model, expiries, strikes, 0.025, mkt_prices)
        assert len(mod_params) == n_exp
        assert mod_prices.shape == (n_exp, n_str)

    def test_mod_params_keys(self):
        n_exp, n_str = 2, 2
        g, model = self._make_gen_and_model(n_exp, n_str)
        expiries = np.array([0.5, 1.0])
        strikes = np.ones((n_exp, n_str)) * 0.025
        mkt_prices = np.ones((n_exp, n_str)) * 0.001
        mod_params, _ = g.price_straddles_mod(model, expiries, strikes, 0.025, mkt_prices)
        assert set(mod_params[0].keys()) == {'LnVol', 'Beta', 'Nu', 'Rho'}
        assert mod_params[0]['LnVol'] == pytest.approx(0.2)

    def test_model_receives_correct_number_of_columns(self):
        n_exp, n_str = 2, 3
        g, model = self._make_gen_and_model(n_exp, n_str)
        expiries = np.array([0.5, 1.0])
        strikes = np.ones((n_exp, n_str)) * 0.025
        mkt_prices = np.ones((n_exp, n_str)) * 0.001
        g.price_straddles_mod(model, expiries, strikes, 0.025, mkt_prices)
        # points = [expiry, fwd] + n_str market prices → n_str + 2 columns
        assert model.predict.call_args[0][0].shape == (n_exp, 2 + n_str)

    def test_output_nvol_forwarded_to_price_straddles_ref(self):
        g, model = self._make_gen_and_model(1, 2)
        expiries = np.array([1.0])
        strikes = np.array([[0.02, 0.03]])
        mkt_prices = np.array([[0.001, 0.001]])
        g.price_straddles_mod(model, expiries, strikes, 0.025, mkt_prices, output_nvol=True)
        # output_nvol is the 5th positional arg to price_straddles_ref
        assert g.price_straddles_ref.call_args[0][4] is True


class TestSabrGeneratorGenerateSamplesInverse:
    _RG = {'Ttm': [0.5, 2.0], 'F': [0.01, 0.04],
           'LnVol': [0.1, 0.3], 'Beta': [0.3, 0.7], 'Nu': [0.1, 0.5], 'Rho': [-0.5, 0.5]}

    @patch(f"{_SABR_MOD}.black.price")
    @patch(f"{_SABR_MOD}.sabr.sabr_from_dict")
    def test_output_columns_include_strike_headers(self, mock_sabr, mock_black):
        mock_sabr.return_value = 0.20
        mock_black.return_value = np.array([0.001])
        g = SabrGenerator(num_expiries=2, seed=0)
        spreads = [-10, 0, 10]
        df = g.generate_samples_inverse(2 * g.num_expiries, self._RG, spreads)
        for col in ['Ttm', 'F', 'LnVol', 'Beta', 'Nu', 'Rho', 'K0', 'K1', 'K2']:
            assert col in df.columns

    @patch(f"{_SABR_MOD}.black.price")
    @patch(f"{_SABR_MOD}.sabr.sabr_from_dict")
    def test_number_of_strike_columns_matches_spreads(self, mock_sabr, mock_black):
        mock_sabr.return_value = 0.20
        mock_black.return_value = np.array([0.001])
        g = SabrGenerator(num_expiries=2, seed=0)
        spreads = [0, 50]
        df = g.generate_samples_inverse(2 * g.num_expiries, self._RG, spreads)
        assert 'K0' in df.columns and 'K1' in df.columns and 'K2' not in df.columns

    def test_use_nvol_cleansing_drops_out_of_range_rows(self):
        """Rows where any nvol > max_vol must be dropped by the cleansing step."""
        g = SabrGenerator(num_expiries=2, seed=0)
        spreads = [0]  # 1 strike column → K0

        # Surface mock: first expiry returns nvol=0.5 (> max_vol=0.2), second returns 0.01
        mock_psref = MagicMock(return_value=np.array([[0.5], [0.01]]))
        with patch.object(g, 'price_straddles_ref', mock_psref):
            df = g.generate_samples_inverse(
                2 * g.num_expiries, self._RG, spreads,
                use_nvol=True, max_vol=0.2, min_vol=1e-4)

        assert (df['K0'] <= 0.2).all()

    def test_use_nvol_cleansing_drops_below_min_vol(self):
        """Rows where any nvol < min_vol must be dropped."""
        g = SabrGenerator(num_expiries=2, seed=0)
        spreads = [0]

        mock_psref = MagicMock(return_value=np.array([[1e-6], [0.01]]))
        with patch.object(g, 'price_straddles_ref', mock_psref):
            df = g.generate_samples_inverse(
                2 * g.num_expiries, self._RG, spreads,
                use_nvol=True, max_vol=0.2, min_vol=1e-4)

        assert (df['K0'] >= 1e-4).all()


class TestSabrObj:
    """Tests for the module-level sabr_obj function."""

    @patch(f"{_SABR_MOD}.metrics.rmsew")
    def test_returns_scaled_rmsew(self, mock_rmsew):
        mock_rmsew.return_value = 0.5
        g = SabrGenerator(shift=0.0)
        g.price_straddles_ref = MagicMock(return_value=np.array([[0.002, 0.002]]))
        x = [0.20, 0.5, 0.55, -0.25]
        result = sabr_obj(x, g, 1.0, np.array([0.02, 0.03]), 0.025,
                          np.array([0.002, 0.002]), np.ones(2))
        assert result == pytest.approx(10000.0 * 0.5)

    @patch(f"{_SABR_MOD}.metrics.rmsew")
    def test_params_dict_built_correctly(self, mock_rmsew):
        """LnVol/Beta/Nu/Rho must be taken from x[0..3] in order."""
        mock_rmsew.return_value = 0.0
        g = SabrGenerator(shift=0.0)
        captured = {}

        def capture(prices, targets, weights):
            captured['prices'] = prices
            return 0.0

        mock_rmsew.side_effect = capture
        g.price_straddles_ref = MagicMock(return_value=np.array([[0.0]]))
        x = [0.11, 0.22, 0.33, -0.44]
        sabr_obj(x, g, 1.0, np.array([0.025]), 0.025, np.array([[0.002]]), np.ones(1))
        call_params = g.price_straddles_ref.call_args[0][3]
        assert call_params == {'LnVol': 0.11, 'Beta': 0.22, 'Nu': 0.33, 'Rho': -0.44}


class TestSabrGeneratorCalibrate:
    """Tests for calibrate (entirely uncovered)."""

    @patch(f"{_SABR_MOD}.opt.MultiOptimizer")
    def test_returns_correct_structure(self, mock_cls):
        mock_result = MagicMock()
        mock_result.x = [0.20, 0.5, 0.55, -0.25]
        mock_result.nfev = 100
        mock_cls.return_value.minimize.return_value = mock_result

        g = SabrGenerator(shift=0.0)
        g.price_straddles_ref = MagicMock(return_value=np.array([[0.002, 0.002]]))

        expiries = np.array([0.5, 1.0])
        strikes = np.ones((2, 2)) * 0.025
        mkt_prices = np.ones((2, 2)) * 0.002
        cal_params, cal_prices, nfevs = g.calibrate(expiries, strikes, 0.025, mkt_prices,
                                                     weights=np.ones(2))

        assert len(cal_params) == 2
        assert set(cal_params[0].keys()) == {'LnVol', 'Beta', 'Nu', 'Rho'}
        assert nfevs == 200  # 2 expiries × 100 nfev each

    @patch(f"{_SABR_MOD}.opt.MultiOptimizer")
    def test_minimize_called_once_per_expiry(self, mock_cls):
        mock_result = MagicMock()
        mock_result.x = [0.20, 0.5, 0.55, -0.25]
        mock_cls.return_value.minimize.return_value = mock_result

        g = SabrGenerator(shift=0.0)
        g.price_straddles_ref = MagicMock(return_value=np.array([[0.002]]))

        n_exp = 3
        expiries = np.array([0.5, 1.0, 2.0])
        strikes = np.ones((n_exp, 1)) * 0.025
        mkt_prices = np.ones((n_exp, 1)) * 0.002
        g.calibrate(expiries, strikes, 0.025, mkt_prices, weights=np.ones(1))

        assert mock_cls.return_value.minimize.call_count == n_exp

    @patch(f"{_SABR_MOD}.opt.MultiOptimizer")
    def test_cal_prices_length_matches_expiries(self, mock_cls):
        mock_result = MagicMock()
        mock_result.x = [0.20, 0.5, 0.55, -0.25]
        mock_cls.return_value.minimize.return_value = mock_result

        n_exp, n_str = 2, 3
        g = SabrGenerator(shift=0.0)
        g.price_straddles_ref = MagicMock(return_value=np.array([[0.002] * n_str]))

        expiries = np.array([0.5, 1.0])
        strikes = np.ones((n_exp, n_str)) * 0.025
        mkt_prices = np.ones((n_exp, n_str)) * 0.002
        _, cal_prices, _ = g.calibrate(expiries, strikes, 0.025, mkt_prices,
                                       weights=np.ones(n_str))

        assert len(cal_prices) == n_exp
        assert len(cal_prices[0]) == n_str

    @patch(f"{_SABR_MOD}.opt.MultiOptimizer")
    def test_cal_params_values_come_from_optimizer(self, mock_cls):
        """Calibrated parameters must be taken from result.x in LnVol/Beta/Nu/Rho order."""
        mock_result = MagicMock()
        mock_result.x = [0.11, 0.22, 0.33, -0.44]
        mock_cls.return_value.minimize.return_value = mock_result

        g = SabrGenerator(shift=0.0)
        g.price_straddles_ref = MagicMock(return_value=np.array([[0.002]]))

        expiries = np.array([1.0])
        strikes = np.ones((1, 1)) * 0.025
        mkt_prices = np.ones((1, 1)) * 0.002
        cal_params, _, _ = g.calibrate(expiries, strikes, 0.025, mkt_prices, weights=np.ones(1))

        assert cal_params[0] == {'LnVol': 0.11, 'Beta': 0.22, 'Nu': 0.33, 'Rho': -0.44}


class TestSabrGeneratorInit:
    def test_inherits_smile_generator(self):
        g = SabrGenerator(shift=0.03)
        assert g.shift == 0.03
        assert g.surface_size == 15 * 10


class TestSabrGeneratorPrice:
    @patch(f"{_SABR_MOD}.black.price")
    @patch(f"{_SABR_MOD}.sabr.sabr_from_dict")
    def test_returns_correct_shape(self, mock_sabr, mock_black):
        mock_sabr.return_value = 0.20
        mock_black.return_value = np.array([0.001])
        g = SabrGenerator(shift=0.0)
        expiries = np.array([[0.5], [1.0]])
        strikes = np.array([[0.02, 0.03], [0.02, 0.03]])
        result = g.price(expiries, strikes, [[False, False], [False, False]], 0.025, SABR_PARAMS)
        assert result.shape == (2, 2)

    @patch(f"{_SABR_MOD}.black.price")
    @patch(f"{_SABR_MOD}.sabr.sabr_from_dict")
    def test_shift_applied_to_fwd(self, mock_sabr, mock_black):
        mock_sabr.return_value = 0.20
        mock_black.return_value = np.array([0.001])
        shift, fwd = 0.03, 0.01
        g = SabrGenerator(shift=shift)
        g.price(np.array([[1.0]]), np.array([[0.02]]), [[False]], fwd, SABR_PARAMS)
        # Third positional arg to sabr_from_dict is shifted_f
        assert mock_sabr.call_args[0][2] == pytest.approx(fwd + shift)


class TestSabrGeneratorPriceStraddlesRef:
    @patch(f"{_SABR_MOD}.black.price")
    @patch(f"{_SABR_MOD}.sabr.sabr_from_dict")
    def test_returns_correct_shape(self, mock_sabr, mock_black):
        mock_sabr.return_value = 0.20
        mock_black.return_value = np.array([0.001])
        g = SabrGenerator(shift=0.0)
        expiries = np.array([0.5, 1.0])
        strikes = np.array([[0.02, 0.03], [0.02, 0.03]])
        result = g.price_straddles_ref(expiries, strikes, 0.025, SABR_PARAMS)
        assert result.shape == (2, 2)

    @patch(f"{_SABR_MOD}.black.price")
    @patch(f"{_SABR_MOD}.sabr.sabr_from_dict")
    def test_straddle_is_call_plus_put(self, mock_sabr, mock_black):
        mock_sabr.return_value = 0.20
        mock_black.return_value = np.array([0.002])
        g = SabrGenerator(shift=0.0)
        result = g.price_straddles_ref(np.array([1.0]), np.array([[0.025]]), 0.025, SABR_PARAMS)
        assert result[0][0] == pytest.approx(0.004)  # call[0] + put[0] = 0.002 + 0.002


class TestSabrGeneratorRetrieveDatasetsNoShuffle:
    def _make_df(self, n=5):
        return pd.DataFrame({
            'Ttm': np.ones(n), 'K': np.ones(n) * 0.02, 'F': np.ones(n) * 0.025,
            'LnVol': np.ones(n) * 0.2, 'Beta': np.ones(n) * 0.5,
            'Nu': np.ones(n) * 0.5, 'Rho': np.ones(n) * -0.25,
            'NVol': np.ones(n) * 0.005,
        })

    def test_x_set_has_7_columns(self):
        x, _ = SabrGenerator().retrieve_datasets_no_shuffle(self._make_df())
        assert x.shape[1] == 7

    def test_y_set_shape(self):
        _, y = SabrGenerator().retrieve_datasets_no_shuffle(self._make_df(n=5))
        assert y.shape == (5, 1)


class TestSabrGeneratorRetrieveInverseDatasetsNoShuffle:
    def _make_df(self, n=4, n_strikes=3):
        d = {'Ttm': np.ones(n), 'F': np.ones(n) * 0.025,
             'LnVol': np.ones(n) * 0.2, 'Beta': np.ones(n) * 0.5,
             'Nu': np.ones(n) * 0.5, 'Rho': np.ones(n) * -0.25}
        for i in range(n_strikes):
            d[f'K{i}'] = np.ones(n) * 0.001
        return pd.DataFrame(d)

    def test_x_set_has_2_plus_n_strikes_columns(self):
        x, _ = SabrGenerator().retrieve_inverse_datasets_no_shuffle(self._make_df(n_strikes=3))
        assert x.shape[1] == 5  # 2 base + 3 strikes

    def test_y_set_has_4_param_columns(self):
        _, y = SabrGenerator().retrieve_inverse_datasets_no_shuffle(self._make_df())
        assert y.shape[1] == 4


class TestSabrGeneratorPriceSurfaceMod:
    @patch(f"{_SABR_MOD}.bachelier.price")
    def test_output_shape(self, mock_bach):
        mock_bach.return_value = 0.001
        model = MagicMock()
        n_exp, n_str = 3, 4
        model.predict.return_value = np.ones(n_exp * n_str) * 0.005
        expiries = np.array([0.5, 1.0, 2.0])
        strikes = np.ones((n_exp, n_str)) * 0.025
        result = SabrGenerator().price_surface_mod(
            model, expiries, strikes, [[False] * n_str] * n_exp, 0.025, SABR_PARAMS
        )
        assert result.shape == (n_exp, n_str)

    @patch(f"{_SABR_MOD}.bachelier.price")
    def test_model_receives_7_column_input(self, mock_bach):
        mock_bach.return_value = 0.001
        model = MagicMock()
        n_exp, n_str = 2, 3
        model.predict.return_value = np.ones(n_exp * n_str) * 0.005
        expiries = np.array([0.5, 1.0])
        strikes = np.ones((n_exp, n_str)) * 0.025
        SabrGenerator().price_surface_mod(
            model, expiries, strikes, [[False] * n_str] * n_exp, 0.025, SABR_PARAMS
        )
        assert model.predict.call_args[0][0].shape[1] == 7


class TestSabrGeneratorGenerateSamples:
    @patch(f"{_SABR_MOD}.black.price")
    @patch(f"{_SABR_MOD}.sabr.sabr_from_dict")
    def test_output_dataframe_columns(self, mock_sabr, mock_black):
        mock_sabr.return_value = 0.20
        mock_black.return_value = np.array([0.001])
        g = SabrGenerator(num_expiries=2, num_strikes=2, seed=0)
        rg = {'Ttm': [0.5, 1.0], 'K': [0.1, 0.9], 'F': [0.01, 0.04],
              'LnVol': [0.1, 0.3], 'Beta': [0.3, 0.7], 'Nu': [0.1, 0.5], 'Rho': [-0.5, 0.5]}
        df = g.generate_samples(g.surface_size, rg)
        assert set(df.columns) == {'Ttm', 'K', 'F', 'LnVol', 'Beta', 'Nu', 'Rho', 'Price'}
