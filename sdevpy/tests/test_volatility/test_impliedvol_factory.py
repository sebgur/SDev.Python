import numpy as np
import pytest
from sdevpy.volatility.impliedvol.impliedvol_factory import get_impliedvol_from_data, get_impliedvol_new
from sdevpy.volatility.impliedvol.models.logmix import LogMix
from sdevpy.volatility.impliedvol.models.tssvi1 import TsSvi1
from sdevpy.volatility.impliedvol.models.tssvi2 import TsSvi2


_FACTORY_MODELS = [("tssvi1", TsSvi1, None), ("TsSvi2", TsSvi2, None), ("LOGMIX2", LogMix, 2), ("logmix3", LogMix, 3)]


@pytest.mark.parametrize("name, cls, n_mix", _FACTORY_MODELS)
def test_factory_new_model(name, cls, n_mix):
    """ Fresh model of the right class, initialised at its initial point; name case ignored """
    model = get_impliedvol_new(name)
    assert type(model) is cls
    if n_mix is not None:
        assert model.n_mix == n_mix
    np.testing.assert_array_equal(model.params, np.asarray(model.initial_point(), dtype=float))


@pytest.mark.parametrize("name, cls, n_mix", _FACTORY_MODELS)
def test_factory_from_data_round_trip(name, cls, n_mix):
    """ dump_data -> get_impliedvol_from_data rebuilds the same model (dump types are mixed case) """
    model = get_impliedvol_new(name)
    rebuilt = get_impliedvol_from_data(model.dump_data())
    assert type(rebuilt) is cls
    if n_mix is not None:
        assert rebuilt.n_mix == n_mix
    np.testing.assert_array_equal(rebuilt.params, model.params)
    assert rebuilt.dump_data() == model.dump_data()


@pytest.mark.parametrize("data, match", [(None, "Null data"), ({'params': [0.1]}, "No type"),
                                         ({'type': 'sabr', 'params': [0.1]}, "Unknown implied vol model")])
def test_factory_from_data_raises(data, match):
    with pytest.raises(ValueError, match=match):
        get_impliedvol_from_data(data)


def test_factory_new_unsupported_raises():
    with pytest.raises(ValueError, match="Unsupported implied volatility model"):
        get_impliedvol_new("logmix4")
